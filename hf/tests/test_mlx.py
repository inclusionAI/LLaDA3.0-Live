"""Compare the MLX backend with the PyTorch reference.

The Thinker uses a tiny random model. Set LLADA_LIVE_TALKER to a Talker
checkpoint to replay an utterance through both Talkers.
"""

import os

import numpy as np
import pytest
import torch

mx = pytest.importorskip("mlx.core")

from llada_live_mlx.model import AudioEncoder, TextModel, append_rows  # noqa: E402
from llada_live_thinker.configuration_llada_live import LLaDA3LiveConfig  # noqa: E402
from llada_live_thinker.modeling_llada_live import LLaDA3LiveForConditionalGeneration  # noqa: E402
from llada_live_tts import modeling_talker  # noqa: E402
from test_duplex import SPEC, Tokenizer  # noqa: E402

TEXT = dict(
    vocab_size=152, hidden_size=32, num_hidden_layers=8, num_attention_heads=4, head_dim=8,
    intermediate_size=48, q_lora_rank=16, kv_lora_rank=24, qk_nope_head_dim=8, qk_rope_head_dim=8,
    qk_head_dim=16, v_head_dim=8, rope_theta=6000000, max_position_embeddings=4096,
    rms_norm_eps=1e-6, layer_group_size=4, short_conv_kernel_size=4, kda_lower_bound=-5.0,
    num_experts=16, num_experts_per_tok=4, first_k_dense_replace=1, moe_intermediate_size=16,
    moe_shared_expert_intermediate_size=16, n_group=4, topk_group=2, norm_topk_prob=True,
    routed_scaling_factor=2.5, mask_token_id=145, pad_token_id=0, eos_token_id=129,
    tie_word_embeddings=False, self_spec_config=dict(block_size=8, valid_vocab_size=146),
)
AUDIO = dict(
    d_model=32, downsample_hidden_size=4, num_mel_bins=16, n_window=50, n_window_infer=800,
    encoder_layers=2, encoder_attention_heads=4, encoder_ffn_dim=48, adapter_hidden_dim=32,
    adapter_output_dim=32,
)
DUPLEX = dict(
    protocol=SPEC, feature_extractor=dict(feature_size=16), system_prompt="hello",
    audio_left_context_chunks=8,
)


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(7)
    config = LLaDA3LiveConfig(
        thinker_config=dict(text_config=TEXT, audio_config=AUDIO, audio_token_id=131),
        duplex=DUPLEX,
    )
    model = LLaDA3LiveForConditionalGeneration(config).eval().float()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * (0.3 if p.ndim > 1 else 0.1))
            if p.ndim == 1:
                p.add_(1.0)
        for name, b in model.named_buffers():
            if name.endswith("expert_bias"):
                b.copy_(torch.randn_like(b) * 0.05)
    weights = {k: mx.array(v.numpy()) for k, v in model.state_dict().items()}
    return model, TextModel(weights.pop, TEXT), AudioEncoder(weights.pop, AUDIO)


@pytest.fixture(scope="module")
def models(tiny):
    return tiny[0].thinker, *tiny[1:]


def close(ours, reference, tol=2e-3):
    a, b = np.array(ours, dtype=np.float32), reference.float().numpy()
    assert a.shape == b.shape and np.isfinite(a).all()
    assert np.abs(a - b).max() <= tol * max(1.0, np.abs(b).max())


def close_logits(ours, reference):
    # The reference masks illegal tokens later, in its sampler.
    legal = np.ones(TEXT["vocab_size"], bool)
    legal[TEXT["mask_token_id"]] = legal[146:] = False
    assert np.isneginf(np.array(ours)[:, ~legal]).all()
    close(np.array(ours)[:, legal], reference[:, torch.tensor(legal)])


@torch.inference_mode()
def test_text_prefill_and_steps(models):
    reference, text, _ = models
    rng = np.random.default_rng(3)
    cache, states, offset = reference.new_cache(4096), [None] * len(text.layers), 0
    for n in (17, 1, 1, 18, 1, 5):
        ids = rng.integers(0, 128, n)
        expected = reference(torch.tensor(ids[None]), past_key_values=cache).logits[0]
        hidden = text(text.embeddings[mx.array(ids)], offset, states)
        offset += n
        close_logits(text.logits(hidden), expected)


@torch.inference_mode()
def test_attention_buffer_growth(models, monkeypatch):
    reference, text, _ = models
    monkeypatch.setattr("llada_live_mlx.model.MLA.grow", 8)
    rng = np.random.default_rng(4)
    cache, states, offset = reference.new_cache(4096), [None] * len(text.layers), 0
    for n in (7, 3, 1, 12, 1):
        ids = rng.integers(0, 128, n)
        expected = reference(torch.tensor(ids[None]), past_key_values=cache).logits[0]
        close_logits(text.logits(text(text.embeddings[mx.array(ids)], offset, states)), expected)
        offset += n


@torch.inference_mode()
def test_audio_window(models):
    from llada_live_thinker.duplex_llada_live import _audio_forward

    reference, _, audio = models
    rng = np.random.default_rng(5)
    old, ours = torch.zeros(0, 32), mx.zeros((0, 32))
    for _ in range(4):
        mel = rng.standard_normal((16, 100)).astype(np.float32)
        current, expected = _audio_forward(reference, torch.tensor(mel[None]), old)
        new, vectors = audio.encode(mx.array(mel), ours)
        close(new, current)
        close(vectors, expected[0])
        old, ours = torch.cat((old, current)), mx.concatenate([ours, new])


def test_cache_rows_grow_without_touching_the_source():
    rng = np.random.default_rng(6)
    prefix = [mx.array(rng.standard_normal((1, 2, 5, 4)).astype(np.float32)) for _ in range(2)]
    before, rows, sizes = [np.array(a) for a in prefix], [np.array(a) for a in prefix], set()
    past, offset = prefix, 5
    for n in (1, 1, 6, 1, 9, 1, 30):
        new = [rng.standard_normal((1, 2, n, 4)).astype(np.float32) for _ in range(2)]
        past = append_rows(past, *map(mx.array, new), offset, 8)
        offset += n
        sizes.add(past[0].shape[2])
        for i in range(2):
            rows[i] = np.concatenate([rows[i], new[i]], 2)
            np.testing.assert_array_equal(np.array(past[i])[:, :, :offset], rows[i])
            np.testing.assert_array_equal(np.array(prefix[i]), before[i])
    assert sizes == {16, 32, 56}


@torch.inference_mode()
def test_session_matches_reference(tiny, monkeypatch):
    """Force the same replies on both sessions and compare the logits behind them."""
    from llada_live_mlx.session import MLXThinker

    reference, text, audio = tiny
    thinker = MLXThinker.__new__(MLXThinker)
    thinker.text, thinker.audio = text, audio
    thinker.config = dict(
        duplex=DUPLEX, thinker_config=dict(audio_token_id=131, text_config=TEXT)
    )
    replies = [[134, 129], [135, 65, 66, 129], [135, 67, 137, 129], [133, 129]] * 3
    seen, script, logits = [], iter(t for r in replies for t in r), text.logits

    def forced(hidden):
        seen.append(logits(hidden))
        return mx.arange(TEXT["vocab_size"])[None] == next(script)

    monkeypatch.setattr(text, "logits", forced)
    rng = np.random.default_rng(8)
    with (
        thinker.new_duplex_session(Tokenizer(), capacity=1024) as ours,
        reference.new_duplex_session(Tokenizer(), capacity=1024) as theirs,
    ):
        for n, reply in enumerate(replies):
            wave = rng.standard_normal(6400).astype(np.float32) * 0.1
            prefix = "result" if n == 5 else ""
            seen.clear()
            event = ours.step(wave, prefix=prefix)
            ids, at = theirs.protocol.chunk_ids(first=n == 0, prefix=prefix)
            embeds = reference.get_input_embeddings()(theirs._tensor(ids + reply))
            embeds[:, at : at + 5] = theirs._encode(wave)
            rows = reference(
                inputs_embeds=embeds, past_key_values=theirs.cache, logits_to_keep=len(reply) + 1
            ).logits[0, :-1]
            close_logits(mx.concatenate(seen), rows)
            parsed = theirs.protocol.parse(reply)
            assert {k: event[k] for k in parsed} == parsed
            assert event["seq"] == n and event["cache_tokens"] == theirs.cache.length
    with pytest.raises(RuntimeError, match="closed"):
        ours.step(wave)


@pytest.mark.parametrize("layout", ("half", "interleaved"))
def test_compaction_matches_reference(layout):
    from llada_live_mlx.talker import compact

    keep, start, end = 5, 11, 20
    rng = np.random.default_rng(9)
    # Rows past end are scratch and must not survive.
    rows = [rng.standard_normal((1, 2, 32, 8)).astype(np.float32) for _ in range(4)]
    indices = torch.cat((torch.arange(keep), torch.arange(start, end)))
    expected = modeling_talker._compact_kv(
        [torch.tensor(r) for r in rows], indices, keep, layout
    )
    pairs = [tuple(map(mx.array, rows[i : i + 2])) for i in (0, 2)]
    actual = compact(pairs, keep, start, end, layout == "interleaved")
    for ours, reference in zip([a for pair in actual for a in pair], expected):
        close(ours, reference, 1e-5)


def test_first_code_matches_reference():
    """With one candidate, penalties and masks alone decide the first code."""
    from llada_live_mlx.talker import MLXTalker

    talker = MLXTalker.__new__(MLXTalker)
    talker.config = modeling_talker.ReindexConfig(top_k=1, repetition_penalty=1.3)
    talker.manifest = dict(vocab_size=2048)
    rng, picked = np.random.default_rng(10), set()
    for n in range(60):
        logits = rng.standard_normal(3072).astype(np.float32) * 3
        logits[2150] += 12 * (n % 3 == 0)
        logits[2158] += 12 * (n % 3 == 1)
        seen = {int(i) for i in np.argsort(-logits)[: n % 4]}
        mask = torch.zeros(3072, dtype=torch.bool)
        mask[list(seen)] = True
        eos, segment = n % 2 == 0, n % 4 == 1
        expected = modeling_talker.sample_codec0_with_seg(
            torch.tensor(logits)[None, None], mask, allow_eos=eos, allow_seg_eos=segment,
            vocab_size=2048, eos_id=2150, seg_eos_id=2158, temperature=0.7, top_k=1, top_p=0.9,
            repetition_penalty=1.3, generator=torch.Generator(),
        )
        stops = (2150,) * eos + (2158,) * segment
        code = talker._codec0(mx.array(logits), seen, stops, mx.random.key(n)).item()
        assert code == int(expected)
        picked.add(code if code >= 2048 else 0)
    assert picked == {0, 2150, 2158}


# Small windows make short utterances pass through cache compaction.
WINDOWS = dict(anchor_frames=4, keep_recent_frames=12, reindex_stride=4, mtp_keep_recent_frames=4)
CHINESE = [
    "今天天气", "很好，", "我们沿着", "河边的小路，", "慢慢走到", "公园门口，", "看见一位", "老爷爷在放风筝。",
    "风筝飞得", "很高，", "孩子们", "都围过来看。",
]


@pytest.mark.skipif(not os.getenv("LLADA_LIVE_TALKER"), reason="needs a Talker checkpoint")
@pytest.mark.parametrize(
    "language, text, extra",
    (
        ("english", "The old lighthouse keeper climbed the stairs every evening.", {}),
        ("chinese", CHINESE, dict(target_chars_override=32)),
    ),
    ids=("sentence", "stream of segments"),
)
def test_talker_follows_reference(monkeypatch, language, text, extra):
    """Replay the reference's random draws through both Talkers in FP32."""
    from llada_live_mlx.talker import MLXTalker
    from llada_live_tts import LLaDA3LiveTalker

    config = modeling_talker.ReindexConfig(**WINDOWS, **extra)
    options = dict(language=language, seed=43)
    root = os.environ["LLADA_LIVE_TALKER"]
    source = (lambda: text) if isinstance(text, str) else (lambda: iter(text))
    reference = LLaDA3LiveTalker.from_pretrained(root, device="cpu", config=config)
    first, noise = [], []
    sample, stage = modeling_talker.sample_codec0_with_seg, reference.rt.stages["acoustic"]
    run = stage.run

    def record_first(*args, **kwargs):
        out = sample(*args, **kwargs)
        first.append(int(out.item()))
        return out

    def record_noise(values):
        noise.append(values["sub_gumbel"][0].numpy().copy())
        return run(values)

    monkeypatch.setattr(modeling_talker, "sample_codec0_with_seg", record_first)
    monkeypatch.setattr(stage, "run", record_noise)
    expected_stats, stats = {}, {}
    expected = list(reference.synthesize_stream(source(), stats_out=expected_stats, **options))

    ours = MLXTalker(root, config=config, dtype=mx.float32)
    ours.prewarm(language=language)
    draws, frames, current = iter(first), iter(noise), []

    def replay_first(*_):
        current[:] = [next(draws)]
        return mx.array(current[0])

    def replay_noise(*_, **__):
        # The reference draws no noise for a stop code.
        return mx.array(next(frames) if current[0] < 2048 else np.zeros_like(noise[0]))

    monkeypatch.setattr(ours, "_codec0", replay_first)
    monkeypatch.setattr(mx.random, "gumbel", replay_noise)
    actual = list(ours.synthesize_stream(source(), stats_out=stats, **options))
    assert len(actual) == len(expected) > 20
    for key in ("status", "frames", "evictions", "seg_eos_hits", "total_chunks"):
        assert stats[key] == expected_stats[key]
    assert stats["evictions"] > 1 and (stats["total_chunks"] > 1) == (language == "chinese")
    np.testing.assert_allclose(np.stack(actual), np.stack(expected), atol=2e-3)
