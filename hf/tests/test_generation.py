"""Offline HF decoding and cache checks with a tiny KDA + MLA Thinker."""

import json
from unittest.mock import Mock

import pytest
import torch

from llada_live_thinker.configuration_llada_live import LLaDA3LiveConfig
from llada_live_thinker.modeling_llada_live import LLaDA3LiveForConditionalGeneration


@pytest.fixture(scope="module")
def model():
    text = dict(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        head_dim=8,
        layer_group_size=2,
        first_k_dense_replace=2,
        intermediate_size=32,
        q_lora_rank=8,
        kv_lora_rank=8,
        qk_head_dim=8,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=8,
        rope_theta=10000,
        rms_norm_eps=1e-6,
        short_conv_kernel_size=4,
        kda_lower_bound=-5,
        max_position_embeddings=512,
        mask_token_id=28,
        pad_token_id=0,
        eos_token_id=29,
        tie_word_embeddings=False,
        self_spec_config=dict(block_size=8, valid_vocab_size=30),
    )
    audio = dict(
        d_model=8,
        downsample_hidden_size=4,
        num_mel_bins=8,
        n_window=50,
        n_window_infer=100,
        encoder_layers=1,
        encoder_attention_heads=2,
        encoder_ffn_dim=16,
        adapter_hidden_dim=8,
        adapter_output_dim=16,
    )
    config = LLaDA3LiveConfig(
        thinker_config=dict(
            text_config=text, audio_config=audio, audio_token_id=27, tie_word_embeddings=False
        ),
        tie_word_embeddings=False,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        tiny = LLaDA3LiveForConditionalGeneration(config).eval()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield tiny
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("method,mode", [("generate", "ar"), ("generate_self_spec", "self_spec")])
def test_two_turn_cache_matches_recomputation(model, method, mode):
    cache = model.new_cache(24)
    history = torch.empty(1, 0, dtype=torch.long)
    for chunk in (torch.tensor([[1, 2, 3]]), torch.tensor([[4, 5, 6]])):
        prefix = history.size(1)
        opts = dict(max_new_tokens=9, eos_token_id=[])
        expected = model.generate(torch.cat((history, chunk), 1), **opts)
        out = getattr(model, method)(chunk, past_key_values=cache, return_stats=True, **opts)
        assert torch.equal(out.sequences, expected[:, prefix:])
        assert out.stats["mode"] == mode
        assert out.stats["prefix_tokens"] == prefix
        assert out.stats["cache_tokens"] == cache.length == expected.size(1)
        assert out.stats["output_tokens"] == sum(out.stats["commit_sizes"]) == 9
        assert (out.stats["forwards"]["verify"] > 0) == (mode == "self_spec")
        history = expected
    cache.reset()
    assert cache.length == 0
    assert torch.equal(model.generate(chunk, past_key_values=cache, **opts), model.generate(chunk, **opts))


def test_stop_inside_accepted_draft(model):
    # Force one anchor followed by seven accepted EOS proposals. Only the
    # first proposal belongs in the prefix. Keep the real attention states.
    prompt = torch.tensor([[1, 2, 3]])
    cache = model.new_cache(16)
    tokens = iter([7, 29, 29])

    def force_logits(module, args, logits):
        logits.zero_()
        logits[..., next(tokens)] = 1

    streamer = Mock()
    handle = model.get_output_embeddings().register_forward_hook(force_logits)
    try:
        out = model.generate_self_spec(
            prompt, past_key_values=cache, max_new_tokens=9, return_stats=True, streamer=streamer
        )
    finally:
        handle.remove()
    assert out.sequences.tolist() == [[1, 2, 3, 7, 29]]
    streamer.end.assert_called_once_with()
    streamed = torch.cat([call.args[0].flatten() for call in streamer.put.call_args_list])
    assert torch.equal(streamed, out.sequences[0])
    assert out.stats["stop"] == "eos" and out.stats["accepted"] == [1]
    assert cache.length == 5
    next_chunk = torch.tensor([[4, 5]])
    full = model(torch.cat((out.sequences, next_chunk), 1), logits_to_keep=2)
    incremental = model(next_chunk, past_key_values=cache)
    torch.testing.assert_close(incremental.logits, full.logits)


def test_rejected_request_preserves_history(model):
    cache = model.new_cache(8)
    prompt, chunk = torch.tensor([[1, 2, 3]]), torch.tensor([[4, 5]])
    assert model(prompt, past_key_values=cache, use_cache=True).past_key_values is cache
    with pytest.raises(ValueError):
        model.generate_self_spec(chunk, past_key_values=cache, max_new_tokens=4)
    with pytest.raises(ValueError, match="Retained HF caches"):
        model.generate_self_spec(chunk, past_key_values=cache, max_new_tokens=3, use_cuda_graph=True)
    assert cache.length == 3
    expected = model(torch.cat((prompt, chunk), 1), logits_to_keep=2)
    actual = model(
        chunk, past_key_values=cache, position_ids=torch.tensor([[3, 4]]), attention_mask=torch.ones(1, 5)
    )
    torch.testing.assert_close(actual.logits, expected.logits)
    assert cache.length == 5


def test_audio_embedding_generation(model):
    ids = torch.tensor([[1, 27, 27, 2]])
    audio = dict(
        audio_input_features=torch.ones(1, 8, 100),
        audio_input_feature_lengths=torch.tensor([16]),
        audio_input_mask=ids.eq(27),
    )
    embeds = model.audio_embeddings(ids, **audio)
    torch.testing.assert_close(model(ids, **audio).logits, model(inputs_embeds=embeds).logits)
    expected = model.generate(inputs_embeds=embeds, max_new_tokens=5)
    actual = model.generate_self_spec(ids, **audio, max_new_tokens=5)
    assert torch.equal(actual, torch.cat((ids, expected), 1))
    with pytest.raises(ValueError):
        model.generate_self_spec(ids, **audio, inputs_embeds=embeds, max_new_tokens=1)
    with pytest.raises(ValueError, match="mask"):
        model.audio_embeddings(ids, **{**audio, "audio_input_mask": ids.eq(27).roll(1, dims=1)})
    audio["audio_input_features"][0, 0, 0] = torch.nan
    with pytest.raises(ValueError):
        model.audio_embeddings(ids, **audio)


def test_left_padded_batch(model):
    ids = torch.tensor([[0, 0, 1, 2], [3, 4, 5, 6]])
    mask = ids.ne(0)
    opts = dict(max_new_tokens=5, eos_token_id=[])
    out = model.generate_self_spec(ids, attention_mask=mask, **opts)
    assert torch.equal(out[:, :4], ids)
    for row, valid, reply in zip(ids, mask, out):
        expected = model.generate(row[valid][None], **opts)
        assert torch.equal(reply[4:], expected[0, -5:])
    mask[0] = False
    with pytest.raises(ValueError):
        model.generate_self_spec(ids, attention_mask=mask, **opts)


def test_seeded_sampling(model):
    def sample():
        return model.generate_self_spec(
            torch.tensor([[1, 2]]),
            max_new_tokens=10,
            eos_token_id=[],
            do_sample=True,
            top_k=5,
            top_p=0.9,
            generator=torch.Generator().manual_seed(42),
        )

    ids = sample()
    assert torch.equal(ids, sample())
    assert (ids < 30).all() and not (ids == 28).any()


def test_weights_only_roundtrip(model, tmp_path):
    """The checkpoint may advertise Auto classes but need not ship Python files."""
    model.save_pretrained(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    config["auto_map"] = {"AutoModelForCausalLM": "missing.Model", "AutoConfig": "missing.Config"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert not list(tmp_path.glob("*.py"))
    restored, info = LLaDA3LiveForConditionalGeneration.from_pretrained(
        tmp_path, local_files_only=True, output_loading_info=True
    )
    assert not any(info.values()), info
    ids = torch.tensor([[1, 2, 3]])
    for mode in ("generate", "generate_self_spec"):
        generate = getattr(model, mode)
        expected = generate(ids, max_new_tokens=5, eos_token_id=[])
        actual = getattr(restored, mode)(ids, max_new_tokens=5, eos_token_id=[])
        assert torch.equal(actual, expected)
