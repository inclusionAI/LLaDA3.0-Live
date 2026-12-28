"""Small CPU regressions. Optional integration checks use the released model directory."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open

from llada_live_thinker import LLaDA3LiveForConditionalGeneration, LLaDA3LiveProcessor
from llada_live_thinker.decoding_llada_live import Sampler, reject


@pytest.mark.parametrize(
    ("predictions", "expected"),
    [
        ([6, 2, 3, 4], [6]),
        ([1, 2, 6, 4], [1, 2, 6]),
        ([1, 2, 3, 4], [1, 2, 3, 4]),
    ],
)
def test_commit_contiguous_prefix(predictions, expected):
    target = torch.eye(8)[predictions]
    candidates = torch.tensor([1, 2, 3])
    config = SimpleNamespace(mask_token_id=7, self_spec_config={"valid_vocab_size": 8})
    greedy = Sampler(config, False, 1.0, 0, 1.0, None)
    draft = torch.eye(8)[candidates]
    for count, bonus in (
        greedy.verify(target.clone(), candidates, None),
        reject(target, draft, candidates, torch.full((3,), 0.5), torch.tensor([0.5])),
    ):
        assert torch.cat((candidates[: int(count)], bonus)).tolist() == expected


def test_sampler_uses_full_mass_and_breaks_ties_by_id():
    cfg = SimpleNamespace(mask_token_id=4, self_spec_config={"valid_vocab_size": 5})
    sampler = Sampler(cfg, True, 1.0, 2, 0.45, None)
    probs = sampler.distribution(torch.tensor([[0.4, 0.25, 0.25, 0.1, 0.9, 0.8]]).log())
    torch.testing.assert_close(probs, torch.tensor([[0.4, 0.25, 0, 0, 0, 0]]) / 0.65)


@pytest.mark.skipif(not os.getenv("LLADA_LIVE_MODEL"), reason="needs a Thinker snapshot")
def test_packaged_prompt():
    text = json.loads(
        (Path(os.environ["LLADA_LIVE_MODEL"]) / "config.json").read_text()
    )["duplex"]["system_prompt"]
    assert "是蚂蚁集团打造的人工智能助手" in text
    assert "<delegation>" in text


@torch.inference_mode()
def check_audio_positions_after_load(model):
    # Loading a non-persistent position buffer via meta can silently zero it.
    # Check the first cosine/sine row at the start of two consecutive chunks.
    encoder = model.thinker.audio_encoder
    rows = []
    before = encoder.conv_out.register_forward_hook(
        lambda _, inputs, y: rows.append(y.clone())
    )
    after = encoder.layers[0].register_forward_pre_hook(
        lambda _, inputs: rows.append(inputs[0].clone())
    )
    try:
        frames = 4 * encoder.config.n_window
        encoder(
            torch.zeros(encoder.config.num_mel_bins, frames, device=model.device),
            frames,
        )
    finally:
        before.remove()
        after.remove()
    conv, positioned = rows
    expected = conv[:, 0].clone()
    expected[:, expected.size(-1) // 2 :] += 1
    torch.testing.assert_close(positioned[:: conv.size(1)], expected, atol=0, rtol=0)


@pytest.mark.skipif(
    not os.environ.get("LLADA_LIVE_MODEL"),
    reason="set LLADA_LIVE_MODEL to a local HF export",
)
def test_offline_hf():
    path = Path(os.environ["LLADA_LIVE_MODEL"])
    processor = LLaDA3LiveProcessor.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    cuda = torch.cuda.is_available()
    model, info = LLaDA3LiveForConditionalGeneration.from_pretrained(
        path,
        dtype="auto",
        device_map={"": 0} if cuda else None,
        output_loading_info=True,
        local_files_only=True,
    )
    assert not any(info.values()), info
    check_audio_positions_after_load(model)
    assert all(key.startswith("thinker.") for key in model.state_dict())
    with safe_open(path / "model.safetensors", framework="pt") as weights:
        for key, tensor in model.state_dict().items():
            if weights.get_slice(key).get_dtype() == "F32":
                assert tensor.dtype == torch.float32, key

    if not model.config.duplex:
        with pytest.raises(ValueError, match="duplex"):
            model.new_duplex_session()
    elif cuda:
        check_duplex_after_load(model, processor.tokenizer)

    text = processor(text="请只回答数字，1+1等于几？")
    assert processor.to_sglang(text) == {"input_ids": text.input_ids[0].tolist()}
    audio = processor(
        audio=torch.zeros(16400), sampling_rate=16000, instruction="请转写。"
    )
    assert len(processor.to_sglang(audio)["audio_data"]) == 1
    inputs_to_check = [text, audio]
    if os.environ.get("LLADA_LIVE_AUDIO"):
        # zh_0.mp3 has a nearly tied punctuation decision after two seconds.
        import soundfile as sf
        from scipy.signal import resample_poly

        wave, rate = sf.read(os.environ["LLADA_LIVE_AUDIO"], dtype="float32")
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        clip = resample_poly(wave[: 2 * rate], 16000, rate).astype("float32")
        inputs_to_check.append(
            processor(audio=clip, sampling_rate=16000, instruction="请转录音频内容")
        )
    for inputs in inputs_to_check:
        inputs.to(model.device)
        expected = model.generate(**inputs, max_new_tokens=8)
        for graph in [False, True] if cuda else [False]:
            result = model.generate_self_spec(
                **inputs, max_new_tokens=8, use_cuda_graph=graph, return_stats=True
            )
            assert (
                result.stats["graph"] == graph and result.stats["mode"] == "self_spec"
            )
            assert torch.equal(result.sequences, expected)
            assert result.sequences.size(1) > inputs.input_ids.size(1)
            if graph:
                assert torch.equal(
                    model.generate(**inputs, max_new_tokens=8, use_cuda_graph=True),
                    expected,
                )
    model.clear_generation_cache()
    cache = model.new_cache(512)
    first = model.generate_self_spec(**text, max_new_tokens=8, past_key_values=cache)
    assert first.shape[1] == cache.length
    suffix = (
        processor.tokenizer.encode("\n", add_special_tokens=False)
        + audio.input_ids[0].tolist()
    )
    new_ids = torch.tensor([suffix], device=model.device)
    kwargs = dict(
        audio_input_features=audio.audio_input_features,
        audio_input_feature_lengths=audio.audio_input_feature_lengths,
        max_new_tokens=8,
    )
    next_turn = model.generate_self_spec(
        new_ids, past_key_values=cache, return_stats=True, **kwargs
    )
    full = model.generate(torch.cat((first, new_ids), dim=1), **kwargs)
    assert torch.equal(next_turn.sequences, full[:, first.size(1) :])
    assert next_turn.stats["prefix_tokens"] == first.size(1)
    assert cache.length == full.size(1) == next_turn.stats["cache_tokens"]
    with pytest.raises(ValueError, match="verify_width"):
        model.generate(**text, verify_width=0)


def check_duplex_after_load(model, tokenizer):
    """Check HF remote imports, Left8 eviction and per-call cache isolation on real weights."""
    import numpy as np

    frame = np.zeros(6400, dtype=np.float32)
    with model.new_duplex_session() as call:
        reference = [call._encode(frame) for _ in range(10)]
    model.prepare_duplex_audio()
    with model.new_duplex_session(tokenizer) as call:
        for expected in reference:
            torch.testing.assert_close(call._encode(frame), expected)
    for mode in ("self_spec", "ar"):
        with model.new_duplex_session(tokenizer, mode=mode) as call:
            before = call.cache.length
            for seq in range(10):
                row = call.step(frame)
                assert (
                    row["seq"] == seq
                    and row["chunk_eos"]
                    and not row["protocol_errors"]
                )
                assert row["audio_context"]["visible_chunks"] == min(seq + 1, 9)
                assert row["stats"]["prefix_tokens"] == before
                assert row["cache_tokens"] == call.cache.length > before
                before = call.cache.length
        assert call.cache is None and not call.audio.history
