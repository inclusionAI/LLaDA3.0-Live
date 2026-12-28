"""Streaming protocol and CPU audio window tests without a checkpoint."""

import re

import numpy as np
import pytest
import torch

from llada_live_thinker.configuration_llada_live import LLaDA3LiveConfig
from llada_live_thinker.duplex_protocol import DuplexProtocol
from llada_live_thinker.modeling_llada_live import LLaDA3LiveForConditionalGeneration


class Tokenizer:
    vocab = {
        "<|im_start|>": 128,
        "<|im_end|>": 129,
        "<|audio_start|>": 130,
        "<|audio_pad|>": 131,
        "<|audio_end|>": 132,
        "<silence>": 133,
        "<listen>": 134,
        "<response>": 135,
        "<backchannel>": 136,
        "<|turn_eos|>": 137,
        "<delegation>": 138,
        "</delegation>": 139,
        "<|喜悦|>": 140,
        "<|语速快|>": 141,
        "<|语调高|>": 142,
        "<|音量大|>": 143,
        "<|粤语|>": 144,
    }
    eos_token_id = 129
    all_special_ids = list(vocab.values())

    def get_vocab(self):
        return self.vocab

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        pieces = re.findall(r"<[^>]+>|.", text, re.DOTALL)
        return [self.vocab[p] if p in self.vocab else ord(p) % 128 for p in pieces]

    def decode(self, ids, skip_special_tokens):
        assert not skip_special_tokens
        special = {v: k for k, v in self.vocab.items()}
        return "".join(special.get(i, chr(i)) for i in ids)


SPEC = dict(
    format="chatml_duplex_imend_400ms5_strict_v2",
    chunk_ms=400,
    max_text_tokens=5,
    ids=dict(silence=133, listen=134, response=135, backchannel=136, turn_eos=137, im_end=129),
)


@pytest.fixture
def protocol():
    return DuplexProtocol(Tokenizer(), SPEC)


def test_chatml_append_only_feedback(protocol):
    first, i = protocol.chunk_ids(first=True)
    following, j = protocol.chunk_ids(first=False, prefix="abc")
    assert first[i : i + 6] == [131] * 5 + [132]
    assert following == [10] + first[: i + 6] + [10, 97, 98, 99] + first[i + 6 :]
    assert j == i + 1
    assert protocol.chunk_ids(first=False)[0] == [10] + first
    with pytest.raises(ValueError, match="boundaries"):
        protocol.chunk_ids(first=False, prefix="feedback<|im_end|>")


def test_missing_state_keeps_single_or_split_delegations_private(protocol):
    for ids in ([138, 65, 139, 129], [138, 65, 129]):
        r = protocol.parse(ids)
        assert r["state"] == "invalid" and "invalid_first_state" in r["protocol_errors"]
        assert not r["delegations"] and not r["text"] and not r["text_token_ids"]
        assert r["token_ids"] == ids
    r = protocol.parse([135, 66, 139, 67, 137, 129])
    assert r["text"] == "C" and r["text_token_ids"] == [67]
    assert not r["delegations"] and r["turn_eos"]


@pytest.mark.parametrize(
    "middle, error",
    [
        ([66, 129], "invalid_first_state"),
        ([135, 66], "missing_im_end"),
        ([135, 140, 129], "protocol_token_in_delegation"),
    ],
)
def test_invalid_middle_chunk_cancels_only_the_open_task(protocol, middle, error):
    assert not protocol.parse([135, 138, 65, 129])["delegations"]
    bad = protocol.parse(middle)
    assert error in bad["protocol_errors"]
    assert not bad["delegations"] and not bad["text_token_ids"]
    closed = protocol.parse([135, 67, 139, 137, 129])
    assert not closed["text"] and not closed["delegations"]
    fresh = protocol.parse([135, 138, 68, 139, 137, 129])
    assert fresh["delegations"] == [dict(content="D")]
    assert not fresh["protocol_errors"]


def test_closed_task_and_listen_reset(protocol):
    first = protocol.parse([135, 140, 65, 138, 66, 129])
    assert first["attributes"] == ["喜悦"] and first["text"] == "A"
    assert first["delegation_started"] and not first["delegations"]
    last = protocol.parse([135, 67, 139, 137, 129])
    assert last["delegations"] == [dict(content="BC")] and not last["text"]
    protocol.parse([135, 138, 65, 129])
    protocol.parse([134, 129])
    interrupted = protocol.parse([135, 139, 129])
    assert not interrupted["delegations"]
    assert "unexpected_delegation_close" in interrupted["protocol_errors"]


@pytest.fixture
def model():
    # Use the real audio tower, projector, cache and decoding loop. Stub the
    # LM predictions below so a randomly initialized model emits valid blocks.
    text = dict(
        vocab_size=152,
        hidden_size=8,
        num_hidden_layers=0,
        rms_norm_eps=1e-6,
        max_position_embeddings=512,
        mask_token_id=145,
        pad_token_id=0,
        eos_token_id=129,
        tie_word_embeddings=False,
        self_spec_config=dict(block_size=8, valid_vocab_size=146),
    )
    audio = dict(
        d_model=8,
        downsample_hidden_size=4,
        num_mel_bins=8,
        n_window=50,
        n_window_infer=800,
        encoder_layers=1,
        encoder_attention_heads=2,
        encoder_ffn_dim=16,
        adapter_hidden_dim=8,
        adapter_output_dim=8,
    )
    config = LLaDA3LiveConfig(
        thinker_config=dict(
            text_config=text, audio_config=audio, audio_token_id=131, tie_word_embeddings=False
        ),
        tie_word_embeddings=False,
        duplex=dict(
            protocol=SPEC,
            feature_extractor={"feature_size": 8},
            system_prompt="hello",
            audio_left_context_chunks=8,
        ),
    )
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield LLaDA3LiveForConditionalGeneration(config).eval()
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("mode", ("self_spec", "ar"))
def test_duplex_audio_and_cache(model, mode):
    wave = np.zeros(6400, dtype=np.float32)
    with model.new_duplex_session(Tokenizer(), mode=mode, capacity=512) as call:
        before = call.cache.length
        for bad in (wave[:-1], wave + np.nan):
            with pytest.raises(ValueError, match="6400"):
                call.step(bad)
        with pytest.raises(ValueError, match="exhausted"):
            call.step(wave, prefix="a" * 512)
        assert call.cache.length == before and call.audio.seen == 0

        def force(module, inputs, logits):
            logits.zero_()
            logits[..., next(tokens)] = 1

        model.get_output_embeddings().register_forward_hook(force)
        windows = []
        model.thinker.audio_encoder.layers[0].register_forward_pre_hook(
            lambda module, inputs: windows.append(len(inputs[0]))
        )
        for seq in range(11):
            tokens = iter([134, 129, 129])
            r = call.step(wave, prefix="test" if seq == 2 else "")
            assert r["state"] == "listen" and r["seq"] == seq and not r["protocol_errors"]
            assert r["stats"]["mode"] == mode and r["stats"]["prefix_tokens"] == before
            assert r["cache_tokens"] == call.cache.length > before
            assert r["audio_context"]["visible_chunks"] == min(9, seq + 1)
            assert windows[-1] == min(9, seq + 1) * 5
            assert len(call.audio.history) <= 8
            before = call.cache.length
    assert call.cache is None and not call.audio.history
    with pytest.raises(RuntimeError, match="closed"):
        call.step(wave)


@pytest.mark.parametrize("mode", ("ar", "self_spec"))
def test_full_style_frame_ends_and_commits(model, mode):
    tokenizer = Tokenizer()
    labels = ["喜悦", "语速快", "语调高", "音量大", "粤语"]
    tags = "".join(f"<|{label}|>" for label in labels)
    frame = tokenizer.encode(
        f"<response>{tags}hello<|turn_eos|><|im_end|>", add_special_tokens=False
    )
    with model.new_duplex_session(tokenizer, mode=mode, capacity=512) as call:
        start = call.cache.length + len(call.protocol.chunk_ids(first=True)[0])

        def force_frame(module, inputs, logits):
            # Draft and verification rows predict the same continuation.
            offset = max(0, call.cache.length - start + 1)
            logits.zero_()
            for i, row in enumerate(logits):
                row[frame[min(offset + i, len(frame) - 1)]] = 1

        model.get_output_embeddings().register_forward_hook(force_frame)
        event = call.step(np.zeros(6400, dtype=np.float32))
        assert event["token_ids"] == frame and len(frame) == 13
        assert event["attributes"] == labels and event["text"] == "hello"
        assert event["turn_eos"] and event["chunk_eos"] and not event["protocol_errors"]
        assert call.cache.length == start + len(frame)


def test_broken_generation_closes_session(model):
    call = model.new_duplex_session(Tokenizer(), capacity=512)
    model.get_output_embeddings().register_forward_hook(lambda m, x, y: torch.zeros_like(y))
    with pytest.raises(RuntimeError, match="im_end"):
        call.step(np.zeros(6400, dtype=np.float32))
    assert call.cache is None and not call.audio.history
