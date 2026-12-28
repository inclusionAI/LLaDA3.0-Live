"""Check CUDA weight packing on a CPU without launching Triton kernels."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from llada_live_thinker.modeling_llada_live import LLaDA3LiveDecoderLayer, LLaDA3LiveMLP

pytest.importorskip("triton")
from llada_live_thinker.experts_llada_live import Dense
from llada_live_thinker.modeling_llada_live_cuda import (
    LLaDA3LiveCudaCache,
    _check_config,
    _half_split_projection,
    _Layer,
)


def test_packed_views_roundtrip(tmp_path):
    source = LLaDA3LiveMLP(SimpleNamespace(hidden_size=8), 16).bfloat16()
    expected = {key: weight.clone() for key, weight in source.state_dict().items()}
    with torch.inference_mode():
        packed = Dense(source)
    assert source.gate_proj.weight.data_ptr() == packed.gate_up.data_ptr()
    assert source.up_proj.weight.data_ptr() == packed.gate_up[16:].data_ptr()
    save_file(source.state_dict(), tmp_path / "model.safetensors")
    actual = load_file(tmp_path / "model.safetensors")
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(16, 192, 2), (576, 2)])
def test_full_rope_pairs(shape):
    before = torch.arange(torch.Size(shape).numel()).reshape(shape)
    packed = _half_split_projection(before)
    assert torch.equal(packed[..., :-64, :], before[..., :-64, :])
    assert torch.equal(packed[..., -64:-32, :], before[..., -64::2, :])
    assert torch.equal(packed[..., -32:, :], before[..., -63::2, :])


def test_cache_scratch_is_not_committable():
    with torch.inference_mode():
        cache = LLaDA3LiveCudaCache("cpu", 7)
        cache.advance(7)
        assert cache.axis.numel() == cache.kv.size(1) == cache.capacity + 32
        with pytest.raises(ValueError, match="capacity"):
            cache.advance(1)
    assert cache.get_seq_length() == cache.offset.item() == 7
    cache.reset()
    assert cache.get_seq_length() == cache.offset.item() == 0


@pytest.mark.skipif(not os.getenv("LLADA_LIVE_MODEL"), reason="needs a local self-spec export")
@pytest.mark.parametrize("index", [0, 1, 3])
def test_checkpoint_layer_layout(index):
    """Check dense KDA, routed KDA and routed MLA against the exported tensors."""
    path = Path(os.environ["LLADA_LIVE_MODEL"])
    text = json.loads((path / "config.json").read_text())["thinker_config"]["text_config"]
    config = SimpleNamespace(**text)
    _check_config(config)
    with torch.device("meta"):
        layer = LLaDA3LiveDecoderLayer(config, index)
    prefix = f"thinker.language_model.model.layers.{index}."
    with safe_open(path / "model.safetensors", framework="pt") as file:
        source = {
            key.removeprefix(prefix): file.get_tensor(key) for key in file.keys() if key.startswith(prefix)
        }
        layer.load_state_dict(source, strict=True, assign=True)
        with torch.inference_mode():
            packed = _Layer(index, layer)
        actual = layer.state_dict()
        assert actual.keys() == source.keys()
        for key, value in actual.items():
            assert value.dtype == source[key].dtype and torch.equal(value, source[key]), key
        if index:
            for i, expert in enumerate(layer.mlp.experts):
                gate, up = packed.mlp.w13[i].chunk(2)
                assert expert.gate_proj.weight.data_ptr() == gate.data_ptr()
                assert expert.up_proj.weight.data_ptr() == up.data_ptr()
                assert expert.down_proj.weight.data_ptr() == packed.mlp.w2[i].data_ptr()
