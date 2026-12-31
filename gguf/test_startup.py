"""Budget, synthetic duplex timing and audio sidecar tests without model downloads."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from placement import MIB, fit_layers, placement
from preflight import report
from quantize_audio import ARCH, LINEAR, Q, convert

import gguf


class PlacementTests(unittest.TestCase):
    def setUp(self):
        root = Path(".")

        def component(root, part, profile):
            size = {"Q4_0": 2500, "original": 1235, "Q8_0": 673}[profile]
            return SimpleNamespace(stat=lambda: SimpleNamespace(st_size=size * MIB))

        mock = patch("placement.component_path", component)
        self.addCleanup(mock.stop)
        mock.start()
        self.args = SimpleNamespace(
            profile="Q4_K_M",
            device="auto",
            audio_device=None,
            gpu_layers=None,
            model_root=root,
            context=8192,
            voice_context=256,
            audio_profile="original",
            talker_profile="Q4_0",
            vram_mib=None,
        )
        for name, result in (
            ("devices", {"CUDA0": "test", "CPU": "host"}),
            ("device_memory", (8192 * MIB, 16384 * MIB)),
            ("block_sizes", [200] * 25),
        ):
            mock = patch(f"placement.{name}", return_value=result)
            self.addCleanup(mock.stop)
            setattr(self, name, mock.start())

    def test_fit(self):
        self.assertEqual(fit_layers([120, 130, 80], 250), 2)
        self.assertEqual(fit_layers([120, 130, 80], 249), 1)
        self.assertEqual(fit_layers([120, 130, 80], -1), 0)

    def test_memory(self):
        args = self.args
        initial = placement(args, True)
        self.assertEqual(initial.gpu_layers, 14)
        self.assertGreater(placement(args, False).gpu_layers, initial.gpu_layers)
        args.audio_profile = "Q8_0"
        self.assertEqual(placement(args, True).gpu_layers, 17)
        args.vram_mib = 12000
        self.assertEqual(placement(args, True).budget_mib, 8192)
        args.vram_mib = 4100
        small = placement(args, True)
        self.assertEqual((small.talker, small.encoder, small.gpu_layers), ("auto", "cpu", 0))
        args.vram_mib = 1024
        tiny = placement(args, True)
        self.assertEqual((tiny.talker, tiny.encoder, tiny.gpu_layers), ("cpu", "cpu", 0))

    def test_override(self):
        args = self.args
        args.device = "cpu"
        self.assertEqual(placement(args, True).gpu_layers, 0)
        args.device = "auto"
        args.gpu_layers = 7
        self.assertEqual(placement(args, True).gpu_layers, 7)
        self.device_memory.assert_not_called()
        args.gpu_layers = None
        args.audio_device = "cpu"
        self.assertEqual(placement(args, True).gpu_layers, 25)

    def test_unknown(self):
        self.device_memory.return_value = (0, 0)
        self.assertEqual(placement(self.args, True).gpu_layers, 0)
        self.args.vram_mib = 12288
        self.assertEqual(placement(self.args, True).gpu_layers, 25)
        self.device_memory.return_value = (0, 8192 * MIB)
        self.assertEqual(placement(self.args, True).gpu_layers, 0)

    def test_timing(self):
        self.assertEqual(report([(200, 200)])["status"], "within_budget")
        result = report([(245, 160), (220, 160), (10, 10)])
        self.assertEqual(result["cycles_over_budget"], 1)
        self.assertEqual(result["combined_ms_p50"], 380)
        self.assertEqual(result["status"], "over_budget")


class AudioTests(unittest.TestCase):
    def test_convert(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "thinker").mkdir()
            src = root / "thinker/audio.gguf"
            writer = gguf.GGUFWriter(src, ARCH)
            names = {"other": "multi_modal_projector.projector.0.weight"}
            for layer in range(32):
                for p in (
                    "fc1",
                    "fc2",
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.out_proj",
                ):
                    names[str(len(names))] = f"audio_encoder.layers.{layer}.{p}.weight"
            writer.add_string("llada_live.keys", json.dumps(names))
            x = np.arange(64, dtype=np.float16).reshape(2, 32)
            for k in names:
                writer.add_tensor(k, x)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            convert(root)
            for t in gguf.GGUFReader(root / "thinker/audio-Q8_0.gguf").tensors:
                if LINEAR.fullmatch(names[t.name]):
                    self.assertEqual(t.tensor_type, Q.Q8_0)
                    np.testing.assert_allclose(gguf.dequantize(t.data, Q.Q8_0), x, atol=0.26)
                else:
                    np.testing.assert_array_equal(t.data, x)
            with self.assertRaises(FileExistsError):
                convert(root)


if __name__ == "__main__":
    unittest.main()
