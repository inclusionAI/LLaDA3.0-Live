"""Small offline checks. No GPU, model download or compiled bridge needed."""
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import gguf
import numpy as np
import torch
from safetensors.torch import save_file

from components import AUDIO, TALKER, TALKER_TYPES, TEXT, Q, Weights, copy_assets, export_component, pack
from native import Cache, VOCAB
from reference import Call
from packed import linear, lookup


class LiveTests(unittest.TestCase):
    def test_importance(self):
        from calibrate import normalized
        from fit import fit_rows

        counts = np.array([8, 0])
        observations = np.zeros((2, 64))
        observations[0, 0] = 128
        observations[0, 1:] = 1
        weights = normalized(observations, counts)
        np.testing.assert_allclose(weights[0], weights[1])
        self.assertGreater(weights.min(), 0)
        w = torch.from_numpy(weights[0])
        rows = torch.randn(16, 64, generator=torch.Generator().manual_seed(42))
        rows[0] = 0
        rows[1, 6] = 50
        for kind in TALKER_TYPES.values():
            base = gguf.dequantize(pack(rows, kind), kind)
            fitted = gguf.dequantize(fit_rows(rows, kind, w), kind)
            self.assertTrue(np.isfinite(fitted).all())

            def loss(decoded):
                errors = (rows.numpy() - decoded) ** 2 * weights[0]
                return errors.reshape(-1, 32).sum(1)

            self.assertTrue(np.all(loss(fitted) <= loss(base) + 1e-6))
            with self.assertRaises(ValueError):
                pack(rows, kind, np.zeros((1, 64), np.float32))

    def test_sidecar(self):
        values = {
            "audio_encoder." + "block." * 12 + "weight": torch.randn(3, 4).bfloat16(),
            "multi_modal_projector.weight": torch.randn(4, 5),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "audio.gguf"
            source = {"thinker." + k: v for k, v in values.items()}
            source["thinker.language_model.test"] = torch.ones(1)
            save_file(source, root / "model.safetensors")
            export_component(root, path, AUDIO)
            with self.assertRaises(ValueError):
                Weights(path, arch=TALKER)
            with Weights(path, arch=AUDIO) as data:
                self.assertEqual(set(data.keys()), set(values))
                retained = {k: data.get_tensor(k) for k in data.keys()}
            for k, v in retained.items():
                self.assertEqual(v.dtype, values[k].dtype)
                self.assertTrue(torch.equal(v, values[k]))

    def test_packed_sidecar(self):
        first = "talker.model.layers.0.self_attn.q_proj.weight"
        original = "mtp.shared.0.attn.qkvg.weight"
        ids = torch.tensor([[1, 7, 4, 1]])
        values = {key: torch.randn(8, 128).bfloat16() for key in (TEXT, first, original)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_file(values, root / "model.safetensors")
            for profile, kind in TALKER_TYPES.items():
                path = root / "talker.gguf"
                export_component(root, path, TALKER, profile)
                with Weights(path) as data:
                    self.assertEqual(data.profile, profile)
                    self.assertTrue(torch.equal(data.get_tensor(original), values[original]))
                    self.assertEqual(data.get_tensor(first).dtype, torch.uint8)
                    self.assertEqual(data.tensors[first].tensor_type, kind)
                    self.assertEqual(data.tensors[TEXT].tensor_type, Q.Q8_0)
                    table = data.get_tensor(TEXT)
                    ref = torch.from_numpy(gguf.dequantize(table.numpy(), Q.Q8_0))
                    torch.testing.assert_close(lookup(ids, table), ref[ids], rtol=0, atol=0)

    def check_linear(self, device, tolerance):
        rng = torch.Generator().manual_seed(123)
        for kind in TALKER_TYPES.values():
            for k in (2048, 6144):
                x = torch.randn(2, 3, k, generator=rng)
                w = pack(torch.randn(64, k, generator=rng), kind)
                expected = x @ torch.from_numpy(gguf.dequantize(w, kind)).T
                actual = linear(x.to(device), torch.from_numpy(w).to(device), kind).cpu()
                # GGML's CPU dot kernel also quantizes the input to Q8.
                error = torch.linalg.norm(actual - expected) / torch.linalg.norm(expected)
                self.assertLess(float(error), tolerance)

    @unittest.skipUnless(any(Path(__file__).parent.glob("liblive.*")), "Build the bridge first")
    def test_packed_cpu(self):
        self.check_linear("cpu", 0.015)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_packed_cuda(self):
        self.check_linear("cuda", 1e-5)

    def test_data_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            dst = src / "dest"
            dst.mkdir()
            (src / "config.json").write_text('{"auto_map": {}, "duplex": {}}')
            (src / "remote.py").touch()
            copy_assets(src, dst)
            self.assertEqual(list(dst.iterdir()), [dst / "config.json"])
            self.assertNotIn("auto_map", (dst / "config.json").read_text())

    def test_mask_and_commit(self):
        history = []

        def feed(x, *, audio=False, output=True):
            history.append("wave" if audio else list(x))
            if output:
                # The mask has the largest logit. The next choice is text, then EOS.
                return np.array([9.0, 1.0, 2.0 if len(history) == 3 else 0.0])

        obj = NS(model=NS(split_prefill=True, thinker=NS(config=NS(text_config=NS(mask_token_id=0)))),
                 cache=NS(feed=feed), protocol=NS(im_end=1), max_new_tokens=12)
        result = Call._generate(obj, [8] + [7] * 5 + [6], 1, torch.zeros(1, 5, 1536))
        self.assertEqual(result.sequences.tolist(), [[2, 1]])
        self.assertEqual(history, [[8], "wave", [6], [2], [1]])

    def test_mixed_prefill(self):
        from unittest.mock import Mock

        cache = Cache.__new__(Cache)
        cache.close = NS(alive=True)
        cache.capacity, cache.length, cache.handle = 7, 0, 1
        cache.logits = np.zeros(VOCAB, np.float32)
        evaluate = Mock(return_value=0)
        cache.model = NS(lib=NS(live_eval_batch=evaluate))
        ids = [8] + [7] * 5 + [6]
        z = np.ones((5, 1536), np.float32)
        for off in (-1, 3, 1.5):
            with self.assertRaises(ValueError):
                cache.prefill(ids, off, z)
        with self.assertRaises(ValueError):
            cache.prefill(ids, 1, z[:4])
        evaluate.assert_not_called()
        self.assertIs(cache.prefill(ids, 1, z), cache.logits)
        self.assertEqual(evaluate.call_args.args[3:5], (7, 1))
        self.assertEqual(cache.length, 7)
        with self.assertRaises(ValueError):
            cache.feed([1])
        evaluate.assert_called_once()

    def test_mtp_budget(self):
        from mtp import allocate, priorities

        key = "mtp.detail_projection.weight"
        weights = NS(keys=lambda: [key], get_tensor=lambda k: torch.ones(16, 64))
        scores = priorities(weights, {key: np.zeros((1, 64))})
        self.assertTrue(np.isfinite(scores[key][0]))
        with self.assertRaises(ValueError):
            priorities(weights, {key: np.zeros((1, 32))})
        plan = allocate({"low": (1., 8), "high": (2., 8)}, .5)
        self.assertEqual(plan, {"high": Q.Q8_0, "low": Q.Q4_0})

    def test_invalid_batch(self):
        cache = Cache.__new__(Cache)
        cache.close = NS(alive=True)
        for ids in ([VOCAB], [-1], [], [[2]]):
            with self.assertRaises(ValueError):
                Cache.feed(cache, ids)
        with self.assertRaises(ValueError):
            Cache.feed(cache, np.full((5, 1536), np.nan), audio=True)
        cache.close.alive = False
        with self.assertRaises(RuntimeError):
            Cache.feed(cache, [1])


if __name__ == "__main__":
    unittest.main()
