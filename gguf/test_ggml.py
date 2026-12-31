"""Offline checks for the dependency-light entry points and stream boundaries."""

import ctypes as C
import sys
import unittest
from types import SimpleNamespace

import numpy as np

PRELOADED = set(sys.modules)

import run
import run_duplex
import serve_web
from duplex_common import log_mel
from native import GreedyCache, library, resolve_device, devices
from speech import Graphs, Q, Talker, mask, speech_lib


class NativeTests(unittest.TestCase):
    def test_no_framework_imports(self):
        self.assertFalse({"torch", "transformers", "triton", "mlx"} & (sys.modules.keys() - PRELOADED))
        self.assertTrue(callable(run.main))
        self.assertTrue(callable(run_duplex.speech_fragments))
        self.assertTrue(callable(serve_web.serve_models))

    def test_bridge(self):
        self.assertTrue(library().live_next)
        self.assertTrue(speech_lib().speech_build)

    def test_devices(self):
        self.assertIn("CPU", devices())
        available = {"CPU": "host", "Vulkan0": "llvmpipe", "Vulkan1": "discrete"}
        self.assertEqual(resolve_device("auto", available), "Vulkan1")
        self.assertEqual(resolve_device("vulkan", available), "Vulkan0")
        self.assertEqual(resolve_device("vulkan1", available), "Vulkan1")
        self.assertEqual(resolve_device("auto", {"Vulkan0": "llvmpipe"}), "cpu")
        with self.assertRaises(ValueError):
            resolve_device("metal", available)
        available["MTL0"] = "integrated"
        self.assertEqual(resolve_device("auto", available), "MTL0")
        self.assertEqual(resolve_device("metal", available), "MTL0")
        available["CUDA0"] = "discrete"
        self.assertEqual(resolve_device("auto", available), "CUDA0")

    def test_host_table(self):
        import gguf

        values = np.arange(128, dtype=np.float32).reshape(4, 32)
        graph = Graphs.__new__(Graphs)
        graph.handle = 1
        rows = gguf.quantize(values, Q.Q8_0)
        graph.text_table = Q.Q8_0, rows
        copied = {}

        def io(handle, name, key, data, size, read):
            copied[key] = np.frombuffer(C.string_at(data, size), dtype=np.float32)
            return 0

        graph.lib = SimpleNamespace(speech_io=io, speech_run=lambda *a: 0)
        graph.run("talk", {}, id=2)
        np.testing.assert_allclose(copied[b"text"], gguf.dequantize(rows, Q.Q8_0)[2])
        for bad in (-1, len(rows)):
            with self.assertRaises(ValueError):
                graph.run("talk", {}, id=bad)

    def test_audio(self):
        mel = log_mel(np.zeros(6400, np.float32))
        self.assertEqual(mel.shape, (128, 40))
        np.testing.assert_allclose(mel, -1.5)
        self.assertEqual(np.count_nonzero(mask(45, 4) == 0), 5)
        self.assertEqual(np.count_nonzero(mask(45, 54) == 0), 45)

    def test_delimiter(self):
        recorded = []
        tokens = iter((6, 9, 9, 9, 9, 9))

        def step(handle, ids, audio, n, offset):
            recorded.append((list((C.c_int32 * n).from_address(ids)), offset, bool(audio)))
            return next(tokens)

        def feed(handle, ids, audio, n, offset, output):
            recorded.append((list((C.c_int32 * n).from_address(ids)), offset, bool(audio)))
            return 0

        lib = SimpleNamespace(
            live_next=step, live_context=lambda *a: 1, live_end=lambda *a: None, live_eval_batch=feed
        )
        cache = GreedyCache(SimpleNamespace(lib=lib, handle=1), 40, 1, [4, 3])
        ids = [1] + [5] * 5 + [2]
        z = np.zeros((5, 1536), np.float32)
        self.assertEqual(cache.generate(ids, 1, z, 9), [6, 9])
        self.assertEqual(cache.generate(ids, 1, z, 9), [9])
        self.assertEqual(
            recorded,
            [
                ([4, 3], 0, False),
                (ids, 1, True),
                ([6], 0, False),
                ([9], 0, False),
                (ids, 1, True),
                ([9], 0, False),
            ],
        )
        self.assertEqual(cache.length, 19)
        with self.assertRaises(ValueError):
            cache.generate(ids, 1, z, 9, limit=20)
        with self.assertRaises(ValueError):
            cache.generate(ids, 1, z, 9, forced=[8, 9, 9])
        self.assertEqual(cache.generate(ids, 1, z, 9, forced=[4, 5, 9]), [4, 5, 9])
        self.assertEqual([x[0] for x in recorded[-3:]], [[4], [5], [9]])
        self.assertEqual(cache.length, 29)
        cache.close()
        with self.assertRaises(ValueError):
            cache.generate(ids, 1, z, 9)

    def test_full_reply_with_five_style_tags(self):
        # A complete styled reply needs a thirteenth slot for im_end.
        reply = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
        tokens = iter(reply)
        lib = SimpleNamespace(
            live_next=lambda *args: next(tokens),
            live_context=lambda *args: 1,
            live_eval_batch=lambda *args: 0,
            live_end=lambda *args: None,
        )
        ids = [1] + [5] * 5 + [2]
        capacity = 1 + len(ids) + len(reply)
        cache = GreedyCache(SimpleNamespace(lib=lib, handle=1), capacity, 1, [4])
        self.assertEqual(cache.generate(ids, 1, np.zeros((5, 1536)), 13), reply)
        self.assertEqual(cache.length, capacity)
        cache.close()

    def test_lazy_speech_segments(self):
        def source():
            yield "马上"
            yield "回答。" + "今天是好天气。" * 20

        segments = Talker.segments(source())
        parts = next(segments)
        self.assertEqual(next(parts), "马上")
        text = ["马上" + "".join(parts)] + ["".join(x) for x in segments]
        self.assertGreater(len(text), 1)
        self.assertEqual("".join(text), "".join(source()))
        self.assertTrue(all(t.endswith("。") for t in text))
        self.assertEqual([len("".join(p)) for p in Talker.segments(["A" * 180])], [168, 12])

    def test_fragment_boundaries(self):
        voice = Talker.__new__(Talker)
        voice.cfg = dict(default_pad_after=4, tts_pad_token_id=99)

        def encode(raw, **kwargs):
            text = raw.split("\n")[1].split("<")[0]
            return SimpleNamespace(ids=[1] * 3 + list(text.encode()) + [2] * 5)

        voice.tokenizer = SimpleNamespace(encode=encode)
        self.assertEqual(list(voice.tokens(["abc ", "de"])), [97, 98, 99, 32, 99, 100, 101])


if __name__ == "__main__":
    unittest.main()
