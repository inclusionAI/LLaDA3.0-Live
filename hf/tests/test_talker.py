"""Offline CPU and optional CUDA checks for the local Talker."""

import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch

from llada_live_tts import LLaDA3LiveTalker, ReindexConfig
from llada_live_tts.modeling_talker import (
    _ZhTextSegments,
    _compact_kv,
    normalize_chinese,
    resolve_language,
    rotate_delta,
)
from llada_live_tts.runtime import StreamingRuntime, _insert_tts_pad, resolve_device


class TalkerTests(unittest.TestCase):
    def test_default_device(self):
        for available, expected in ((True, "cuda:0"), (False, "cpu")):
            with patch("torch.cuda.is_available", return_value=available):
                self.assertEqual(str(resolve_device()), expected)
                self.assertEqual(str(resolve_device("cpu")), "cpu")
                self.assertEqual(str(resolve_device("cuda:2")), "cuda:2")

    def test_live_segment_boundary_is_lazy(self):
        sentence = "好" * 99 + "。"
        pulled = []

        def packets():
            for packet in (sentence, "下一句", "。"):
                pulled.append(packet)
                yield packet

        source = _ZhTextSegments(packets(), reserve=0)
        stream = source.segments()
        segment = next(stream)
        self.assertEqual(next(segment), sentence)
        self.assertEqual(pulled, [sentence])
        self.assertEqual(list(segment), [])
        self.assertEqual(pulled, [sentence, "下一句"])
        self.assertTrue(source.pending)
        self.assertEqual("".join(next(stream)), "下一句。")
        self.assertFalse(source.pending)
        self.assertEqual(list(stream), [])

    def test_long_enumeration_stays_on_item_boundaries(self):
        text = "甲乙丙、" * 64 + "丁。"
        for width in (1, 7, len(text)):
            fragments = (text[i : i + width] for i in range(0, len(text), width))
            source = _ZhTextSegments(fragments, reserve=0)
            parts = ["".join(s) for s in source.segments()]
            self.assertEqual("".join(parts), text)
            self.assertEqual([len(part) for part in parts], [100, 100, 58])
            self.assertTrue(all(part.endswith("、") for part in parts[:-1]))

    def test_live_segments_across_fragment_sizes(self):
        sentence = "请把这句话读完整，" * 12 + "好的。"
        text = sentence * 3
        for size in (1, 7, 16, len(text)):
            fragments = (text[i : i + size] for i in range(0, len(text), size))
            source = _ZhTextSegments(fragments, reserve=0)
            self.assertEqual(["".join(s) for s in source.segments()], [sentence] * 3)
        for fragments in ([], [""], [None]):
            with self.assertRaises(ValueError):
                next(_ZhTextSegments(fragments, reserve=0).segments())

    def check_compaction(self, device):
        for layout, prefix in (("half", 3), ("interleaved", 2)):
            for recent in (0, 1, 5):
                with self.subTest(device=device, layout=layout, recent=recent):
                    # Views into an oversized allocation, alternating K and V.
                    base = torch.randn(6, 2, 2, 19, 8, device=device)
                    original = base.clone()
                    cache = list(base[:, 1:, :, -13:].unbind())
                    keep = list(range(prefix)) + list(range(13 - recent, 13))
                    ids = torch.tensor(keep, device=device)
                    result = _compact_kv(cache, ids, prefix, layout)
                    delta = torch.arange(len(keep), device=device) - ids
                    self.assertEqual(len(result), len(cache))
                    for i, value in enumerate(result):
                        expected = cache[i].index_select(2, ids)
                        if i % 2 == 0:
                            expected = rotate_delta(expected, delta, layout)
                        torch.testing.assert_close(value, expected, rtol=0, atol=0)
                    result[0].zero_()
                    self.assertTrue(torch.equal(base, original))

    def test_compaction_cpu(self):
        self.check_compaction("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_compaction_cuda(self):
        self.check_compaction("cuda")

    def test_short_history_does_not_compact(self):
        engine = object.__new__(LLaDA3LiveTalker)
        engine.rt = SimpleNamespace(device="cpu")
        talk, acoustic = [], []
        tc, mc, count, changed = engine._apply_reindex(
            talk, acoustic, 2, 4, 4, 8, ReindexConfig(keep_recent_frames=4)
        )
        self.assertFalse(changed)
        self.assertEqual(count, 8)
        self.assertIs(tc, talk)
        self.assertIs(mc, acoustic)

    def test_single_pad_across_fragments(self):
        ids = torch.arange(10)[None]
        for n in range(1, 10):
            first = _insert_tts_pad(ids[:, :n])
            second = _insert_tts_pad(ids[:, n:], first.size(1))
            self.assertEqual(
                torch.cat([first, second], 1).tolist(), _insert_tts_pad(ids).tolist()
            )

    def test_input_is_lazy(self):
        consumed = []

        def packets():
            consumed.append(1)
            yield "Hello"
            consumed.append(2)
            yield " world"

        runtime = StreamingRuntime()
        runtime.device = "cpu"
        runtime.carry_space = True
        runtime.pad_after = 4
        runtime.manifest = {"max_text_tokens": 4096}
        runtime.tokenizer = lambda *a, **k: {"input_ids": torch.arange(10)[None]}
        runtime.stages = {
            "text_embedding": SimpleNamespace(
                run=lambda row: {"text_values": row["text_ids"][..., None].float()}
            )
        }
        it = runtime._fragment_text_values(
            packets(), dict(text_tokens=0, input_fragments=0)
        )
        next(it)
        self.assertEqual(consumed, [1])
        it.close()
        self.assertEqual(consumed, [1])

    def test_reindex_preserves_prefix(self):
        engine = object.__new__(LLaDA3LiveTalker)
        engine.rt = SimpleNamespace(device="cpu")
        cfg = ReindexConfig(keep_recent_frames=4, mtp_keep_recent_frames=2)
        tk, tv = torch.randn(2, 1, 2, 12, 8)
        mk, mv = torch.randn(2, 1, 2, 11, 8)
        talk, acoustic, count, changed = engine._apply_reindex(
            [tk, tv], [mk, mv], 2, 4, 4, 11, cfg
        )
        self.assertTrue(changed)
        self.assertEqual(count, 8)
        torch.testing.assert_close(talk[0][:, :, :5], tk[:, :, :5])
        torch.testing.assert_close(
            talk[0][:, :, 5:], rotate_delta(tk[:, :, -4:], torch.full((4,), -3), "half")
        )
        torch.testing.assert_close(acoustic[0][:, :, :2], mk[:, :, :2])
        torch.testing.assert_close(
            acoustic[0][:, :, 2:],
            rotate_delta(mk[:, :, -2:], torch.full((2,), -7), "interleaved"),
        )

    def test_language(self):
        self.assertEqual(resolve_language("auto", "你好").canonical_lang, "chinese")
        self.assertEqual(resolve_language("auto", "Hello").canonical_lang, "english")

    def test_text_cleanup(self):
        self.assertEqual(normalize_chinese("你好🙂"), "你好")


if __name__ == "__main__":
    unittest.main()
