"""Offline cache and queue checks. These also run on hosts without MLX."""
from types import SimpleNamespace
import unittest

import numpy as np

from mlx_live.prepare import affine
from run_mlx import SpeechQueue, replay


class MLXTests(unittest.TestCase):
    def test_affine(self):
        x = np.random.default_rng(42).normal(size=(4, 3, 128)).astype("f")
        x[0] = .25
        for bits in (4, 8):
            q, s, b = affine(x, bits)
            if bits == 4:
                q = np.stack([q & 15, q >> 4], -1).reshape(x.shape)
            decoded = q.reshape(4, 3, 2, 64) * s[..., None].astype("f") + b[..., None]
            err = np.abs(decoded - x.reshape(decoded.shape))
            self.assertTrue(np.all(err <= s[..., None] * .51 + .003))
        with self.assertRaises(ValueError):
            affine(x[..., :-1], 4)

    def test_speech_cancel(self):
        def factory():
            stream = SimpleNamespace(end=False, done=False, ready=lambda: True)
            stream.add = lambda text, end: setattr(stream, "end", end)
            stream.tick = lambda: np.ones(1920)
            return stream

        queue = SpeechQueue(factory)
        event = dict(state="response", text="OK", turn_eos=False,
                     delegation_started=True, protocol_errors=[])
        queue.update(event)
        self.assertTrue(queue.queue[0].end)
        queue.update(dict(event, state="backchannel", text=""))
        self.assertEqual(len(queue.queue), 1)
        events = list(replay([dict(event, state="listen", text="")], queue))
        self.assertEqual(len(events), 1)
        self.assertFalse(queue.queue)


if __name__ == "__main__":
    unittest.main()
