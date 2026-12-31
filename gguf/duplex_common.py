"""Shared Live preprocessing without a tensor framework."""

import numpy as np
from tokenizers import Tokenizer

# State, up to five style tags, five text tokens, turn_eos and im_end.
MAX_DUPLEX_TOKENS = 1 + 5 + 5 + 2


def mel_filters():
    # Slaney scale, 16 kHz input and a 400-sample FFT.
    hz = np.linspace(0, 8000, 201)[:, None]
    step = np.log(6.4) / 27
    m = np.linspace(0, 15 + np.log(8) / step, 130)
    edges = np.where(m < 15, 200 / 3 * m, 1000 * np.exp((m - 15) * step))
    left = (hz - edges[:-2]) / np.diff(edges)[:-1]
    right = (edges[2:] - hz) / np.diff(edges)[1:]
    return np.maximum(0, np.minimum(left, right)) * 2 / (edges[2:] - edges[:-2])


mel = mel_filters()


def log_mel(x):
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (200, 200), mode="reflect"), 400)[::160][
        :-1
    ]
    power = np.abs(np.fft.rfft(frames * np.hanning(401)[:-1], axis=1)) ** 2
    a = np.log10(np.maximum(1e-10, power @ mel)).T
    return (np.maximum(a, a.max() - 8) / 4 + 1).astype(np.float32)


class Tok:
    def __init__(self, root):
        self.t = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.eos_token_id = self.t.token_to_id("<|im_end|>")
        self.all_special_ids = [i for i, v in self.t.get_added_tokens_decoder().items() if v.special]

    def encode(self, text, **kw):
        return self.t.encode(text, **kw).ids

    def decode(self, ids, **kw):
        return self.t.decode(list(ids), **kw)

    def get_vocab(self):
        return self.t.get_vocab()
