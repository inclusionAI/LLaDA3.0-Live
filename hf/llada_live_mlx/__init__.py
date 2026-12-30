"""MLX port of LLaDA3 Live for Apple silicon (greedy AR decoding)."""

import os

# On M5 GPUs MLX multiplies FP32 matrices at reduced precision by default. Routing
# and the recurrent KDA state need full FP32. MLX reads this before its first
# computation, so it is set on import. See https://github.com/ml-explore/mlx/issues/3534
os.environ.setdefault("MLX_ENABLE_TF32", "0")

from .session import MLXThinker, load_model  # noqa: E402


def load_talker(path):
    from .talker import load_talker as load

    return load(path)


__all__ = ["MLXThinker", "load_model", "load_talker"]
