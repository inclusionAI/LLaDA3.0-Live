"""Local HF Talker. Protocol helpers can be used without importing PyTorch."""

__all__ = ["LLaDA3LiveTalker", "ReindexConfig"]


def __getattr__(name):
    if name in __all__:
        from .modeling_talker import LLaDA3LiveTalker, ReindexConfig
        return {"LLaDA3LiveTalker": LLaDA3LiveTalker, "ReindexConfig": ReindexConfig}[name]
    raise AttributeError(name)
