"""Web assets and audio controls shared by both inference runtimes."""

from pathlib import Path

WEB = Path(__file__).resolve().parent


def call_error(error, fallback):
    """Keep raw token dumps out of protocol error messages."""
    message = str(error).lower()
    if "missing duplex im_end" in message or "missing im_end within" in message:
        return "未生成双工结束标记。请恢复提示词预设，在预设后追加自定义要求，再重新通话。"
    if "context exhausted" in message:
        return "已达到上下文上限，请重新通话。"
    return fallback
