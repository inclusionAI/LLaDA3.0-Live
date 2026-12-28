"""One Live session, one GUI owner. No transport, capture or desktop imports."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    seq: int
    goals: tuple[str, ...]


class Bridge:
    """Call these methods on the same event loop. Offload slow inference."""

    def __init__(self):
        self.last_seq = -1
        self.active = None

    def receive(self, event):
        """Accept native HF results or HF/SGLang Web preview chunks in stream order."""
        if event.get("type", "chunk") != "chunk":
            return None
        seq = event.get("seq")
        if type(seq) is not int or seq < 0:
            raise ValueError("Expected a non-negative integer seq")
        if seq <= self.last_seq:
            return None
        self.last_seq = seq
        if event.get("protocol_errors") or event.get("state") not in {
            "response", "backchannel"
        }:
            return None

        items = event.get("delegations")
        if not isinstance(items, list) or not items:
            return None
        goals = []
        for item in items:
            text = item.get("content") if isinstance(item, dict) else item
            if not isinstance(text, str) or not text.strip():
                return None
            goals.append(text.strip())

        # Preserve all tasks closed in one decision. For this interactive demo,
        # a later decision supersedes any pending plan, even with identical text.
        self.active = Request(seq, tuple(goals))
        return self.active

    def cancel(self):
        self.active = None

    def current(self, request):
        return request is not None and request is self.active
