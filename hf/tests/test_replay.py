"""The single-GPU replay forwards only complete, spoken text."""

from types import SimpleNamespace

import pytest

from run_duplex import speech_fragments


def fragments(*events):
    def event(d):
        return dict(
            state=d.get("state", "response"),
            protocol_errors=d.get("errors", []),
            text_token_ids=d.get("ids", []),
            turn_eos=d.get("end", False),
            delegations=[{"content": "private"}],
        )

    def decode(ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return bytes(ids).decode("utf8", errors="replace")

    return list(
        speech_fragments(
            SimpleNamespace(step=event), events, SimpleNamespace(decode=decode)
        )
    )


def test_complete_utf8_and_private_tasks():
    data = list("你好".encode())
    assert fragments(
        {"state": "silence"},
        {"ids": data[:2]},
        {"ids": data[2:]},
        {"end": True},
        {"ids": [65]},
    ) == ["你好"]


def test_interrupt_ends_the_reply():
    assert fragments({"ids": [65]}, {"state": "listen"}, {"ids": [66]}) == ["A"]


def test_malformed_output_is_never_spoken():
    with pytest.raises(ValueError, match="invalid_first_state"):
        fragments({"ids": [65], "errors": ["invalid_first_state"]})
    with pytest.raises(ValueError, match="No spoken reply"):
        fragments({"state": "silence"})
