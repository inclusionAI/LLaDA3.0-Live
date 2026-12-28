"""The single-GPU replay forwards only complete, spoken text."""

from types import SimpleNamespace

import pytest

from run_duplex import speech_fragments, synthesize_reply


def replay_inputs(events):
    def event(d):
        return dict(
            state=d.get("state", "response"),
            protocol_errors=d.get("errors", []),
            text_token_ids=d.get("ids", []),
            attributes=d.get("attrs", []),
            turn_eos=d.get("end", False),
            delegations=[{"content": "private"}],
        )

    def decode(ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return bytes(ids).decode("utf8", errors="replace")

    return SimpleNamespace(step=event), events, SimpleNamespace(decode=decode)


def fragments(*events):
    return list(speech_fragments(*replay_inputs(events)))


@pytest.mark.parametrize(
    "before, current, expected",
    [
        (["喜悦"], ["语速慢", "粤语"], "粤语"),
        (["语速快"], [], "语速非常快"),
        ([], ["喜悦"], "喜悦"),
        ([], [], ""),
    ],
)
def test_first_spoken_style_reaches_talker_without_buffering_reply(
    before, current, expected
):
    data = list("你".encode())
    requested = []

    def frames():
        yield {"attrs": ["上海话"], "end": True}
        yield {"attrs": ["四川话"]}
        yield {"state": "listen"}
        yield {"attrs": before}
        yield {"attrs": current, "ids": data[:2]}
        yield {"ids": data[2:]}
        requested.append("next")
        yield {"ids": list("好".encode()), "end": True}
        pytest.fail("read beyond the first spoken reply")

    def synthesize(text, *, instruct, language, seed, stats_out):
        assert instruct == expected and language == "chinese"
        assert next(text) == "你" and not requested
        return text

    stream = synthesize_reply(
        SimpleNamespace(synthesize_stream=synthesize),
        *replay_inputs(frames()),
        language="chinese",
        metrics={},
    )
    assert list(stream) == ["好"]
    assert requested == ["next"]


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
    with pytest.raises(ValueError, match="Incomplete UTF-8"):
        fragments({"ids": list("你".encode())[:2], "end": True})
