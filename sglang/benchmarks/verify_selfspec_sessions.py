"""Compare isolated and interleaved sessions on the same upstream engine.

This checks KV ownership and admission; it does not claim duplex checkpoint
compatibility or four-way call realtime performance.
"""

import argparse
import json
from pathlib import Path
import time
import uuid

import httpx
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18895")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    prefixes = [
        encode(
            "<|im_start|>system\n只回复用户给出的数字。<|im_end|>\n<|im_start|>user\n我的数字是"
            + code
            + "。<|im_end|>\n<|im_start|>assistant\n"
        )
        for code in ("1111", "2222", "3333", "4444")
    ]
    inputs = [
        encode("<think>\n</think>\n"),
        encode(
            "\n<|im_start|>user\n再说一遍我的数字。<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
        ),
    ]
    active = set()
    sizes = {}
    with httpx.Client(base_url=args.url, trust_env=False, timeout=30) as client:

        def request(route, body):
            response = client.post(route, json=body)
            response.raise_for_status()
            return response.json() if response.content else None

        def generate(sid, ids, maximum):
            return request(
                "/generate",
                dict(
                    input_ids=ids,
                    session_params={"id": sid},
                    sampling_params=dict(
                        temperature=0,
                        max_new_tokens=maximum,
                        stop_token_ids=[157198],
                        skip_special_tokens=False,
                        no_stop_trim=True,
                    ),
                ),
            )

        def open_session(index):
            sid = "selfspec_validation_" + uuid.uuid4().hex
            assert (
                request(
                    "/open_session",
                    dict(session_id=sid, capacity_of_str_len=32768, streaming=True),
                )
                == sid
            )
            active.add(sid)
            reply = generate(sid, prefixes[index], 0)
            assert not reply.get("output_ids"), reply
            sizes[sid] = len(prefixes[index])
            return sid

        def close_session(sid):
            request("/close_session", {"session_id": sid})
            active.remove(sid)

        def turn(sid, ids):
            before = sizes[sid]
            began = time.perf_counter()
            reply = generate(sid, ids, 8)
            meta = reply["meta_info"]
            assert meta["cached_tokens"] >= before - 1, (before, meta)
            sizes[sid] += len(ids) + len(reply["output_ids"])
            return dict(
                ids=reply["output_ids"],
                raw=tok.decode(reply["output_ids"], skip_special_tokens=False),
                cached_tokens=meta["cached_tokens"],
                previous_tokens=before,
                wall_ms=(time.perf_counter() - began) * 1000,
            )

        try:
            baseline = []
            for index in range(4):
                sid = open_session(index)
                baseline.append([turn(sid, ids) for ids in inputs])
                close_session(sid)
            sessions = [open_session(i) for i in range(4)]
            interleaved = [[] for _ in sessions]
            for ids in inputs:
                for index, sid in enumerate(sessions):
                    interleaved[index].append(turn(sid, ids))
            for expected, actual in zip(baseline, interleaved):
                assert [row["ids"] for row in expected] == [
                    row["ids"] for row in actual
                ], (expected, actual)
            for sid in sessions:
                close_session(sid)
            report = dict(
                passed=True,
                sessions=4,
                turns_per_session=len(inputs),
                kv_reused=True,
                isolation_vs_individual=True,
                baseline=baseline,
                interleaved=interleaved,
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
            print("SELFSPEC_SESSION_ISOLATION_PASS", str(args.output), flush=True)
        finally:
            for sid in list(active):
                close_session(sid)


if __name__ == "__main__":
    main()
