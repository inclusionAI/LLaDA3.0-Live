"""Retain four native system prefixes exceeding the previous global 64K pool."""

import asyncio
import json
import os
from pathlib import Path

import httpx
from tokenizers import Tokenizer


async def main():
    async with httpx.AsyncClient(
        base_url=os.environ.get("DUPLEX_NATIVE_URL", "http://127.0.0.1:18892"),
        trust_env=False,
        timeout=120,
    ) as client:
        initial = (await client.get("/health")).json()
        assert not initial["gateway_sessions"]
        assert initial["kv_pool_tokens"] >= 262144
        tokenizer = Tokenizer.from_file(
            str(Path(os.environ["DUPLEX_LLADA_LIVE_MODEL"]) / "tokenizer.json")
        )
        piece = "无操作背景资料，编号甲乙丙丁戊己庚辛壬癸。\n"
        count = (20000 - initial["default_system_prompt"]["prefix_tokens"]) // len(
            tokenizer.encode(piece, add_special_tokens=False).ids
        )
        prompt = initial["default_system_prompt"]["text"] + "\n" + piece * count
        opened = []
        try:

            async def create():
                r = await client.post(
                    "/sessions",
                    json={"chunk_ms": 400, "tts": False, "system_prompt": prompt},
                )
                r.raise_for_status()
                opened.append(r.json())

            await asyncio.gather(*(create() for _ in range(4)))
            loaded = (await client.get("/health")).json()
            used = initial["kv_available_tokens"] - loaded["kv_available_tokens"]
            assert used > 65536, used
        finally:
            for item in opened:
                r = await client.delete("/sessions/" + item["session_id"])
                r.raise_for_status()
        final = (await client.get("/health")).json()
        assert final["kv_available_tokens"] == initial["kv_available_tokens"]
        report = dict(
            pool_tokens=initial["kv_pool_tokens"],
            context_tokens=initial["context_tokens"],
            sessions=len(opened),
            prefix_tokens=[i["system_prompt"]["prefix_tokens"] for i in opened],
            held_tokens=used,
            free_after_close=final["kv_available_tokens"],
        )
        Path("results/kv_pool_validation.json").write_text(json.dumps(report, indent=2))
        print("KV_POOL_PASS", json.dumps(report), flush=True)


asyncio.run(main())
