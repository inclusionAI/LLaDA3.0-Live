"""Wait for a local service to warm up and verify the selected deployment."""

import json
import os
from pathlib import Path
import sys
import time
import urllib.request


def verify(health):
    runtime = os.getenv("DUPLEX_MTP_RUNTIME", "sglang")
    backend = f"mtp-llada-live-{runtime}"
    model = Path(os.environ["DUPLEX_LLADA_LIVE_MODEL"])
    if Path(health["model"]).resolve() != model.resolve():
        raise SystemExit("Unexpected foreground model")
    tts = health["tts"]
    if (tts["backend"], tts["speaker"], tts["token_transport"]) != (
        backend,
        os.environ["DUPLEX_TALKER_SPEAKER"],
        "llada_live_ids",
    ):
        raise SystemExit("Unexpected Talker backend, speaker or token transport")
    return tts["ready_workers"] == int(os.getenv("DUPLEX_TTS_WORKERS", "4"))


def wait(service, url):
    pid = int(Path(f"results/{service}.pid").read_text())
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            raise SystemExit(f"{service} exited during startup. See logs/{service}.log")
        try:
            with opener.open(url + "/health", timeout=2) as response:
                if service == "engine":
                    return
                health = json.load(response)
                if health["ready"] and verify(health):
                    return
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise SystemExit(f"Warmup timed out. See logs/{service}.log")


if __name__ == "__main__":
    wait(*sys.argv[1:])
