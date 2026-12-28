"""Check two interleaved calls on a local hf_duplex.py WebSocket server."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

from websockets.sync.client import connect

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hf_duplex import audio_chunks  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18777)
    args = parser.parse_args()
    with ExitStack() as stack:
        clients = [
            stack.enter_context(connect(f"ws://127.0.0.1:{args.port}", proxy=None))
            for _ in range(2)
        ]
        lengths = []
        for client in clients:
            client.send(json.dumps({"type": "start"}))
            ready = json.loads(client.recv(timeout=60))
            assert ready["type"] == "ready" and ready["chunk_ms"] == 400, ready
            lengths.append(ready["prefix_tokens"])
        spoken = 0
        for seq, wave in enumerate(audio_chunks(args.audio, tail=16)):
            clients[0].send(wave.astype("<f4").tobytes())
            clients[1].send(bytes(25600))
            for i, client in enumerate(clients):
                result = json.loads(client.recv(timeout=30))
                assert (
                    result.get("seq") == seq and not result["protocol_errors"]
                ), result
                assert result["cache_tokens"] > lengths[i]
                lengths[i] = result["cache_tokens"]
                if i == 0:
                    spoken += bool(result["text"])
                else:
                    assert not result["text"] and not result["delegations"], result
        for client in clients:
            client.send(json.dumps({"type": "end"}))
        assert spoken, "Use a short spoken question that elicits an answer"
        print(
            f"HF_SOCKET_PASS calls=2 spoken_chunks={spoken} final_cache_lengths={lengths}"
        )


if __name__ == "__main__":
    main()
