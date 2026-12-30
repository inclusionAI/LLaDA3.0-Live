"""Run a LLaDA3 Live Thinker from a WAV file or a loopback WebSocket."""

import argparse
from importlib.util import find_spec
import json
from math import gcd
from pathlib import Path
import sys
import threading
import time

import numpy as np
from transformers import AutoTokenizer

from llada_live_thinker import LLaDA3LiveForConditionalGeneration

SAMPLES = 6400


def load_tokenizer(path):
    return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)


def load_model(path):
    return LLaDA3LiveForConditionalGeneration.from_pretrained(
        path,
        local_files_only=True,
        dtype="auto",
        device_map={"": 0},
    ).eval()


def add_backend_options(parser):
    on_mac = sys.platform == "darwin" and find_spec("mlx") is not None
    parser.add_argument(
        "--backend",
        choices=("torch", "mlx"),
        default="mlx" if on_mac else "torch",
        help="mlx runs on Apple silicon with greedy AR decoding",
    )


def check_backend_options(parser, args):
    if args.backend == "mlx" and find_spec("mlx") is None:
        parser.error("--backend mlx needs the packages in requirements-mlx.txt")
    if args.backend == "mlx" and args.mode != "ar":
        parser.error("The MLX backend supports --mode ar only. Other modes need --backend torch")


def load_thinker(path, args):
    if args.backend == "torch":
        return load_model(path)
    from llada_live_mlx import load_model as load_mlx

    return load_mlx(path)


def load_talker(path, args):
    if args.backend == "torch":
        from llada_live_tts import LLaDA3LiveTalker

        return LLaDA3LiveTalker.from_pretrained(path)
    from llada_live_mlx import load_talker as load_mlx

    return load_mlx(path)


def add_prompt_options(parser, *, audio_only=False):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--system-prompt", type=Path)
    choices = ("delegate", "para") if audio_only else ("delegate", "para", "gui")
    group.add_argument("--prompt-preset", choices=choices)


def selected_prompt(args, model_dir):
    if args.system_prompt:
        return args.system_prompt.read_text(encoding="utf-8")
    if args.prompt_preset in (None, "delegate"):
        return None  # The model resolves its own default.
    duplex = json.loads((model_dir / "config.json").read_text())["duplex"]
    prompts = duplex.get("additional_system_prompts", {})
    if args.prompt_preset not in prompts:
        raise ValueError(f"Snapshot has no {args.prompt_preset!r} prompt")
    return prompts[args.prompt_preset]


def audio_chunks(path, tail=20):
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(audio):
        raise ValueError("Empty audio")
    wave = audio.mean(axis=1)
    if rate != 16000:
        factor = gcd(rate, 16000)
        wave = resample_poly(wave, 16000 // factor, rate // factor)
    frames = np.pad(wave, (0, (-len(wave)) % SAMPLES)).reshape(-1, SAMPLES)
    yield from frames
    for _ in range(tail):
        yield np.zeros(SAMPLES, dtype=np.float32)


def timed_step(session, audio, prefix=""):
    start = time.perf_counter()
    result = session.step(audio, prefix=prefix)
    result["step_ms"] = round(1000 * (time.perf_counter() - start), 2)
    return result


def serve(open_call, port, max_sessions):
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.server import serve as listen

    # Bound resident KV independently of serialized execution. Never hold a GPU
    # lock while receiving audio, waiting on a backend, or writing to a client.
    slots = threading.BoundedSemaphore(max_sessions)
    gpu = threading.Lock()

    def handler(ws):
        if not slots.acquire(blocking=False):
            ws.close(1013, "No free HF session")
            return
        try:
            start = json.loads(ws.recv(timeout=15))
            if not isinstance(start, dict) or start.get("type") != "start":
                raise ValueError("Expected a start message")
            with gpu:
                call = open_call(start.get("system_prompt"))
            with call:
                ws.send(
                    json.dumps(
                        dict(
                            type="ready",
                            chunk_ms=400,
                            sample_rate=16000,
                            prefix_tokens=call.cache.length,
                        )
                    )
                )
                prefix = ""
                while True:
                    message = ws.recv(timeout=60)
                    if isinstance(message, str):
                        event = json.loads(message)
                        if not isinstance(event, dict):
                            raise ValueError("Expected a JSON object")
                        if event.get("type") == "end":
                            return
                        if event.get("type") != "prefix" or not isinstance(
                            event.get("text"), str
                        ):
                            raise ValueError("Expected prefix or end")
                        if len(prefix) + len(event["text"]) > 16384:
                            raise ValueError("Pending backend input too long")
                        prefix += event["text"]
                        continue
                    if len(message) != SAMPLES * 4:
                        raise ValueError("Expected 25600 bytes of float32 mono PCM")
                    audio = np.frombuffer(message, dtype="<f4").copy()
                    with gpu:
                        result = timed_step(call, audio, prefix)
                    prefix = ""
                    ws.send(json.dumps(result, ensure_ascii=False))
        except ConnectionClosed:
            pass
        except (ValueError, RuntimeError, TimeoutError) as exc:
            ws.send(
                json.dumps(dict(type="error", message=str(exc)), ensure_ascii=False)
            )
            ws.close(1011, "HF stream stopped")
        finally:
            slots.release()

    # Discard the warmup call, including all CNN/KV state, before accepting input.
    with open_call(None) as warm:
        for _ in range(9):
            warm.step(np.zeros(SAMPLES, np.float32))
    with listen(
        handler,
        "127.0.0.1",
        port,
        origins=[None],
        compression=None,
        max_size=65536,
        max_queue=4,
    ) as server:
        print(f"HF_DUPLEX_READY ws://127.0.0.1:{port}", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--audio", type=Path)
    group.add_argument("--port", type=int)
    parser.add_argument("--mode", choices=("ar", "self_spec"), default="ar")
    parser.add_argument("--sampling", choices=("greedy", "rejection"), default="greedy")
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--history-window", type=int, default=128)
    parser.add_argument("--seed", type=int)
    add_backend_options(parser)
    add_prompt_options(parser)
    parser.add_argument(
        "--tail", type=int, default=20, help="400 ms quiet chunks after EOF"
    )
    parser.add_argument("--capacity", type=int, default=32768)
    parser.add_argument("--max-sessions", type=int, default=4)
    args = parser.parse_args()
    if args.tail < 0 or args.max_sessions < 1:
        parser.error("Invalid tail or max-sessions")
    if args.sampling == "rejection" and args.mode != "self_spec":
        parser.error("--sampling rejection requires --mode self_spec")
    check_backend_options(parser, args)
    model_dir = args.model.resolve(strict=True)
    default = selected_prompt(args, model_dir)
    tokenizer = load_tokenizer(model_dir)
    model = load_thinker(model_dir, args)

    def open_call(prompt):
        return model.new_duplex_session(
            tokenizer,
            system_prompt=default if prompt is None else prompt,
            capacity=args.capacity,
            mode=args.mode,
            sampling=args.sampling,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            history_window=args.history_window,
            seed=args.seed,
        )

    if args.audio is not None:
        with open_call(None) as call:
            for chunk in audio_chunks(args.audio, args.tail):
                print(
                    json.dumps(timed_step(call, chunk), ensure_ascii=False), flush=True
                )
    else:
        if args.backend == "torch":
            model.prepare_duplex_audio()
        serve(open_call, args.port, args.max_sessions)


if __name__ == "__main__":
    main()
