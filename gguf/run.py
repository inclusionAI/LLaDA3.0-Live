"""Run the full duplex GGUF chain with GGML and llama.cpp."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np
from native import PROFILES, devices

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hf"))
from hf_duplex import (
    add_prompt_options,
    audio_chunks,
    selected_prompt,
    serve,
    timed_step,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--model-root", type=Path)
    parser.add_argument(
        "--device", default="auto", help="GGML device: auto, cpu, cuda, metal, vulkan, or a listed name"
    )
    parser.add_argument("--profile", choices=["BF16", *PROFILES], default="Q4_K_M")
    parser.add_argument(
        "--talker-profile", choices=["original", "Q4_0", "Q4_0_MTP", "Q5_0", "Q8_0"], default="original"
    )
    parser.add_argument("--audio-profile", choices=["original", "Q8_0"], default="original")
    memory = parser.add_mutually_exclusive_group()
    memory.add_argument("--gpu-layers", type=int, help="Override automatic placement")
    memory.add_argument("--vram-mib", type=int, help="Cap estimated device budget including reserve")
    parser.add_argument("--no-self-check", action="store_true", help="Skip the Web startup timing check")
    parser.add_argument("--audio-device", help="Override placement of both speech graphs")
    parser.add_argument("--split-prefill", action="store_true", help="Run the three-pass reference path")
    parser.add_argument("--engine", choices=["ggml", "torch"], default="ggml")
    parser.add_argument(
        "--reference-decode", action="store_true", help="Copy full logits and select tokens in NumPy"
    )
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--voice-context", type=int, default=256)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--port", type=int, default=18884)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--tail", type=int, default=40)
    parser.add_argument("--output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--self-check", action="store_true", help="Run a local duplex probe and exit")
    group.add_argument("--web", action="store_true")
    group.add_argument("--socket", action="store_true")
    group.add_argument("--audio", type=Path)
    add_prompt_options(parser, audio_only=True)
    args = parser.parse_args()
    if args.list_devices:
        print(json.dumps(devices(), ensure_ascii=False))
        return
    if not args.model_root or not (args.audio or args.web or args.socket or args.self_check):
        parser.error("Supply --model-root and one of --audio, --web, --socket or --self-check")
    if args.threads < 1 or args.tail < 0 or (args.output and not args.audio):
        parser.error("Use positive threads, a nonnegative tail and --output only with --audio")
    if not args.audio and (args.system_prompt or args.prompt_preset):
        parser.error("Set the prompt per connection when using --web or --socket")
    if (args.gpu_layers is not None and args.gpu_layers < 0) or (
        args.vram_mib is not None and args.vram_mib < 1
    ):
        parser.error("Use nonnegative GPU layers or a positive MiB budget")
    probe_supported = args.engine == "ggml" and not (args.reference_decode or args.split_prefill)
    if args.self_check and (not probe_supported or args.no_self_check):
        parser.error("--self-check requires standard GGML decoding without --no-self-check")
    if args.engine == "torch":
        if args.audio_profile != "original" or args.vram_mib is not None:
            parser.error("Audio Q8 and automatic device budgets require GGML")
        if args.gpu_layers is None:
            args.gpu_layers = 100
        args.audio_device = args.audio_device or "auto"
        if args.device != "auto" or args.audio_device not in ("auto", "cuda", "mps", "cpu"):
            parser.error("Torch uses --audio-device auto, cpu, cuda or mps")
        import torch
        from reference import Thinker, load_talker

        torch.set_num_threads(args.threads)
        model = Thinker(
            args.model_root,
            args.profile,
            args.audio_device,
            args.gpu_layers,
            args.threads,
            split_prefill=args.split_prefill,
        )

        def voice_model():
            return load_talker(args.model_root, args.audio_device, args.talker_profile)
    else:
        from placement import placement
        from session import Thinker
        from speech import Talker

        if not 256 <= args.context <= 131072 or not 16 <= args.voice_context <= 8192:
            parser.error("Choose context in [256, 131072] and voice context in [16, 8192]")
        try:
            plan = placement(args, bool(args.output or args.web or args.self_check))
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))
        print(json.dumps({"placement": vars(plan)}), file=sys.stderr, flush=True)
        model = Thinker(
            args.model_root,
            args.profile,
            plan.encoder,
            plan.gpu_layers,
            args.threads,
            context=args.context,
            audio_profile=args.audio_profile,
            thinker_device=plan.thinker,
            reference_decode=args.reference_decode,
            split_prefill=args.split_prefill,
        )

        def voice_model():
            return Talker(args.model_root, plan.talker, args.threads, args.talker_profile, args.voice_context)

    if args.socket:
        serve(lambda prompt: model.new_duplex_session(system_prompt=prompt), args.port, 1)
    elif args.web or args.self_check:
        args.mode, args.sampling = "ar", "greedy"
        voice = voice_model()
        if probe_supported and not args.no_self_check:
            from preflight import self_check

            result = self_check(model, voice)
            result.update(encoder=model.audio.engine.device, talker=voice.engine.device)
            print(
                json.dumps({"self_check": result}),
                file=sys.stdout if args.self_check else sys.stderr,
                flush=True,
            )
            if args.self_check:
                if result["cycles_over_budget"]:
                    raise SystemExit(2)
                return
            if result["cycles_over_budget"]:
                print("Warning: duplex work exceeded 400 ms. Playback may lag.", file=sys.stderr)
        from serve_web import serve_models

        asyncio.run(
            serve_models(
                args,
                model.tokenizer,
                model,
                voice,
                f"GGUF · {args.profile} / {args.audio_profile} / {args.talker_profile}",
            )
        )
    else:
        prompt = selected_prompt(args, args.model_root / "thinker")
        with model.new_duplex_session(system_prompt=prompt) as call:
            frames = audio_chunks(args.audio, args.tail)
            if not args.output:
                for pcm in frames:
                    print(json.dumps(timed_step(call, pcm), ensure_ascii=False))
                return
            import soundfile as sf
            from run_duplex import speech_fragments

            voice = voice_model()
            text = speech_fragments(call, frames, model.tokenizer)
            stats = {}
            with sf.SoundFile(args.output, "x", 24000, 1, format="WAV", subtype="PCM_16") as f:
                for packet in voice.synthesize_stream(text, language="chinese", seed=43, stats_out=stats):
                    if packet.size != 1920 or not np.isfinite(packet).all():
                        raise ValueError("Invalid audio packet")
                    f.write(packet.reshape(-1))
            if not stats.get("eos") or not stats.get("frames"):
                raise RuntimeError(f"Incomplete synthesis: {stats}")
            print(json.dumps(stats))


if __name__ == "__main__":
    main()
