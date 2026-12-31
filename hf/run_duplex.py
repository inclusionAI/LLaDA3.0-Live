"""Replay a single recorded question through the HF Thinker and Talker on GPU 0."""

import argparse
import json
from itertools import chain
from pathlib import Path

import numpy as np
import soundfile as sf

from hf_duplex import (
    add_prompt_options,
    audio_chunks,
    load_model,
    load_tokenizer,
    selected_prompt,
)
from llada_live_tts.instruct import select_instruct


def speech_fragments(call, frames, tokenizer, *, attributes=None):
    """Collect style tags up to the first complete spoken fragment of one reply."""
    if attributes is None:
        attributes = []
    pending = []
    started = False
    for wave in frames:
        event = call.step(wave)
        if event["protocol_errors"]:
            raise ValueError(event["protocol_errors"])
        if event["state"] == "listen" and (started or pending):
            break
        if event["state"] in ("response", "backchannel"):
            if not started:
                attributes.extend(event.get("attributes", ()))
            pending.extend(event["text_token_ids"])
            if pending:
                text = tokenizer.decode(pending, skip_special_tokens=False)
                if text and not text.endswith("\ufffd"):
                    pending.clear()
                    if started or text.strip():
                        started = True
                        yield text
        if event["turn_eos"] and (started or pending):
            break
        if (
            not started
            and not pending
            and (
                event["turn_eos"]
                or event["state"] in ("listen", "silence")
                or event.get("delegation_started")
            )
        ):
            attributes.clear()
    if pending:
        raise ValueError("Incomplete UTF-8 text at end of replay")
    if not started:
        raise ValueError("No spoken reply. Check the input and increase --tail.")


def synthesize_reply(talker, call, frames, tokenizer, language, metrics):
    # Talker builds its style prefix before it reads the first text fragment.
    attributes = []
    fragments = speech_fragments(call, frames, tokenizer, attributes=attributes)
    first = next(fragments)
    return talker.synthesize_stream(
        chain((first,), fragments),
        language=language,
        instruct=select_instruct(attributes),
        seed=43,
        stats_out=metrics,
    )


def main():
    import torch
    from llada_live_tts import LLaDA3LiveTalker

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-root",
        type=Path,
        required=True,
        help="Local HF snapshot containing thinker/ and talker/",
    )
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--language", choices=("chinese", "english"), default="chinese")
    parser.add_argument("--mode", choices=("ar", "self_spec"), default="ar")
    parser.add_argument("--sampling", choices=("greedy", "rejection"), default="greedy")
    parser.add_argument("--tail", type=int, default=80)
    add_prompt_options(parser, audio_only=True)
    args = parser.parse_args()
    if args.tail < 0 or (args.sampling == "rejection" and args.mode != "self_spec"):
        parser.error("Use a nonnegative tail and select self_spec for rejection")
    if not torch.cuda.is_available():
        parser.error("The combined example requires a CUDA GPU")
    thinker = args.model_root / "thinker"
    prompt = selected_prompt(args, thinker)
    tokenizer = load_tokenizer(thinker)
    model = load_model(thinker)
    talker = LLaDA3LiveTalker.from_pretrained(args.model_root / "talker")
    if talker.rt.device != model.device:
        raise RuntimeError("Expected both models on the first visible GPU")
    metrics = {}
    with model.new_duplex_session(
        tokenizer,
        system_prompt=prompt,
        mode=args.mode,
        sampling=args.sampling,
    ) as call:
        frames = audio_chunks(args.audio, args.tail)
        stream = synthesize_reply(
            talker, call, frames, tokenizer, args.language, metrics
        )
        with sf.SoundFile(
            args.output, "x", 24000, 1, format="WAV", subtype="PCM_16"
        ) as out:
            for pcm in stream:
                if pcm.size != 1920 or not np.isfinite(pcm).all():
                    raise RuntimeError("Invalid PCM frame")
                out.write(pcm.reshape(-1))
    if not metrics["eos"] or not metrics["frames"]:
        raise RuntimeError("Incomplete speech output")
    print(
        json.dumps(
            dict(
                device=str(model.device),
                talker_device=str(talker.rt.device),
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                **metrics,
            )
        )
    )


if __name__ == "__main__":
    main()
