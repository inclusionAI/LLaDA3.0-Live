"""Single-device GGML placement with a reserve for graphs, KV and other applications."""

import math
import re
from collections import defaultdict
from dataclasses import dataclass

from native import device_memory, devices, resolve_device
from speech import component_path

import gguf

MIB = 1 << 20


def block_sizes(path):
    # llama.cpp offloads the last N blocks first and the output head last.
    blocks = defaultdict(int)
    output = 0
    for t in gguf.GGUFReader(path).tensors:
        match = re.match(r"blk\.(\d+)\.", t.name)
        if match:
            blocks[int(match[1])] += t.n_bytes
        elif t.name != "token_embd.weight":
            output += t.n_bytes
    if not blocks or set(blocks) != set(range(len(blocks))):
        raise ValueError("Invalid Thinker block layout")
    return [math.ceil(blocks[i] / MIB) for i in reversed(range(len(blocks)))] + [math.ceil(output / MIB)]


def fit_layers(sizes, budget):
    for i, size in enumerate(sizes):
        if size > budget:
            return i
        budget -= size
    return len(sizes)


@dataclass
class Plan:
    thinker: str
    encoder: str
    talker: str | None
    gpu_layers: int
    budget_mib: int | None
    reserve_mib: int


def placement(args, voice):
    available = devices()
    target = resolve_device(args.device, available)
    speech = args.audio_device or args.device
    selected = resolve_device(speech, available)
    talker = speech if voice else None
    layers = args.gpu_layers
    if target == "cpu":
        return Plan(target, speech, talker, 0, None, 0)
    if layers is not None:
        return Plan(target, speech, talker, layers, None, 0)
    free, total = device_memory(target)
    budget = free // MIB if total else None
    if args.vram_mib is not None:
        budget = min(budget, args.vram_mib) if budget is not None else args.vram_mib
    # Unknown capacity is distinct from a full device. Do not assume unlimited memory.
    if budget is None:
        fallback = speech if args.audio_device and args.audio_device.lower() != "auto" else "cpu"
        return Plan(target, fallback, fallback if voice else None, 0, None, 0)

    reserve = 1280 + math.ceil(args.context / 128)
    if target.startswith(("MTL", "Vulkan")):
        reserve += 512
    remaining = budget - reserve
    encoder = speech
    if selected == target:
        # Keep continuous speech on the accelerator first. Never override explicit placement.
        for part, profile in (("talker", args.talker_profile), ("audio", args.audio_profile)):
            if part == "talker" and not voice:
                continue
            cost = math.ceil(component_path(args.model_root, part, profile).stat().st_size / MIB)
            if part == "talker":
                cost += math.ceil(args.voice_context * 0.5)
            if cost <= remaining or (args.audio_device and args.audio_device.lower() != "auto"):
                remaining -= cost
            elif part == "talker":
                talker = "cpu"
            else:
                encoder = "cpu"
    sizes = block_sizes(args.model_root / f"LLaDA3.0-Live-Thinker-{args.profile}.gguf")
    return Plan(target, encoder, talker, fit_layers(sizes, remaining), budget, reserve)
