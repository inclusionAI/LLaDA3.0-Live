"""Talker conditioning and incremental text input."""

import torch
from transformers import PreTrainedTokenizerFast

from .checkpoint import STAGES, Checkpoint, signature

TTS_PAD_TOKEN_ID = 151671


def _insert_tts_pad(
    ids: torch.Tensor, preceding_tokens: int = 0, pad_after: int = 4
) -> torch.Tensor:
    if pad_after <= 0:
        return ids
    offset = pad_after - preceding_tokens
    if not 0 < offset <= ids.shape[1]:
        return ids
    pad = ids.new_full((ids.shape[0], 1), TTS_PAD_TOKEN_ID)
    return torch.cat((ids[:, :offset], pad, ids[:, offset:]), dim=1)


class StreamingRuntime:
    """Common conditioning, prefix cache and streaming decode for a single worker."""

    def _initialize(self, tokenizer_path):
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(tokenizer_path / "tokenizer.json")
        )
        self.prefix_cache = {}
        self.pad_after = 4
        self.carry_space = True

        self.speakers = self.manifest["speakers"]
        self.vocab_size = int(self.manifest["vocab_size"])
        self.eos_id = int(self.manifest["codec_eos_id"])
        self.logits_topk = int(self.manifest.get("logits_topk", 50))

    def clear_prefix_cache(self):
        self.prefix_cache.clear()

    def _talker(
        self,
        embeds: torch.Tensor,
        logical_position: int,
        cache: list[torch.Tensor],
    ):
        m = self.manifest
        seq = embeds.shape[1]
        past = cache[0].shape[2]
        if past + seq > m["max_past"] + m["max_prefix_tokens"] + 1:
            raise ValueError(f"Talker cache {past}+{seq} exceeds cache capacity")
        positions = torch.arange(
            logical_position,
            logical_position + seq,
            device=self.device,
            dtype=torch.long,
        )
        positions = positions.reshape(1, 1, seq, 1).expand(1, 3, seq, 1).contiguous()
        mask = torch.zeros(1, 1, seq, past + seq, device=self.device)
        mask[:, :, :, 0] = -1e4
        values = dict(input_embeds=embeds, position_ids=positions, attention_bias=mask)
        for i, (k, v) in enumerate(zip(cache[::2], cache[1::2])):
            values[f"talker_past_{i}_k"] = k
            values[f"talker_past_{i}_v"] = v
        out = self.stages["talker"].run(values)
        new_cache = [
            out[f"talker_present_{i}_{s}"]
            for i in range(m["talker_layers"])
            for s in ("k", "v")
        ]
        return out["hidden"], out["logits0"], new_cache

    def _normalize_lang(self, language: str) -> str:
        normalized = (language or "auto").strip().lower()
        if normalized in ("zh", "chinese"):
            return "chinese"
        if normalized in ("en", "english"):
            return "english"
        return "auto"

    def _prefix(self, speaker: str, language: str, instruct: str, use_cache: bool):
        spk = speaker.strip().lower()
        lang = self._normalize_lang(language)
        ins = (instruct or "").strip()
        key = (spk, lang, ins)
        if use_cache and key in self.prefix_cache:
            return self.prefix_cache[key], True
        m = self.manifest
        header_key = f"header_{spk}_{lang}"
        if header_key not in self.conditioning:
            raise ValueError(f"Missing conditioning header: {header_key}")
        header = self.conditioning[header_key]
        if ins:
            ins_ids = self.tokenizer(
                f"<|im_start|>user\n{ins}<|im_end|>\n",
                return_tensors="pt",
                padding=False,
            )["input_ids"]
            ins_ids = ins_ids.to(device=self.device, dtype=torch.long)
            ins_emb = (
                self.stages["text_embedding"]
                .run({"text_ids": ins_ids})["text_values"]
                .clone()
            )
            header = torch.cat((ins_emb, header), dim=1)
        if header.shape[1] > m["max_prefix_tokens"]:
            raise ValueError(
                f"Prefix length {header.shape[1]} exceeds max_prefix_tokens={m['max_prefix_tokens']}"
            )
        cache = [
            torch.zeros(
                1, m["talker_kv_heads"], 1, m["talker_head_dim"], device=self.device
            )
            for _ in range(2 * m["talker_layers"])
        ]
        hidden, _, cache = self._talker(header, 0, cache)
        positions = torch.arange(
            header.shape[1], device=self.device, dtype=torch.long
        ).reshape(1, -1)
        pref = self.stages["mtp_prefix"].run(
            dict(prefix_hidden=hidden, prefix_positions=positions)
        )
        state = dict(
            talker=[v.clone() for v in cache],
            mtp=[
                pref[f"mtp_present_{i}_{s}"].clone()
                for i in range(m["mtp_layers"])
                for s in ("k", "v")
            ],
            prefix_len=header.shape[1],
        )
        if use_cache:
            if len(self.prefix_cache) >= 32:
                self.prefix_cache.pop(next(iter(self.prefix_cache)))
            self.prefix_cache[key] = state
        return state, False

    @torch.inference_mode()
    def prewarm(
        self,
        speaker: str = "llada_female",
        language: str = "Chinese",
        instruct: str = "",
    ):
        self._prefix(speaker, language, instruct, use_cache=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _fragment_text_values(self, text_units, stats):
        """Tokenize each received fragment; never read ahead into future text.

        Fragment boundaries are tokenizer boundaries. Spaces are preserved,
        but BPE token IDs can differ from tokenizing the complete utterance.
        When carry_space is set, trailing ASCII spaces on a fragment
        are carried to the start of the next fragment (zero-latency) so BPE
        leading-space tokens (e.g. " is") match whole-sentence training.
        Insert one TTS pad after the fourth text token across all fragments.
        Only text EOS after iterator exhaustion terminates the utterance.
        """
        carry_space = self.carry_space
        pending_space = ""
        for unit in text_units:
            if not isinstance(unit, str) or not unit:
                raise ValueError("Text fragments must be non-empty strings")
            stats["input_fragments"] += 1
            unit = unit.replace("#3", "，").replace("#4", "。")
            if carry_space:
                unit = pending_space + unit
                pending_space = ""
                stripped = unit.rstrip(" ")
                if len(stripped) < len(unit):
                    pending_space = unit[len(stripped) :]
                    unit = stripped
                if not unit:
                    continue
            raw = f"<|im_start|>assistant\n{unit}<|im_end|>\n<|im_start|>assistant\n"
            ids = self.tokenizer(raw, return_tensors="pt", padding=False)["input_ids"][
                :, 3:-5
            ]
            ids = _insert_tts_pad(ids, stats["text_tokens"], self.pad_after)
            count = int(ids.shape[1])
            stats["text_tokens"] += count
            if stats["text_tokens"] > self.manifest["max_text_tokens"]:
                raise ValueError(
                    f"Text token count {stats['text_tokens']} exceeds max_text_tokens={self.manifest['max_text_tokens']}"
                )
            if not count:
                continue
            ids = ids.to(device=self.device, dtype=torch.long)
            values = (
                self.stages["text_embedding"]
                .run({"text_ids": ids})["text_values"]
                .clone()
            )
            for index in range(count):
                yield values[:, index : index + 1]


class TorchStage:
    def __init__(self, name, module, freq):
        self.freq = freq
        self.position_key = {
            "talker": "position_ids",
            "mtp_prefix": "prefix_positions",
            "acoustic": "positions",
        }.get(name)
        self.inputs, self.outputs = signature(name)
        self.module = module

    @torch.inference_mode()
    def run(self, values):
        if self.position_key:
            position = values[self.position_key].float()
            if self.position_key == "position_ids":
                angle = position * self.freq
                angle = torch.cat((angle, angle), -1)
            else:
                angle = position[..., None] * self.freq
            values = dict(values, rope_cos=angle.cos(), rope_sin=angle.sin())
        result = self.module(*(values[key] for key in self.inputs))
        if isinstance(result, torch.Tensor):
            result = (result,)
        return dict(zip(self.outputs, result, strict=True))


def resolve_device(device="auto"):
    """Match the Thinker on the first visible GPU, with CPU for standalone TTS."""
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


class TorchRuntime(StreamingRuntime):
    def __init__(self, root, device="auto"):
        raw = root if isinstance(root, Checkpoint) else Checkpoint(root)
        self.root = raw.root
        self.manifest = raw.manifest(format_name="llada_live_tts")

        self.device = resolve_device(device)
        self.stages = {}
        freq = 1.0 / (
            1e6
            ** (torch.arange(0, 128, 2, device=self.device, dtype=torch.float32) / 128)
        )
        shared = {}
        for name in STAGES:
            module = raw.graph(name, shared)
            if name == "text_embedding":
                conditioning, self.segment = raw.conditioning(module)
                self.conditioning = {
                    k: v.to(self.device) for k, v in conditioning.items()
                }
            module.to(self.device)
            if name == "mtp_prefix" and isinstance(root, Checkpoint):
                # Reuse GGUF buffers in the acoustic graph.
                for key in shared:
                    shared[key] = module[key]
            self.stages[name] = TorchStage(name, module, freq)
        self._initialize(raw.tokenizer)
