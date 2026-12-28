"""Streaming 16-codebook MTP speech synthesis from local weights."""

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Iterator, Optional

import numpy as np
import torch

SEG_TEXT_EOS_ID = 151690
CODEC_SEG_EOS_ID = 2158

LANGUAGE_ALIASES = {
    "zh": "chinese",
    "zh-cn": "chinese",
    "zh_cn": "chinese",
    "chinese": "chinese",
    "2055": "chinese",
    2055: "chinese",
    "en": "english",
    "en-us": "english",
    "en_us": "english",
    "english": "english",
    "2050": "english",
    2050: "english",
    "auto": "auto",
}


@dataclass
class LanguageProfile:
    canonical_lang: str
    runtime_lang_arg: str
    codec_language_id: int
    target_chars: int
    max_chars: int
    max_weighted_units: int
    max_frames: int
    chunk_max_frames_min: int
    chunk_max_frames_mult: float


LANG_PROFILES: dict[str, LanguageProfile] = {
    "chinese": LanguageProfile(
        canonical_lang="chinese",
        runtime_lang_arg="Chinese",
        codec_language_id=2055,
        target_chars=100,
        max_chars=292,
        max_weighted_units=140,
        max_frames=18000,
        chunk_max_frames_min=200,
        chunk_max_frames_mult=6.5,
    ),
    "english": LanguageProfile(
        canonical_lang="english",
        runtime_lang_arg="English",
        codec_language_id=2050,
        target_chars=320,
        max_chars=480,
        max_weighted_units=75,
        max_frames=22000,
        chunk_max_frames_min=250,
        chunk_max_frames_mult=14.0,
    ),
}


@dataclass
class ReindexConfig:
    pad_after: int = 4
    carry_trailing_space: bool = True

    temperature: float = 0.70
    top_k: int = 30
    top_p: float = 0.90
    repetition_penalty: float = 1.05
    sliding_seen: int = 128

    do_reindex: bool = True
    reindex_stride: int = (
        48  # Optional intra-segment high-water mark above anchor + recent.
    )
    anchor_frames: int = 64
    keep_recent_frames: int = 256
    mtp_keep_recent_frames: int = 32

    silence_early_stop_frames: int = 38
    silence_rms_threshold: float = 0.003
    advance_on_chunk_limit: bool = True

    enable_tn: bool = True

    target_chars_override: Optional[int] = None
    max_chars_override: Optional[int] = None
    max_frames_override: Optional[int] = None


def normalize_chinese(text):
    from .text_normalization import strip_emoji

    text = strip_emoji(text)
    if not any(c.isdigit() for c in text):
        return text
    return normalizer().normalize(text)


@lru_cache(maxsize=1)
def normalizer():
    import wetext

    return wetext.Normalizer(lang="zh", operator="tn")


def resolve_language(language: str | int | None, text: str = "") -> LanguageProfile:
    if language is not None:
        key = language if isinstance(language, int) else str(language).strip().lower()
        canonical = LANGUAGE_ALIASES.get(key)
        if canonical in LANG_PROFILES:
            return LANG_PROFILES[canonical]
        if canonical != "auto":
            raise ValueError(
                f"Unsupported language/language_id={language!r}; "
                f"expected zh/Chinese/2055, en/English/2050, or auto."
            )
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    en_letters = len(re.findall(r"[A-Za-z]", text))
    return (
        LANG_PROFILES["chinese"]
        if cjk >= max(1, en_letters // 4)
        else LANG_PROFILES["english"]
    )


def estimate_en_weighted_words(s: str) -> int:

    total = 0
    for tok in re.findall(r"[+-]?\d+(?:[.,:/-]\d+)*%?|%|[A-Za-z][A-Za-z0-9'-]*", s):
        if re.search(r"\d", tok) or tok == "%":
            total += max(3, min(6, len(re.findall(r"\d", tok))))
        elif len(tok) >= 2 and tok.isupper():
            total += max(2, min(4, len(tok) // 2 + 1))
        else:
            total += 1
    return max(1, total)


class _ZhTextSegments:
    def __init__(self, units: Iterable[str], target: int = 100, reserve: int = 48):
        if target < 32 or reserve < 0:
            raise ValueError("invalid segment size")
        self.units = iter(units)
        self.target = target
        self.reserve = reserve
        self.pending: deque[str] = deque()
        self.exhausted = False

    def fill(self, chars: int = 1) -> bool:
        while not self.exhausted and sum(map(len, self.pending)) < chars:
            try:
                piece = next(self.units)
            except StopIteration:
                self.exhausted = True
                break
            if not isinstance(piece, str) or not piece:
                raise ValueError("Text fragments must be non-empty strings")
            self.pending.append(piece)
        return bool(self.pending)

    def take(self):
        n = 0
        while self.fill():
            piece = self.pending.popleft()
            end = None
            for i, c in enumerate(piece, 1):
                size = n + i
                if (
                    (size >= self.target and c in "。！？；\n")
                    # Enumerations may have no sentence punctuation for hundreds of tokens.
                    or (not self.reserve and size >= self.target and c == "、")
                    or (size >= self.target + 96 and c in "，,、：: ")
                    or size >= self.target + 192
                ):
                    end = i
                    break
            if end is None:
                n += len(piece)
                yield piece
                continue
            if end < len(piece):
                self.pending.appendleft(piece[end:])
            if not self.reserve:
                # A live producer may block. Emit the boundary before checking
                # whether the next fragment starts another speech segment.
                yield piece[:end]
                while self.fill() and not self.pending[0].strip():
                    self.pending.popleft()
                return
            self.fill(self.reserve + 1)
            tail = "".join(self.pending)
            k = len(tail) - len(tail.lstrip("”’」』）》】。！？… \n\t\r"))
            if k:
                rem = k
                while rem:
                    item = self.pending.popleft()
                    take_n = min(rem, len(item))
                    if take_n < len(item):
                        self.pending.appendleft(item[take_n:])
                    rem -= take_n
                self.fill(self.reserve)
            closing = tail[:k]
            yield piece[:end] + closing
            if self.exhausted and sum(map(len, self.pending)) < self.reserve:
                while self.pending:
                    yield self.pending.popleft()
            return

    def segments(self):
        """Consume each lazy segment fully before requesting the next one."""
        if not self.fill():
            raise ValueError("No text tokens to synthesize")
        while self.fill():
            yield self.take()


def split_zh_chunks(text: str, target_chars: int = 100) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    if len(text) <= target_chars + 48:
        return [text]
    src = _ZhTextSegments(
        (text[i : i + 32] for i in range(0, len(text), 32)), target=target_chars
    )
    src.fill()
    chunks = []
    while True:
        s = "".join(src.take()).strip()
        if s:
            chunks.append(s)
        if not src.fill():
            break
    return chunks


def split_en_chunks(
    text: str,
    target_chars: int = 320,
    max_chars: int = 480,
    max_weighted_words: int = 75,
) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    if (
        len(text) <= max_chars
        and estimate_en_weighted_words(text) <= max_weighted_words
    ):
        return [text]

    def _split_long_piece(s: str) -> list[str]:
        if len(s) <= max_chars and estimate_en_weighted_words(s) <= max_weighted_words:
            return [s]
        out: list[str] = []
        clauses = re.split(r"(?<=[,:;—–])\s+", s)
        cur = ""
        for cl in clauses:
            cand = cl if not cur else (cur + " " + cl)
            if not cur or (
                len(cand) <= target_chars
                and estimate_en_weighted_words(cand) <= max_weighted_words
            ):
                cur = cand
            else:
                out.append(cur)
                cur = cl
        if cur:
            out.append(cur)

        final: list[str] = []
        for piece in out:
            if (
                len(piece) <= max_chars
                and estimate_en_weighted_words(piece) <= max_weighted_words
            ):
                final.append(piece)
            else:
                buf = ""
                for w in piece.split():
                    cand = w if not buf else (buf + " " + w)
                    if not buf or (
                        len(cand) <= target_chars
                        and estimate_en_weighted_words(cand) <= max_weighted_words
                    ):
                        buf = cand
                    else:
                        final.append(buf)
                        buf = w
                if buf:
                    final.append(buf)
        return final

    atoms: list[str] = []
    for para in re.split(r"\n+", text):
        para = para.strip()
        if not para:
            continue
        for sent in re.split(r"(?<=[.!?;])\s+", para):
            sent = sent.strip()
            if sent:
                atoms.extend(_split_long_piece(sent))

    chunks: list[str] = []
    buf = ""
    for a in atoms:
        cand = a if not buf else (buf + " " + a)
        if not buf or (
            len(cand) <= target_chars
            and estimate_en_weighted_words(cand) <= max_weighted_words
        ):
            buf = cand
        else:
            chunks.append(buf)
            buf = a
    if buf:
        chunks.append(buf)
    if (
        len(chunks) >= 2
        and len(chunks[-1]) < 60
        and len(chunks[-2]) + 1 + len(chunks[-1]) <= max_chars + 80
        and estimate_en_weighted_words(chunks[-2] + " " + chunks[-1])
        <= max_weighted_words + 15
    ):
        chunks[-2] = chunks[-2] + " " + chunks[-1]
        chunks.pop()
    return chunks


def count_spoken_units(text: str, canonical_lang: str) -> int:
    if canonical_lang == "english":
        return estimate_en_weighted_words(text)
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    en = len(re.findall(r"[A-Za-z0-9]+", text))
    return max(1, cjk + en * 2)


def rotate_delta(key: torch.Tensor, delta: torch.Tensor, layout: str) -> torch.Tensor:
    dim = key.shape[-1]
    freq = 1.0 / (
        1000000.0
        ** (torch.arange(0, dim, 2, device=key.device, dtype=torch.float32) / dim)
    )
    angles = delta.to(torch.float32).reshape(1, 1, -1, 1) * freq.reshape(1, 1, 1, -1)
    c, s = angles.cos(), angles.sin()
    x = key.float()
    if layout == "half":
        a, b = x.chunk(2, dim=-1)
        out = torch.cat((a * c - b * s, b * c + a * s), dim=-1)
    elif layout == "interleaved":
        a, b = x[..., 0::2], x[..., 1::2]
        out = torch.stack((a * c - b * s, b * c + a * s), dim=-1).flatten(-2)
    else:
        raise ValueError(f"Unknown RoPE layout: {layout}")
    return out.to(key.dtype)


def _compact_kv(cache, indices, prefix_len, layout):
    """Keep the fixed prefix and recent KV pairs, rotating only shifted keys."""
    # The prefix includes the leading Talker sentinel, if present. It never
    # changes position. The retained suffix has one constant displacement.
    delta = (
        torch.arange(prefix_len, indices.numel(), device=indices.device)
        - indices[prefix_len:]
    )
    if cache[0].is_cuda:
        # Gather across layers in one launch. Do not hold the temporary stack
        # while rotating keys, or mutate the cached speaker prefix.
        slab = torch.stack(cache).index_select(3, indices)
        keys = slab[::2, :, :, prefix_len:, :]
        keys.copy_(rotate_delta(keys, delta, layout))
        return list(slab.unbind())

    # Separate layer buffers avoid an extra full-history copy on CPU.
    values = [x.index_select(2, indices) for x in cache]
    for key in values[::2]:
        view = key[:, :, prefix_len:]
        view.copy_(rotate_delta(view, delta, layout))
    return values


def sample_codec0_with_seg(
    logits: torch.Tensor,
    seen_mask: Optional[torch.Tensor],
    *,
    allow_eos: bool,
    allow_seg_eos: bool,
    vocab_size: int,
    eos_id: int,
    seg_eos_id: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    generator: torch.Generator,
) -> torch.Tensor:
    x = logits[0, 0].float()
    if repetition_penalty != 1.0 and seen_mask is not None:
        penalized = torch.where(x < 0, x * repetition_penalty, x / repetition_penalty)
        x = torch.where(seen_mask, penalized, x)

    cols = torch.arange(x.shape[-1], device=x.device)
    allowed = cols < vocab_size
    if allow_eos:
        allowed = allowed | (cols == eos_id)
    if allow_seg_eos:
        allowed = allowed | (cols == seg_eos_id)
    x = x.masked_fill(~allowed, -torch.inf)
    x = x / max(temperature, 1e-5)

    if top_k > 0 and top_k < x.shape[-1]:
        vals, idx = torch.topk(x, top_k)
    else:
        vals, idx = torch.sort(x, descending=True)

    probs = torch.softmax(vals, dim=-1)
    if 0.0 < top_p < 1.0:
        cum = torch.cumsum(probs, dim=-1)
        keep = (cum - probs) <= top_p
        keep[0] = True
        probs = torch.where(keep, probs, torch.zeros_like(probs))
        probs = probs / probs.sum()

    pick = torch.multinomial(probs, 1, generator=generator)
    return idx.gather(-1, pick).reshape(1, 1)


class LLaDA3LiveTalker:
    """Single-worker streaming speech synthesis from a local HF checkpoint."""

    @classmethod
    def from_pretrained(cls, model_dir, *, device="auto", config=None):

        from .runtime import TorchRuntime

        runtime = TorchRuntime(model_dir, device)

        return cls(runtime, config or ReindexConfig())

    def __init__(self, runtime, config):
        self.rt = runtime
        self.config = config
        if not (
            0 < config.temperature <= 2
            and 1 <= config.top_k <= 2048
            and 0 < config.top_p <= 1
        ):
            raise ValueError("Invalid temperature, top_k or top_p")
        if config.reindex_stride < 0 or config.repetition_penalty <= 0:
            raise ValueError("Invalid reindex stride or repetition penalty")
        self.rt.pad_after = config.pad_after
        self.rt.carry_space = config.carry_trailing_space
        segment = runtime.segment
        self.codec_seg_eos_emb = segment.to(self.rt.device, torch.float32).reshape(
            1, 1, -1
        )
        self.seg_text_eos_emb = (
            self.rt.stages["text_embedding"]
            .run(
                {
                    "text_ids": torch.tensor(
                        [[SEG_TEXT_EOS_ID]], device=self.rt.device, dtype=torch.long
                    )
                }
            )["text_values"]
            .clone()
        )

    def _apply_reindex(
        self,
        tcache,
        mcache,
        plen,
        anchor_end,
        chunk_start_kv,
        kv_len,
        cfg: ReindexConfig,
    ):
        rt = self.rt
        recent_start = max(
            anchor_end, max(chunk_start_kv, kv_len - cfg.keep_recent_frames)
        )
        if recent_start <= anchor_end:
            return tcache, mcache, kv_len, False
        sel = torch.cat(
            (
                torch.arange(anchor_end, device=rt.device),
                torch.arange(recent_start, kv_len, device=rt.device),
            )
        )
        t_sel = torch.cat((torch.zeros(1, device=rt.device, dtype=torch.long), sel + 1))
        tcache = _compact_kv(tcache, t_sel, anchor_end + 1, "half")
        kv_len = int(sel.shape[0])

        mn = mcache[0].shape[2]
        if mn > plen + cfg.mtp_keep_recent_frames:
            msel = torch.cat(
                (
                    torch.arange(plen, device=rt.device),
                    torch.arange(mn - cfg.mtp_keep_recent_frames, mn, device=rt.device),
                )
            )
            mcache = _compact_kv(mcache, msel, plen, "interleaved")
        return tcache, mcache, kv_len, True

    def prewarm(self, *, speaker="llada_female", language="chinese", instruct=""):
        self.rt.prewarm(speaker, language, instruct)

    @torch.inference_mode()
    def synthesize_stream(
        self,
        text: str | Iterable[str],
        *,
        language: str | int | None = "auto",
        speaker: str = "llada_female",
        instruct: str = "",
        seed: int = 43,
        stats_out: Optional[dict] = None,
    ) -> Iterator[np.ndarray]:
        """Yield 1920-sample float32 PCM frames at 24 kHz."""
        cfg = self.config
        streaming = not isinstance(text, str)
        if streaming and (language is None or str(language).strip().lower() == "auto"):
            raise ValueError("Specify a language for streaming text")
        lang = resolve_language(language, "" if streaming else text)
        t0 = time.perf_counter()

        raw_input_text = text
        tn_applied = False
        if not streaming and cfg.enable_tn and lang.canonical_lang == "chinese":
            text = normalize_chinese(text)
            tn_applied = text != raw_input_text

        target_chars = cfg.target_chars_override or lang.target_chars
        max_chars = cfg.max_chars_override or lang.max_chars
        max_frames = cfg.max_frames_override or lang.max_frames
        live_zh = None
        if streaming and lang.canonical_lang == "chinese":
            live_zh = _ZhTextSegments(text, target=target_chars, reserve=0)
            seg_texts = live_zh.segments()
        elif streaming:
            seg_texts = [text]
        elif lang.canonical_lang == "english":
            seg_texts = split_en_chunks(
                text,
                target_chars=target_chars,
                max_chars=max_chars,
                max_weighted_words=lang.max_weighted_units,
            )
        else:
            seg_texts = split_zh_chunks(text, target_chars=target_chars)

        if not seg_texts:
            if stats_out is not None:
                stats_out.update(
                    language=lang.canonical_lang,
                    codec_language_id=lang.codec_language_id,
                    status="empty",
                    eos=False,
                    frames=0,
                )
            return

        rt = self.rt
        m = rt.manifest

        prefix, prefix_hit = rt._prefix(speaker, lang.runtime_lang_arg, instruct, True)
        plen = prefix["prefix_len"]
        tcache = prefix["talker"]
        mcache = prefix["mtp"]
        cstate = {
            n: torch.zeros(shape, device=rt.device)
            for n, shape in m["c2w_state_shapes"]
        }
        detail = torch.zeros(1, 1, m["mtp_config"]["backbone_dim"], device=rt.device)
        feedback = rt.conditioning["codec_bos"]
        pad = rt.conditioning["pad"]
        eos = rt.conditioning["eos"]

        gen = torch.Generator(device=rt.device)
        gen.manual_seed(int(seed))
        inv_temp = torch.full(
            (1, 1), 1.0 / cfg.temperature, device=rt.device, dtype=torch.float32
        )

        kv_len = plen
        anchor_end = plen
        global_frame = 0
        max_pos = plen
        evictions = 0
        seg_eos_hits = 0
        silence_early_stops = 0
        forced_chunk_advances = 0
        ttfa_ms = None
        status = "frame_limit"

        total_chunks = 0 if live_zh else len(seg_texts)
        for k, stext in enumerate(seg_texts):
            # A live segment is provisionally final until its producer yields
            # the first fragment of the next sentence.
            if live_zh:
                total_chunks += 1
            is_last = k == total_chunks - 1
            input_stats = dict(text_tokens=0, input_fragments=0)
            if streaming:
                units = stext
                budget = max_frames
            else:
                units = [stext]
                count = (
                    count_spoken_units(stext, lang.canonical_lang)
                    if lang.canonical_lang == "english"
                    else len(stext)
                )
                budget = max(
                    lang.chunk_max_frames_min, int(count * lang.chunk_max_frames_mult)
                )
            toks = iter(rt._fragment_text_values(units, input_stats))
            text_done = False
            seen_mask = torch.zeros(3072, device=rt.device, dtype=torch.bool)
            seen_win = deque(maxlen=cfg.sliding_seen) if cfg.sliding_seen > 0 else None
            chunk_start_kv = kv_len
            chunk_max_frames = min(max_frames - global_frame, budget)
            consec_silence = 0
            chunk_done = False

            for cf in range(chunk_max_frames):
                if kv_len >= m["max_past"] - 2:
                    status = "kv_limit"
                    break

                text_add = pad
                if not text_done:
                    text_add = next(toks, None)
                    if text_add is None:
                        if cf == 0:
                            raise ValueError("No text tokens to synthesize")
                        if live_zh:
                            is_last = not live_zh.pending
                        text_add = eos if is_last else self.seg_text_eos_emb
                        text_done = True

                max_pos = max(max_pos, kv_len)
                hidden, logits, tnew = rt._talker(feedback + text_add, kv_len, tcache)
                allow_e = (cf >= 2) and text_done and is_last
                allow_se = (cf >= 2) and text_done and (not is_last)

                if cfg.sliding_seen > 0:
                    seen_mask.zero_()
                    if seen_win:
                        seen_mask[list(seen_win)] = True

                codec0 = sample_codec0_with_seg(
                    logits,
                    seen_mask if cf > 0 else None,
                    allow_eos=allow_e,
                    allow_seg_eos=allow_se,
                    vocab_size=rt.vocab_size,
                    eos_id=rt.eos_id,
                    seg_eos_id=CODEC_SEG_EOS_ID,
                    temperature=cfg.temperature,
                    top_k=cfg.top_k,
                    top_p=cfg.top_p,
                    repetition_penalty=cfg.repetition_penalty,
                    generator=gen,
                )
                selected = int(codec0.item())

                if selected == rt.eos_id:
                    status = "eos"
                    chunk_done = True
                    break

                if selected == CODEC_SEG_EOS_ID:
                    seg_eos_hits += 1
                    chunk_done = True
                    tcache = tnew
                    kv_len += 1
                    if k == 0:
                        anchor_end = min(kv_len, plen + cfg.anchor_frames)
                    if cfg.do_reindex and k >= 1:
                        tcache, mcache, kv_len, evicted = self._apply_reindex(
                            tcache,
                            mcache,
                            plen,
                            anchor_end,
                            chunk_start_kv,
                            kv_len,
                            cfg,
                        )
                        if evicted:
                            evictions += 1
                    feedback = self.codec_seg_eos_emb
                    break

                if cfg.sliding_seen > 0:
                    seen_win.append(selected)
                else:
                    seen_mask[selected] = True

                u = torch.empty(
                    (1, 15, rt.logits_topk), device=rt.device, dtype=torch.float32
                ).uniform_(1e-6, 1.0 - 1e-6, generator=gen)
                sub_gumbel = -torch.log(-torch.log(u))
                m_len = mcache[0].shape[2]
                positions = torch.arange(
                    m_len, device=rt.device, dtype=torch.long
                ).reshape(1, -1)
                bias = torch.zeros(1, 1, 1, 72, device=rt.device)
                invalid = max(0, 71 - global_frame)
                if invalid:
                    bias[:, :, :, :invalid] = -1e4

                values = dict(
                    hidden=hidden,
                    codec0=codec0,
                    detail=detail,
                    inv_temp=inv_temp,
                    sub_gumbel=sub_gumbel,
                    positions=torch.tensor(
                        [[m_len]], device=rt.device, dtype=torch.long
                    ),
                    past_positions=positions,
                    past_valid=torch.ones_like(positions, dtype=torch.bool),
                    cache_position=torch.tensor(
                        [[float(global_frame)]], device=rt.device
                    ),
                    c2w_attention_bias=bias,
                )
                for i, (mk, mv) in enumerate(zip(mcache[::2], mcache[1::2])):
                    values[f"mtp_past_{i}_k"] = mk
                    values[f"mtp_past_{i}_v"] = mv
                for n, v in cstate.items():
                    values["c2w_" + n] = v

                out = rt.stages["acoustic"].run(values)
                frame_pcm = out["wav"][0].float().cpu().numpy().copy()
                if ttfa_ms is None:
                    ttfa_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                yield frame_pcm

                tcache = tnew
                mcache = [
                    out[f"mtp_present_{i}_{s}"]
                    for i in range(m["mtp_layers"])
                    for s in ("k", "v")
                ]
                cstate = {n: out["c2w_new_" + n] for n in cstate}
                feedback = out["feedback"]
                detail = out["next_detail"]
                kv_len += 1
                global_frame += 1

                if cfg.do_reindex and cfg.reindex_stride > 0:
                    anchor = plen + cfg.anchor_frames if k == 0 else anchor_end
                    if kv_len >= anchor + cfg.keep_recent_frames + cfg.reindex_stride:
                        before = kv_len
                        tcache, mcache, kv_len, evicted = self._apply_reindex(
                            tcache, mcache, plen, anchor, anchor, kv_len, cfg
                        )
                        if evicted:
                            chunk_start_kv = max(
                                anchor, chunk_start_kv - (before - kv_len)
                            )
                            evictions += 1

                if cfg.silence_early_stop_frames > 0 and text_done:
                    rms = float(np.sqrt(np.mean(frame_pcm * frame_pcm)))
                    if rms < cfg.silence_rms_threshold:
                        consec_silence += 1
                        if consec_silence >= cfg.silence_early_stop_frames:
                            silence_early_stops += 1
                            chunk_done = True
                            if is_last:
                                status = "eos"
                            else:
                                seg_eos_hits += 1
                                if k == 0:
                                    anchor_end = min(kv_len, plen + cfg.anchor_frames)
                                if cfg.do_reindex and k >= 1:
                                    tcache, mcache, kv_len, evicted = (
                                        self._apply_reindex(
                                            tcache,
                                            mcache,
                                            plen,
                                            anchor_end,
                                            chunk_start_kv,
                                            kv_len,
                                            cfg,
                                        )
                                    )
                                    if evicted:
                                        evictions += 1
                                feedback = self.codec_seg_eos_emb
                            break
                    else:
                        consec_silence = 0

            if (not chunk_done) and status not in ("eos", "kv_limit"):
                if (
                    (not is_last)
                    and cfg.advance_on_chunk_limit
                    and global_frame < max_frames
                ):
                    forced_chunk_advances += 1
                    if k == 0:
                        anchor_end = min(kv_len, plen + cfg.anchor_frames)
                    if cfg.do_reindex and k >= 1:
                        tcache, mcache, kv_len, evicted = self._apply_reindex(
                            tcache,
                            mcache,
                            plen,
                            anchor_end,
                            chunk_start_kv,
                            kv_len,
                            cfg,
                        )
                        if evicted:
                            evictions += 1
                    feedback = self.codec_seg_eos_emb
                else:
                    status = "chunk_frame_limit"
                    break

            if status in ("eos", "kv_limit") or global_frame >= max_frames:
                break

        if stats_out is not None:
            stats_out.update(
                language=lang.canonical_lang,
                codec_language_id=lang.codec_language_id,
                speaker=speaker,
                prefix_cache_hit=prefix_hit,
                status=status,
                eos=(status == "eos"),
                frames=global_frame,
                duration_seconds=round(global_frame * 0.08, 2),
                ttfa_ms=ttfa_ms,
                max_pos=max_pos,
                evictions=evictions,
                seg_eos_hits=seg_eos_hits,
                total_chunks=total_chunks,
                silence_early_stops=silence_early_stops,
                forced_chunk_advances=forced_chunk_advances,
                tn_enabled=cfg.enable_tn and not streaming,
                tn_applied=tn_applied,
                retries=0,
                wall_s=round(time.perf_counter() - t0, 2),
            )
