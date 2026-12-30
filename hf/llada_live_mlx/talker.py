"""Streaming Talker in MLX: backbone, temporal MTP and one-frame waveform decoder.

Mirrors llada_live_tts/graphs.py and the decode loop in modeling_talker.py. The
language layers run in the checkpoint's BF16, the waveform decoder in FP32.
Attention sees filled cache rows only, so single-frame steps need no masks.
"""

import time
from collections import deque

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from llada_live_tts.checkpoint import Checkpoint
from llada_live_tts.modeling_talker import (
    CODEC_SEG_EOS_ID,
    SEG_TEXT_EOS_ID,
    ReindexConfig,
    _ZhTextSegments,
    count_spoken_units,
    normalize_chinese,
    resolve_language,
    split_en_chunks,
    split_zh_chunks,
)
from llada_live_tts.runtime import TTS_PAD_TOKEN_ID

from .model import append_rows, limit_buffer_cache


def turn(x, delta, interleaved):
    """Rotate cached keys by a constant position change."""
    dim = x.shape[-1]
    angle = delta / (1e6 ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim))
    c, s, y = mx.cos(angle), mx.sin(angle), x.astype(mx.float32)
    if interleaved:
        a, b = y[..., 0::2], y[..., 1::2]
        y = mx.stack([a * c - b * s, b * c + a * s], -1).reshape(x.shape)
    else:
        a, b = y[..., : dim // 2], y[..., dim // 2 :]
        y = mx.concatenate([a * c - b * s, b * c + a * s], -1)
    return y.astype(x.dtype)


def compact(cache, keep, start, end, interleaved):
    """Keep a fixed prefix and the rows from start to end, shifting the latter down."""
    out = []
    for k, v in cache:
        moved = turn(k[:, :, start:end], keep - start, interleaved)
        out.append(
            (
                mx.concatenate([k[:, :, :keep], moved], 2),
                mx.concatenate([v[:, :, :keep], v[:, :, start:end]], 2),
            )
        )
    return out


class Weights:
    def __init__(self, tensors):
        self.w = tensors

    def linear(self, x, name, bias=False):
        y = x @ self.w[name + ".weight"].T
        return y + self.w[name + ".bias"] if bias else y

    def norm(self, x, name, eps=1e-6):
        return mx.fast.rms_norm(x, self.w[name + ".weight"], eps)

    def attend(self, q, k, v, past, offset, *, base, interleaved=False, window=None):
        """Rotate, append to the cache and attend. Inputs are [1, tokens, heads, dim]."""
        q, k, v = (a.transpose(0, 2, 1, 3) for a in (q, k, v))
        dim = q.shape[-1]
        rope = dict(traditional=interleaved, base=base, scale=1.0, offset=offset)
        q, k = mx.fast.rope(q, dim, **rope), mx.fast.rope(k, dim, **rope)
        if window:
            if past is not None:
                k = mx.concatenate([past[0], k], 2)[:, :, -window:]
                v = mx.concatenate([past[1], v], 2)[:, :, -window:]
            past = k, v
        elif past is None:
            past = k, v
        else:
            end = offset + k.shape[2]
            past = append_rows(past, k, v, offset, 256)
            k, v = past[0][:, :, :end], past[1][:, :, :end]
        mask = "causal" if q.shape[2] > 1 else None
        z = mx.fast.scaled_dot_product_attention(q, k, v, scale=dim**-0.5, mask=mask)
        return z.transpose(0, 2, 1, 3).reshape(1, q.shape[2], -1), past

    def block(self, x, p, past, offset, decoder=False):
        """Pre-norm transformer shared by the Talker and waveform decoder."""
        n = x.shape[1]
        dim, heads, eps = (64, 16, 1e-5) if decoder else (128, 8, 1e-6)
        a, m = p + ".self_attn.", p + ".mlp."
        z = self.norm(x, p + ".input_layernorm", eps)
        q = self.linear(z, a + "q_proj").reshape(1, n, 16, dim)
        k = self.linear(z, a + "k_proj").reshape(1, n, heads, dim)
        v = self.linear(z, a + "v_proj").reshape(1, n, heads, dim)
        if not decoder:
            q, k = self.norm(q, a + "q_norm"), self.norm(k, a + "k_norm")
        z, past = self.attend(
            q, k, v, past, offset, base=1e4 if decoder else 1e6, window=72 if decoder else None
        )
        z = self.linear(z, a + "o_proj")
        x = x + (z * self.w[p + ".self_attn_layer_scale.scale"] if decoder else z)
        z = self.norm(x, p + ".post_attention_layernorm", eps)
        z = nn.silu(self.linear(z, m + "gate_proj")) * self.linear(z, m + "up_proj")
        z = self.linear(z, m + "down_proj")
        return x + (z * self.w[p + ".mlp_layer_scale.scale"] if decoder else z), past


class Backbone(Weights):
    def __call__(self, x, offset, cache):
        out = []
        for i in range(28):
            x, past = self.block(x, f"model.layers.{i}", cache[i] if cache else None, offset)
            out.append(past)
        x = self.norm(x, "model.norm")
        return x, self.linear(x, "codec_head"), out

    def text(self, ids):
        x = self.w["model.text_embedding.weight"][ids]
        x = nn.silu(self.linear(x, "text_projection.linear_fc1", True))
        return self.linear(x, "text_projection.linear_fc2", True)


class Acoustic(Weights):
    """Temporal MTP: codebooks 1-15 of one frame, then the feedback embedding."""

    def layer(self, h, i, code, extra, past, offset):
        p = f"mtp.shared.{i}." if i < 4 else f"mtp.residual.{i - 4}."
        e = mx.zeros_like(h) if code is None else self.w[p + "embedding.weight"][code]
        if extra is not None:
            e = e + extra
        h = h + self.linear(
            mx.concatenate([self.norm(e, p + "e_norm"), self.norm(h, p + "h_norm")], -1), p + "merge"
        )
        n, a = h.shape[1], p + "attn."
        q, k, v, g = mx.split(self.linear(self.norm(h, p + "attn_norm"), a + "qkvg"), [2048, 3072, 4096], -1)
        q = self.norm(q.reshape(1, n, 16, 128), a + "q_norm")
        k = self.norm(k.reshape(1, n, 8, 128), a + "k_norm")
        z, past = self.attend(q, k, v.reshape(1, n, 8, 128), past, offset, base=1e6, interleaved=True)
        h = h + self.linear(z * mx.sigmoid(g), a + "out")
        z = self.norm(h, p + "ffn_norm")
        z = nn.silu(self.linear(z, p + "gate")) * self.linear(z, p + "up")
        return h + self.linear(z, p + "down"), past

    def prefix(self, hidden):
        h, cache = self.linear(hidden, "mtp.hidden_projection"), []
        for i in range(19):
            h, past = self.layer(h, i, None, None, None, 0)
            cache.append(past)
        return cache

    def __call__(self, hidden, codec0, detail, scale, noise, offset, cache, feedback_codebooks):
        """noise is [15, k] Gumbel noise over the top k candidates of each codebook."""
        h = self.linear(hidden, "mtp.hidden_projection")
        extra = self.linear(detail, "mtp.detail_projection")
        codes, out = [codec0], []
        main, side = mx.zeros_like(detail), mx.zeros_like(detail)
        for i in range(19):
            h, past = self.layer(h, i, codes[-1], extra if i == 0 else None, cache[i], offset)
            out.append(past)
            if i < 4:
                continue
            j = i - 4
            scores = self.linear(self.norm(h, f"mtp.residual.{j}.final_norm"), f"mtp.heads.{j}")
            scores = scores.reshape(-1).astype(mx.float32)
            ids = mx.argsort(-scores)[: noise.shape[1]]
            code = ids[mx.argmax(scores[ids] * scale + noise[j])].reshape(1, 1)
            codes.append(code)
            emb = self.w[f"feedback.embeddings.{j}.weight"][code]
            if j + 1 < feedback_codebooks:
                main = main + emb
            else:
                side = side + emb
        feedback = self.w["model.codec_embedding.weight"][codec0] + main
        return mx.concatenate(codes, -1), feedback, side, out


class WaveDecoder(Weights):
    """One causal 12.5 Hz frame to 1920 samples, channels last."""

    def __init__(self, tensors):
        w = {}
        for part, n in (("rvq_first", 1), ("rvq_rest", 15)):
            tables = []
            for i in range(n):
                key = f"quantizer.{part}.vq.layers.{i}._codebook."
                count = mx.maximum(tensors.pop(key + "cluster_usage"), 1e-5)
                tables.append(tensors.pop(key + "embedding_sum") / count[:, None])
            w[part] = mx.stack(tables)
        flipped = [f"upsample.{i}.0.conv.weight" for i in range(2)]
        flipped += [f"decoder.{i}.block.1.conv.weight" for i in range(1, 5)]
        for key, value in tensors.items():
            if key in flipped:
                value = value.transpose(1, 0, 2)[..., ::-1]
            # PyTorch [out, in, width] to MLX [out, width, in].
            w[key] = value.transpose(0, 2, 1) if value.ndim == 3 else value
        super().__init__({k: mx.contiguous(v) for k, v in w.items()})

    def conv(self, x, p, dilation=1, groups=1):
        y = mx.conv1d(x, self.w[p + ".weight"], dilation=dilation, groups=groups)
        return y + self.w[p + ".bias"]

    def upsample(self, x, p, rate):
        weight = self.w[p + ".weight"]
        y = mx.conv_general(x, weight, padding=weight.shape[1] - 1, input_dilation=rate)
        return y + self.w[p + ".bias"]

    def snake(self, x, p):
        a, b = mx.exp(self.w[p + ".alpha"]), mx.exp(-self.w[p + ".beta"])
        return x + mx.square(mx.sin(x * a)) * b

    def initial(self):
        conv = [(512, 2)] + [(1024, 6)] * 3
        overlap = []
        for i, stride in enumerate((8, 5, 4, 3)):
            channels = 768 >> i
            conv += [(channels, n) for n in (6, 18, 54)]
            overlap.append(mx.zeros((1, stride, channels)))
        conv.append((96, 6))
        return [None] * 8, [mx.zeros((1, n, c)) for c, n in conv], overlap

    def __call__(self, codes, frame, state):
        kv, convs, overlaps = state
        new_kv, new_convs, new_overlaps = [], [], []
        first = self.w["rvq_first"][0][codes[:, :1]]
        rest = self.w["rvq_rest"][mx.arange(15), codes[0, 1:]].sum(0)[None, None]
        x = mx.conv1d(first, self.w["quantizer.rvq_first.output_proj.weight"])
        x = x + mx.conv1d(rest, self.w["quantizer.rvq_rest.output_proj.weight"])

        def causal(value, p, dilation=1, groups=1):
            old = convs[len(new_convs)]
            joined = mx.concatenate([old, value], 1)
            new_convs.append(joined[:, -old.shape[1] :])
            return self.conv(joined, p, dilation, groups)

        x = self.linear(causal(x, "pre_conv.conv"), "pre_transformer.input_proj", True)
        for i in range(8):
            x, past = self.block(x, f"pre_transformer.layers.{i}", kv[i], frame, decoder=True)
            new_kv.append(past)
        x = self.norm(x, "pre_transformer.norm", 1e-5)
        x = self.linear(x, "pre_transformer.output_proj", True)
        for i in range(2):
            x = self.upsample(x, f"upsample.{i}.0.conv", 2)
            p = f"upsample.{i}.1."
            z = causal(x, p + "dwconv.conv", groups=1024)
            z = mx.fast.layer_norm(z, self.w[p + "norm.weight"], self.w[p + "norm.bias"], 1e-6)
            z = self.linear(nn.gelu(self.linear(z, p + "pwconv1", True)), p + "pwconv2", True)
            x = x + z * self.w[p + "gamma"]
        x = causal(x, "decoder.0.conv")
        for i, rate in enumerate((8, 5, 4, 3)):
            p = f"decoder.{i + 1}.block."
            x = self.upsample(self.snake(x, p + "0"), p + "1.conv", rate)
            # Overlap carries samples from the preceding frame without a second bias.
            new_overlaps.append(x[:, -rate:] - self.w[p + "1.conv.bias"])
            x = mx.concatenate([x[:, :rate] + overlaps[i], x[:, rate:-rate]], 1)
            for j, dilation in enumerate((1, 3, 9)):
                r = f"{p}{j + 2}."
                z = causal(self.snake(x, r + "act1"), r + "conv1.conv", dilation)
                x = x + self.conv(self.snake(z, r + "act2"), r + "conv2.conv")
        wave = causal(self.snake(x, "decoder.5"), "decoder.6.conv")
        return mx.clip(wave.reshape(-1), -1, 1), (new_kv, new_convs, new_overlaps)


class MLXTalker:
    """Single-stream speech synthesis with the interface of LLaDA3LiveTalker."""

    def __init__(self, root, config=None, dtype=mx.bfloat16):
        import torch
        from transformers import PreTrainedTokenizerFast

        self.config = config or ReindexConfig()
        raw = Checkpoint(root)
        self.manifest = raw.manifest()
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(raw.tokenizer / "tokenizer.json"))
        tensors = mx.load(str(raw.weights))
        lm, wave = {}, {}
        for key, value in tensors.items():
            if key.startswith("speech_decoder."):
                # Match the BF16 load and FP32 export of the reference runtime.
                wave[key.removeprefix("speech_decoder.")] = value.astype(mx.bfloat16).astype(mx.float32)
            else:
                lm[key.removeprefix("talker.")] = value.astype(dtype)
        self.backbone, self.acoustic, self.decoder = Backbone(lm), Acoustic(lm), WaveDecoder(wave)
        mx.eval(lm, self.decoder.w)

        def embedding(ids):
            return torch.from_numpy(np.array(self.backbone.text(mx.array(ids.numpy())).astype(mx.float32)))

        conditioning, segment = raw.conditioning(embedding)
        self.conditioning = {k: mx.array(v.numpy()).astype(dtype) for k, v in conditioning.items()}
        self.segment = mx.array(segment.numpy()).astype(dtype).reshape(1, 1, -1)
        self.segment_text = self.backbone.text(mx.array([[SEG_TEXT_EOS_ID]]))
        mx.eval(self.conditioning, self.segment, self.segment_text)
        self.prefixes = {}

    def _prefix(self, speaker, language, instruct):
        language = {"zh": "chinese", "en": "english"}.get(language.lower(), language.lower())
        if language not in ("chinese", "english"):
            language = "auto"
        key = speaker.strip().lower(), language, (instruct or "").strip()
        if key not in self.prefixes:
            name = f"header_{key[0]}_{language}"
            if name not in self.conditioning:
                raise ValueError(f"Missing conditioning header: {name}")
            header = self.conditioning[name]
            if key[2]:
                ids = self.tokenizer(f"<|im_start|>user\n{key[2]}<|im_end|>\n")["input_ids"]
                header = mx.concatenate([self.backbone.text(mx.array([ids])), header], 1)
            if header.shape[1] > self.manifest["max_prefix_tokens"]:
                raise ValueError("Style prefix is too long")
            # These arrays hold exactly the prefix rows, so the first append of every
            # utterance allocates new buffers and leaves the shared prefix untouched.
            hidden, _, cache = self.backbone(header, 0, None)
            state = cache, self.acoustic.prefix(hidden), header.shape[1]
            mx.eval(state[:2])
            if len(self.prefixes) >= 32:
                self.prefixes.pop(next(iter(self.prefixes)))
            self.prefixes[key] = state
        return self.prefixes[key]

    def prewarm(self, *, speaker="llada_female", language="chinese", instruct=""):
        self._prefix(speaker, language, instruct)

    def _text_values(self, units, stats):
        """Embed each fragment as it arrives. See StreamingRuntime._fragment_text_values."""
        pad_after, space = self.config.pad_after, ""
        for unit in units:
            if not isinstance(unit, str) or not unit:
                raise ValueError("Text fragments must be non-empty strings")
            unit = unit.replace("#3", "，").replace("#4", "。")
            if self.config.carry_trailing_space:
                unit = space + unit
                stripped = unit.rstrip(" ")
                unit, space = stripped, unit[len(stripped) :]
                if not unit:
                    continue
            ids = self.tokenizer(f"<|im_start|>assistant\n{unit}<|im_end|>\n<|im_start|>assistant\n")
            ids = ids["input_ids"][3:-5]
            at = pad_after - stats["text_tokens"]
            if pad_after > 0 and 0 < at <= len(ids):
                ids = ids[:at] + [TTS_PAD_TOKEN_ID] + ids[at:]
            stats["text_tokens"] += len(ids)
            if stats["text_tokens"] > self.manifest["max_text_tokens"]:
                raise ValueError("Text exceeds max_text_tokens")
            if ids:
                values = self.backbone.text(mx.array([ids]))
                for i in range(len(ids)):
                    yield values[:, i : i + 1]

    def _codec0(self, logits, seen, stops, key):
        """Sample the first codebook with repetition penalty, top-k and top-p."""
        cfg, x = self.config, logits.reshape(-1).astype(mx.float32)
        if cfg.repetition_penalty != 1 and seen:
            ids = mx.array(sorted(seen))
            old = x[ids]
            x[ids] = mx.where(old < 0, old * cfg.repetition_penalty, old / cfg.repetition_penalty)
        columns = mx.arange(x.size)
        allowed = columns < self.manifest["vocab_size"]
        for stop in stops:
            allowed = allowed | (columns == stop)
        x = mx.where(allowed, x, -mx.inf) / max(cfg.temperature, 1e-5)
        ids = mx.argsort(-x)[: cfg.top_k or None]
        p = mx.softmax(x[ids])
        keep = (mx.cumsum(p) - p) <= cfg.top_p
        return ids[mx.random.categorical(mx.where(keep, mx.log(p), -mx.inf), key=key)]

    def _reindex(self, talker, mtp, plen, anchor, segment_start, length, depth):
        cfg = self.config
        recent = max(anchor, segment_start, length - cfg.keep_recent_frames)
        if recent <= anchor:
            return talker, mtp, length, depth, False
        talker = compact(talker, anchor, recent, length, False)
        if depth > plen + cfg.mtp_keep_recent_frames:
            mtp = compact(mtp, plen, depth - cfg.mtp_keep_recent_frames, depth, True)
            depth = plen + cfg.mtp_keep_recent_frames
        return talker, mtp, anchor + length - recent, depth, True

    def synthesize_stream(
        self, text, *, language="auto", speaker="llada_female", instruct="", seed=43, stats_out=None
    ):
        """Yield 1920-sample float32 PCM frames at 24 kHz."""
        cfg, m, started = self.config, self.manifest, time.perf_counter()
        streaming = not isinstance(text, str)
        if streaming and (language is None or str(language).strip().lower() == "auto"):
            raise ValueError("Specify a language for streaming text")
        lang = resolve_language(language, "" if streaming else text)
        chinese = lang.canonical_lang == "chinese"
        if not streaming and cfg.enable_tn and chinese:
            text = normalize_chinese(text)
        target = cfg.target_chars_override or lang.target_chars
        max_frames = cfg.max_frames_override or lang.max_frames
        live = _ZhTextSegments(text, target=target, reserve=0) if streaming and chinese else None
        if live:
            segments = live.segments()
        elif streaming:
            segments = [text]
        elif chinese:
            segments = split_zh_chunks(text, target_chars=target)
        else:
            segments = split_en_chunks(
                text, target_chars=target, max_chars=cfg.max_chars_override or lang.max_chars,
                max_weighted_words=lang.max_weighted_units,
            )

        if not streaming and not segments:
            if stats_out is not None:
                stats_out.update(language=lang.canonical_lang, status="empty", eos=False, frames=0)
            return

        talker, mtp, plen = self._prefix(speaker, lang.runtime_lang_arg, instruct)
        wave_state = self.decoder.initial()
        feedback = self.conditioning["codec_bos"]
        detail = mx.zeros_like(feedback)
        key = mx.random.key(int(seed))
        # Filled rows of the backbone and MTP caches. Rows past them are scratch.
        length = depth = anchor = plen
        frames = evictions = segment_ends = silence_stops = forced = 0
        first_ms, status = None, "frame_limit"
        total = 0 if live else len(segments)

        for k, part in enumerate(segments):
            total += bool(live)
            last = k == total - 1
            counts = dict(text_tokens=0)
            if streaming:
                units, budget = part, max_frames
            else:
                units = [part]
                size = len(part) if chinese else count_spoken_units(part, lang.canonical_lang)
                budget = max(lang.chunk_max_frames_min, int(size * lang.chunk_max_frames_mult))
            values, text_done, done = self._text_values(units, counts), False, False
            seen = deque(maxlen=cfg.sliding_seen) if cfg.sliding_seen > 0 else set()
            segment_start, quiet = length, 0

            for step in range(min(max_frames - frames, budget)):
                if length >= m["max_past"] - 2:
                    status = "kv_limit"
                    break
                add = self.conditioning["pad"]
                if not text_done:
                    add = next(values, None)
                    if add is None:
                        if step == 0:
                            raise ValueError("No text tokens to synthesize")
                        if live:
                            last = not live.pending
                        add = self.conditioning["eos"] if last else self.segment_text
                        text_done = True
                hidden, logits, grown = self.backbone(feedback + add, length, talker)
                stops = ()
                if step >= 2 and text_done:
                    stops = (m["codec_eos_id"] if last else CODEC_SEG_EOS_ID,)
                key, k0, k1 = mx.random.split(key, 3)
                codec0 = self._codec0(logits, set(seen), stops, k0)
                mx.async_eval(codec0)
                # Build the likely rest of the frame while the first code is computed.
                noise = mx.random.gumbel((15, m["logits_topk"]), key=k1)
                # A stop code has no row in the codebook tables. Its frame is discarded.
                code = mx.minimum(codec0, m["vocab_size"] - 1).reshape(1, 1)
                codes, next_feedback, next_detail, next_mtp = self.acoustic(
                    hidden, code, detail, 1.0 / cfg.temperature, noise, depth,
                    mtp, m["feedback_codebooks"],
                )
                pcm, next_wave = self.decoder(codes, frames, wave_state)
                selected = codec0.item()
                if selected == m["codec_eos_id"]:
                    status, done = "eos", True
                    break
                if selected == CODEC_SEG_EOS_ID:
                    segment_ends, done = segment_ends + 1, True
                    talker, length = grown, length + 1
                    break
                seen.append(selected) if cfg.sliding_seen > 0 else seen.add(selected)
                mx.eval(pcm, next_feedback, next_detail, next_mtp, next_wave, grown)
                samples = np.array(pcm)
                if first_ms is None:
                    first_ms = round((time.perf_counter() - started) * 1000, 2)
                yield samples

                talker, mtp, wave_state = grown, next_mtp, next_wave
                feedback, detail = next_feedback, next_detail
                length, depth, frames = length + 1, depth + 1, frames + 1
                if cfg.do_reindex and cfg.reindex_stride > 0:
                    fixed = plen + cfg.anchor_frames if k == 0 else anchor
                    if length >= fixed + cfg.keep_recent_frames + cfg.reindex_stride:
                        before = length
                        talker, mtp, length, depth, cut = self._reindex(
                            talker, mtp, plen, fixed, fixed, length, depth
                        )
                        if cut:
                            segment_start = max(fixed, segment_start - (before - length))
                            evictions += 1
                if cfg.silence_early_stop_frames > 0 and text_done:
                    loud = float(np.sqrt(np.mean(samples * samples))) >= cfg.silence_rms_threshold
                    quiet = 0 if loud else quiet + 1
                    if quiet >= cfg.silence_early_stop_frames:
                        silence_stops, done = silence_stops + 1, True
                        if last:
                            status = "eos"
                        else:
                            segment_ends += 1
                        break

            if not done and status != "kv_limit":
                if last or not cfg.advance_on_chunk_limit or frames >= max_frames:
                    status = "chunk_frame_limit"
                    break
                forced += 1
            if status in ("eos", "kv_limit") or frames >= max_frames:
                break
            if k == 0:
                anchor = min(length, plen + cfg.anchor_frames)
            elif cfg.do_reindex:
                talker, mtp, length, depth, cut = self._reindex(
                    talker, mtp, plen, anchor, segment_start, length, depth
                )
                evictions += cut
            feedback = self.segment

        if stats_out is not None:
            stats_out.update(
                language=lang.canonical_lang, speaker=speaker, status=status, eos=status == "eos",
                frames=frames, duration_seconds=round(frames * 0.08, 2), ttfa_ms=first_ms,
                evictions=evictions, seg_eos_hits=segment_ends, total_chunks=total,
                silence_early_stops=silence_stops, forced_chunk_advances=forced,
                wall_s=round(time.perf_counter() - started, 2),
            )


def load_talker(path):
    limit_buffer_cache()
    return MLXTalker(path)
