"""Duplex adapter for the upstream LLaDA-Live BiKDA SGLang serving process.

The engine owns speculative decoding and streaming KV. CNN Left8 sessions
reuse the Omni audio worker and pass only the five projected vectors.
The harness retains its existing protocol parser, TTS writer and delegation bus.
"""

import base64
import concurrent.futures
import json
import os
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import torch
from transformers import AutoTokenizer, WhisperFeatureExtractor

from .llada_live_stream import LLaDA3LiveAudio, LLaDA3LivePromptMixin, LLaDA3LiveResultAdapter, thinker_config
from .thinker_api import ATTRIBUTES, DelegationStream
from .speech_decode import SpeechDecoding


class SelfSpecFrontend(LLaDA3LivePromptMixin):
    def __init__(self, *, engine_url=None):
        self.model = Path(os.environ["DUPLEX_LLADA_LIVE_MODEL"])
        self.client = httpx.Client(
            base_url=engine_url
            or os.environ.get("DUPLEX_CLOVER_URL", "http://127.0.0.1:18895"),
            timeout=120,
            trust_env=False,
        )
        response = self.client.get("/server_info")
        response.raise_for_status()
        serving = response.json()
        if serving["speculative_algorithm"] not in (None, "CLOVER"):
            raise ValueError("Expected the upstream AR or CLOVER engine")
        speculative = serving["speculative_algorithm"] == "CLOVER"
        mode = "self-spec" if speculative else "ar"
        # Benchmarks can explicitly address two engines in the same process.
        if engine_url is None and os.getenv("DUPLEX_CLOVER_MODE", mode) != mode:
            raise ValueError(
                f"Configured decoding mode differs from live engine ({mode})"
            )
        if Path(serving["model_path"]).resolve() != self.model.resolve():
            raise ValueError("Harness/engine checkpoint mismatch")
        config = thinker_config(self.model)
        text = config["thinker_config"]["text_config"]
        duplex = config["duplex"]
        mode = os.getenv("DUPLEX_LLADA_LIVE_AUDIO_MODE", "chunk")
        if mode not in ("chunk", "cnn_left8"):
            raise ValueError(f"Unsupported Clover audio mode: {mode}")
        left = 8 if mode == "cnn_left8" else 0
        if (
            not serving["enable_streaming_session"]
            or serving["max_running_requests"] < 2
        ):
            raise ValueError(
                "Start the engine with streaming KV and spare request rows"
            )
        self.context_tokens = serving["context_length"]
        self.proposal_width = text["self_spec_config"]["block_size"]
        protocol = json.loads((self.model / "duplex_protocol.json").read_text())
        if protocol != duplex["protocol"] or left != duplex["audio_left_context_chunks"]:
            raise ValueError("Checkpoint duplex protocol or audio window mismatch")
        self.ids = protocol["ids"]
        if (
            protocol["chunk_ms"] != 400
            or protocol["max_text_tokens"] != 5
            or self.ids["im_end"] != text["eos_token_id"]
        ):
            raise ValueError("Incompatible LLaDA-Live duplex protocol")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model, trust_remote_code=False
        )
        self.init_protocol(protocol)
        self.limit = min(
            4,
            serving.get("pp_max_micro_batch_size") or 1,
            serving["max_running_requests"] - 1,
        )
        self.collect = threading.Condition()
        self.pending = {}
        self.audio = self.audio_graphs = None
        if left:
            from .left8_graphs import Left8Graphs

            device = torch.device("cuda", torch.cuda.current_device())
            self.audio = LLaDA3LiveAudio(device, self.model)
            self.audio_graphs = Left8Graphs(self.audio, self.limit)
            self.extractor = self.audio.extractor
        else:
            self.extractor = WhisperFeatureExtractor.from_pretrained(self.model)
        self.special = set(self.tokenizer.all_special_ids)
        self.delegation = os.environ.get("DUPLEX_LLADA_LIVE_DELEGATION") == "1"
        self.delegation_open = self.tokenizer.get_vocab().get("<delegation>")
        self.delegation_close = self.tokenizer.get_vocab().get("</delegation>")
        if (
            self.delegation
            and not {self.delegation_open, self.delegation_close} <= self.special
        ):
            raise ValueError("Delegation requires both special tag tokens")
        self.attributes = {
            self.tokenizer.convert_tokens_to_ids("<|" + name + "|>"): name
            for name in ATTRIBUTES
        }
        mode_name = os.getenv("DUPLEX_CLOVER_SAMPLING", "greedy")
        if mode_name not in ("greedy", "rejection"):
            raise ValueError("Expected greedy or rejection sampling")
        if bool(serving.get("duplex_rejection")) != (mode_name == "rejection"):
            raise ValueError("Sampling configuration differs from live engine")
        self.speech_decode = None
        if mode_name == "rejection":
            if not speculative:
                raise ValueError("Start the matching CLOVER rejection engine first")
            if serving.get("speculative_clover_verify_width") == 1:
                raise ValueError("Rejection sampling requires verify width >= 2")
            self.device = "cpu"
            self.vocab = int(text["vocab_size"])
            self.assigned_vocab = len(self.tokenizer)
            self.speech_decode = SpeechDecoding(self)
            if (
                self.speech_decode.temperature <= 0
                or not 2 <= self.speech_decode.top_k <= 64
            ):
                raise ValueError(
                    "Rejection requires positive temperature and top_k=2..64"
                )
        self.decode_cap = 12
        self.configure_prompts(duplex)
        self.session_systems = {}
        self.delegation_streams = {}
        self.tokens = {}
        self.sequences = {}
        self.adapter = LLaDA3LiveResultAdapter(self)
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.closed = False
        self.last_stats = {}
        _, prompt = self.prepare_system_prompt(None)
        decoder = f"SelfSpec B{self.proposal_width}" if speculative else "AR"
        self.info = {
            "backend": "sglang-omni",
            "frontend_model": os.environ.get(
                "DUPLEX_LLADA_LIVE_MODEL_NAME", f"LLaDA3.0-Live Thinker {decoder} ({mode_name})"
            ),
            "checkpoint": self.model.name,
            "model": str(self.model),
            "thinker": "native SGLang LLaDA-Live BiKDA / streaming session KV",
            "context_tokens": serving["context_length"],
            "kv_pool_tokens": serving["max_total_tokens"],
            "max_sessions": min(8, serving["max_running_requests"] - self.limit),
            "max_active_engine_requests": self.limit,
            "chunk_ms": [400],
            "tts_token_transport": "llada_live_ids",
            "automatic_delegation": self.delegation,
            "delegation_format": "<delegation>plain text</delegation>",
            "supports_paralanguage": True,
            "supports_custom_system_prompt": True,
            "system_prompt_presets": self.prompt_presets,
            "default_system_prompt": prompt,
            "audio_context_mode": mode,
            "audio_left_context_chunks": left,
            "audio_cnn_cache": bool(left),
            "audio_layer_graphs": bool(self.audio_graphs),
            "audio_transformer_kv_cache": False,
            "audio_emitted_tokens_per_chunk": 5,
            "speculative_algorithm": serving["speculative_algorithm"],
            "proposal_width": self.proposal_width if speculative else None,
            "inference_policy": mode_name,
            "speech_decoding": (
                self.speech_decode.stats if self.speech_decode else {"temperature": 0}
            ),
            "system_prefill": "upstream streaming-session prefill",
        }

    def warmup(self):
        """Exercise first and continuing chunks on the actual serving thread."""
        silence = np.zeros(6400, dtype=np.float32)
        count = max(2, self.info["audio_left_context_chunks"] + 1)
        # Two independent starts cover both first-use and capture. Always
        # release the temporary sessions, even when a partial open fails.
        for size in range(1, self.limit + 1):
            for repeat in range(2):
                sids = ["protocol_probe_" + uuid.uuid4().hex for _ in range(size)]
                try:
                    for sid in sids:
                        self._reserve(sid)
                    # Exercise simultaneous system prefills before accepting calls.
                    self._prefill(sids)
                    for _ in range(count if size == 1 and not repeat else 3):
                        pending = [self.step_async(sid, silence, "") for sid in sids]
                        for future in pending:
                            result = future.result(timeout=120)
                            errors = [
                                error
                                for error in result["protocol_errors"]
                                if error != "more_than_5_body_tokens"
                            ]
                            if errors:
                                raise RuntimeError(
                                    f"Checkpoint interaction protocol failed: {errors}"
                                )
                finally:
                    for sid in sids:
                        self.close(sid)
                    self.last_stats = {}
        return count

    def prepare_system_prompt(self, value, *, for_call=False):
        ids, prompt = super().prepare_system_prompt(value, for_call=for_call)
        if (
            len(ids) + len(self.chunk) + self.decode_cap + self.proposal_width
            > self.context_tokens
        ):
            raise ValueError(
                "System prompt leaves no room for a full speculative block"
            )
        return ids, prompt

    def request(self, path, body):
        response = self.client.post(path, json=body)
        response.raise_for_status()
        return response.json() if response.content else None

    def _reserve(self, sid, system_prompt=None):
        if sid in self.session_systems:
            raise ValueError("Duplicate self-spec session")
        ids, prompt = self.prepare_system_prompt(system_prompt, for_call=True)
        opened = self.request(
            "/open_session",
            {
                "session_id": sid,
                "capacity_of_str_len": self.context_tokens,
                "streaming": True,
            },
        )
        if opened != sid:
            raise RuntimeError(f"Failed to open engine session: {opened}")
        self.session_systems[sid] = (ids, prompt)
        self.tokens[sid] = self.sequences[sid] = 0
        self.delegation_streams[sid] = DelegationStream(
            self.delegation_open, self.delegation_close
        )
        if self.audio:
            self.audio.open_context(sid)

    def _generate(self, bodies):
        if len(bodies) == 1:
            replies = [self.request("/generate", bodies[0])]
        else:
            payload = {k: [body[k] for body in bodies] for k in bodies[0]}
            replies = self.request("/generate", payload)
        by_id = {r["meta_info"]["id"]: r for r in replies}
        if set(by_id) != {b["rid"] for b in bodies}:
            raise RuntimeError("Unexpected engine batch response IDs")
        return by_id

    def _prefill(self, sids):
        bodies = [
            self._body(sid, self.session_systems[sid][0], maximum=0) for sid in sids
        ]
        if any(reply.get("output_ids") for reply in self._generate(bodies).values()):
            raise RuntimeError("System-only prefill unexpectedly generated tokens")
        for sid in sids:
            self.tokens[sid] = len(self.session_systems[sid][0])

    def open(self, sid, system_prompt=None):
        if sid in self.session_systems:
            raise ValueError("Duplicate self-spec session")
        try:
            self._reserve(sid, system_prompt)
            ids, prompt = self.session_systems[sid]
            began = time.perf_counter()
            self._prefill([sid])
        except Exception:
            self.close(sid)
            raise
        return {
            "system_prompt": prompt,
            "system_prefill_ms": (time.perf_counter() - began) * 1000,
            "system_prefill_tokens": len(ids),
        }

    def _body(self, sid, ids, *, maximum=12, audio_data=None):
        body = {
            "rid": uuid.uuid4().hex,
            "input_ids": ids,
            "session_params": {"id": sid},
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": maximum,
                "stop_token_ids": [self.ids["im_end"]],
                "skip_special_tokens": False,
                "no_stop_trim": True,
            },
        }
        if audio_data is not None:
            body["audio_data"] = audio_data
            if self.speech_decode:
                # Keep prefill (the state decision) greedy. The streaming
                # worker samples only the subsequent verify rows.
                policy = self.speech_decode
                body["sampling_params"]["custom_params"] = dict(
                    duplex_rejection=True,
                    **policy.sampling,
                    window=policy.window,
                    penalty=policy.penalty,
                    history=policy.histories.get(sid, []),
                    special=sorted(policy.special),
                    states=sorted(policy.states),
                    stop=sorted(policy.stop - {None}),
                    eos=self.ids["im_end"],
                    private=bool(self.delegation_streams[sid].depth),
                )
        return body

    def step_async(self, sid, audio, prefix, ms=400):
        if ms != 400:
            raise ValueError("This checkpoint requires 400ms chunks")
        wave = np.asarray(audio, dtype=np.float32).copy()
        future = concurrent.futures.Future()
        with self.collect:
            if sid in self.pending:
                raise ValueError("Session already has a queued audio chunk")
            if not self.pending:
                self.executor.submit(self._dispatch)
            self.pending[sid] = (wave, prefix, future)
            self.collect.notify()
        return future

    def _dispatch(self):
        # A single owner serializes graph replays and per-session history.
        with self.collect:
            size = min(self.limit, len(self.session_systems))
            if size > 1:
                self.collect.wait_for(lambda: len(self.pending) >= size, timeout=0.002)
            jobs = [
                (sid, *self.pending.pop(sid))
                for sid in list(self.pending)[: self.limit]
            ]
            if self.pending:
                self.executor.submit(self._dispatch)
        rows = []
        began = time.perf_counter()
        for sid, wave, prefix, future in jobs:
            if not future.set_running_or_notify_cancel():
                continue
            try:
                ids, offset = self._chunk(sid, wave, prefix)
                rows.append(
                    SimpleNamespace(
                        sid=sid, wave=wave, ids=ids, offset=offset, future=future
                    )
                )
            except Exception as exc:
                future.set_exception(exc)
        if not rows:
            return
        try:
            if self.audio_graphs:
                groups = {}
                for row in rows:
                    ctx = self.audio.contexts[row.sid]
                    groups.setdefault(min(ctx.seen, 8), []).append(row)
                for group in groups.values():
                    contexts = [self.audio.contexts[r.sid] for r in group]
                    embeds, finite, timing = self.audio_graphs.encode(
                        contexts, [r.wave for r in group]
                    )
                    raw = embeds.contiguous().view(torch.uint8).cpu().numpy()
                    for i, row in enumerate(group):
                        if not finite[i]:
                            raise ValueError("Nonfinite audio embedding")
                        row.timing, row.audit = timing, contexts[i].audit.pop()
                        row.item = dict(
                            format="llada3_live_left8_bf16",
                            offset=row.offset,
                            embeddings=base64.b64encode(raw[i]).decode("ascii"),
                        )
            else:
                for row in rows:
                    row.item, row.timing, row.audit = self._mel(
                        row.sid, row.wave, row.offset
                    )
            bodies = [
                self._body(r.sid, r.ids, maximum=self.decode_cap, audio_data=[r.item])
                for r in rows
            ]
            prepare_ms = (time.perf_counter() - began) * 1000
            by_id = self._generate(bodies)
            for row, body in zip(rows, bodies):
                try:
                    result = self._finish(row, by_id[body["rid"]], began, prepare_ms)
                    result["timing_ms"]["batch_size"] = len(rows)
                    row.future.set_result(result)
                except Exception as exc:
                    row.future.set_exception(exc)
        except Exception as exc:
            for row in rows:
                if not row.future.done():
                    row.future.set_exception(exc)

    def _chunk(self, sid, wave, prefix):
        if wave.shape != (6400,) or not np.isfinite(wave).all():
            raise ValueError("Expected 6400 finite float32 samples")
        if prefix and not self.delegation:
            raise ValueError("Backend event injection is disabled")
        head = self.suffix if self.sequences[sid] else []
        ids = head + self.chunk
        offset = len(head) + self.chunk.index(
            self.tokenizer.convert_tokens_to_ids("<|audio_pad|>")
        )
        if prefix:
            end_user = ids.index(self.ids["im_end"], offset + 5)
            ids[end_user:end_user] = self.tokenizer.encode(
                "\n" + prefix, add_special_tokens=False
            )
        if (
            self.tokens[sid] + len(ids) + self.decode_cap + self.proposal_width
            > self.context_tokens
        ):
            raise ValueError("Session context budget exhausted; start a new session")
        return ids, offset

    def _mel(self, sid, wave, offset):
        features = self.extractor(
            wave,
            sampling_rate=16000,
            padding=False,
            truncation=False,
            return_tensors="np",
        ).input_features[0]
        if features.shape != (128, 40):
            raise ValueError(f"Invalid mel dimensions: {features.shape}")
        mel = np.pad(features, ((0, 0), (0, 60)))
        item = dict(
            format="llada3_live_features_v1",
            feature_length=40,
            offset=offset,
            input_features=mel.tolist(),
        )
        timing = dict(audio_encoder=None)
        audit = dict(
            current_chunk=self.sequences[sid],
            first_visible_chunk=self.sequences[sid],
            visible_chunks=1,
            encoder_tokens=5,
            emitted_tokens=5,
        )
        return item, timing, audit

    def _finish(self, row, reply, began, prepare_ms):
        sid, ids, timing, audit = row.sid, row.ids, row.timing, row.audit
        if reply["meta_info"]["cached_tokens"] < self.tokens[sid] - 1:
            raise RuntimeError("Streaming session lost its cached prefix")
        output = reply["output_ids"]
        finish = reply["meta_info"]["finish_reason"]
        if finish.get("type") not in ("length", "stop"):
            raise RuntimeError(f"Engine request failed: {finish}")
        if not output or output[-1] != self.ids["im_end"]:
            raise RuntimeError(
                "前台模型未按双工协议结束当前音频块。请保留双工系统提示词，"
                "或恢复默认提示词后重新接通。"
            )
        origin = self.tokens[sid] + len(ids)
        data = SimpleNamespace(
            output_ids=output,
            req=SimpleNamespace(origin_input_ids=range(origin)),
            model_inputs={"meta": {"owner": sid}, "built_at": began},
        )
        result = self.adapter.finish(
            SimpleNamespace(request_id=reply["meta_info"]["id"]), data
        ).data
        self.tokens[sid] = origin + len(output)
        self.last_stats = reply["meta_info"]
        result["audio_context"] = audit
        self.sequences[sid] += 1
        result["engine_metrics"] = reply["meta_info"]
        result["timing_ms"].update(
            prepare=prepare_ms,
            audio_encoder=timing["audio_encoder"],
            prefill=None,
            decode=None,
            engine_wall=reply["meta_info"].get("e2e_latency", 0) * 1000,
            total=(time.perf_counter() - began) * 1000,
        )
        result["timing_scope"] = (
            "prepare includes local audio work; engine includes prefill/verify; total includes IPC"
        )
        return result

    def close(self, sid):
        if sid not in self.session_systems:
            return
        if self.speech_decode:
            self.speech_decode.histories.pop(sid, None)
        if self.audio:
            self.audio.close_context(sid)
        for mapping in (
            self.session_systems,
            self.tokens,
            self.sequences,
            self.delegation_streams,
        ):
            mapping.pop(sid, None)
        self.request("/close_session", {"session_id": sid})

    def is_alive(self):
        if self.closed:
            return False
        try:
            return self.client.get("/health", timeout=2).is_success
        except httpx.HTTPError:
            return False

    def health(self):
        return self.info | {
            "scheduler_alive": self.is_alive(),
            "sessions": len(self.session_systems),
            "last_engine_metrics": self.last_stats,
        }

    def stop(self):
        self.executor.shutdown(wait=True)
        for sid in list(self.session_systems):
            self.close(sid)
        self.closed = True
        self.client.close()
