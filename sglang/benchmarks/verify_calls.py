"""Synchronized WebSocket calls with timed PCM playback acknowledgments (Python 3.11+)."""

import argparse
import asyncio
import base64
import json
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from websockets.asyncio.client import connect

clock = time.perf_counter


def frames(path):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    data = resample_poly(audio.mean(axis=1), 16000, rate)
    return np.pad(data, (0, -len(data) % 6400)).astype("<f4").reshape(-1, 6400)


class Player:
    """Mirror call.js scheduling without accessing a physical output device."""

    def __init__(self, ws, limit):
        self.ws, self.limit = ws, limit
        self.epoch = self.pending = self.peak = self.stale = 0
        self.intervals, self.gaps, self.cuts = [], [], []
        self.ends, self.started, self.first = {}, {}, {}
        self.tasks = set()
        self.sid = None
        self.done = set()

    def cancel(self, epoch, now, reason):
        if epoch <= self.epoch:
            return
        playing = any(a <= now < b for a, b in self.intervals)
        self.intervals = [[a, min(b, now)] for a, b in self.intervals if a < now]
        self.cuts.append((now, reason, playing, self.pending))
        self.epoch, self.pending, self.sid = epoch, 0, None

    async def ack(self, p, due, duration):
        await asyncio.sleep(max(0, due - clock()))
        if self.epoch == p["epoch"]:
            self.pending -= duration
            await self.ws.send(
                json.dumps(
                    dict(
                        type="playback",
                        speech_id=p["speech_id"],
                        epoch=self.epoch,
                        played_samples=p["audio_samples_end"],
                    )
                )
            )

    def schedule(self, p, now):
        if p["epoch"] < self.epoch:
            self.stale += 1
            return
        self.cancel(p["epoch"], now, "implicit")
        sid = p["speech_id"]
        pcm = np.frombuffer(base64.b64decode(p["pcm_f32_base64"]), dtype="<f4")
        assert len(pcm) == p["samples"] and np.isfinite(pcm).all()
        end = p["audio_samples_end"]
        assert end == self.ends.get(sid, 0) + len(pcm), (
            end,
            self.ends.get(sid),
            len(pcm),
        )
        self.ends[sid] = end
        if sid in self.started:
            self.first.setdefault(sid, (now - self.started[sid]) * 1000)
        duration = len(pcm) / p["sample_rate"]
        self.pending += duration
        self.peak = max(self.peak, self.pending)
        assert self.peak <= self.limit / 1000 + 1e-6
        if self.sid and self.intervals[-1][1] > now:
            self.intervals[-1][1] += duration
        else:
            if self.sid == sid:
                self.gaps.append((now, now + 0.2 - self.intervals[-1][1]))
            self.intervals.append([now + 0.2, now + 0.2 + duration])
        self.sid = sid
        task = self.group.create_task(self.ack(p, self.intervals[-1][1], duration))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)


async def call(args, barrier, request, audio, follow):
    async with connect(
        args.url.replace("http", "ws", 1) + "/api/conversation", origin=args.origin
    ) as ws:
        await barrier.wait()
        began = clock()
        await ws.send(json.dumps(request))
        ready = json.loads(await asyncio.wait_for(ws.recv(), 30))
        assert ready["type"] == "ready", ready
        setup = (clock() - began) * 1000
        player = Player(ws, ready["playback_lead_ms"])
        sent, rtt, latency, messages, errors = [], [], [], [], []

        async def receive():
            async for raw in ws:
                e = json.loads(raw)
                now = clock()
                kind = e["type"]
                if kind in {"error", "notice", "input_skipped"}:
                    errors.append(e)
                elif kind == "chunk":
                    assert e["seq"] == len(rtt), e
                    rtt.append((now - sent[e["seq"]]) * 1000)
                    latency.append(e["latency_ms"])
                elif kind == "text":
                    messages.append((now, e["text"]))
                elif kind == "speech_started":
                    player.started[e["speech_id"]] = now
                elif kind == "cancel_audio":
                    player.cancel(e["epoch"], now, e.get("reason"))
                elif kind == "audio_packet":
                    p = e["packet"]
                    if p["type"] == "audio":
                        player.schedule(p, now)
                    elif p["type"] == "done":
                        player.done.add(p["speech_id"])
                    elif p["type"] == "error":
                        errors.append(p)

        await barrier.wait()
        start = clock()
        trigger = None
        async with asyncio.TaskGroup() as tg:
            player.group = tg
            tg.create_task(receive())
            for i in range(args.chunks):
                await asyncio.sleep(max(0, start + i * 0.4 - clock()))
                if i == args.at:
                    trigger = clock()
                    if args.manual:
                        await ws.send('{"type":"interrupt"}')
                data, idx = (follow, i - args.at) if trigger else (audio, i)
                sent.append(clock())
                await ws.send(data[idx].tobytes() if idx < len(data) else bytes(25600))
            await asyncio.sleep(0.4)
            stop = clock()
            for task in list(player.tasks):
                task.cancel()
            await ws.send('{"type":"stop"}')
        assert len(rtt) == args.chunks, (errors[:2], len(rtt))
        cuts = [
            (t, r, active, queued)
            for t, r, active, queued in player.cuts
            if trigger and trigger <= t < stop
        ]
        cut = cuts[0] if cuts else None
        spans = [(a, min(stop, b)) for a, b in player.intervals if a < stop]
        return dict(
            start=start,
            ready_ms=setup,
            lead_ms=player.limit,
            rtt_ms=rtt,
            server_ms=latency,
            first_ms=list(player.first.values()),
            peak_ms=1000 * player.peak,
            stale=player.stale,
            errors=[e["type"] for e in errors],
            drained=bool(
                player.ends
                and player.done == set(player.ends)
                and player.intervals
                and player.intervals[-1][1] <= stop
            ),
            gaps=player.gaps,
            spans=spans,
            playing_at_interrupt=any(a <= trigger < b for a, b in spans)
            if trigger
            else None,
            cancel_ms=1000 * (cut[0] - trigger) if cut else None,
            reason=cut[1] if cut else None,
            active_cancel=cut[2] if cut else False,
            queued_ms=1000 * cut[3] if cut else None,
            # A clipped fragment between manual stop and model listen is
            # old speech restarted under a new epoch, not a recovery.
            restarts=sum(active for _, _, active, _ in cuts[1:]),
            recovered=bool(cuts and any(a > cuts[-1][0] for a, b in spans)),
            text="".join(s for t, s in messages) if args.text else None,
        )


def summary(rows):
    edges = sorted(
        (t, d) for row in rows for a, b in row["spans"] for t, d in [(a, 1), (b, -1)]
    )
    last = active = 0
    overlap = []
    for timepoint, delta in edges:
        if active == len(rows):
            overlap.append(timepoint - last)
        active += delta
        last = timepoint

    def stats(values):
        return (
            np.round(np.percentile(values, [50, 99, 100]), 2).tolist() if values else []
        )

    times = [t for row in rows for t in row["rtt_ms"]]
    return dict(
        calls=len(rows),
        lead_ms=rows[0]["lead_ms"],
        chunks=len(times),
        misses=sum(t > 400 for t in times),
        ready=stats([r["ready_ms"] for r in rows]),
        rtt=stats(times),
        server=stats([t for r in rows for t in r["server_ms"]]),
        opening=stats([t for r in rows for t in r["rtt_ms"][:2]]),
        first=stats([t for r in rows for t in r["first_ms"]]),
        peak_ms=round(max(r["peak_ms"] for r in rows)),
        overlap_s=round(sum(overlap), 3),
        longest_s=round(max(overlap, default=0), 3),
        played_s=[round(sum(b - a for a, b in r["spans"]), 2) for r in rows],
        gaps=sum(len(r["gaps"]) for r in rows),
        stale=sum(r["stale"] for r in rows),
        errors=sum(len(r["errors"]) for r in rows),
        drained=sum(r["drained"] for r in rows),
        restarts=sum(r["restarts"] for r in rows),
        interrupted=sum(bool(r["playing_at_interrupt"]) for r in rows),
        cancel_ms=stats([r["cancel_ms"] for r in rows if r["cancel_ms"] is not None]),
        active=sum(r["active_cancel"] for r in rows),
        recovered=sum(r["recovered"] for r in rows),
    )


async def run(args):
    args.url = args.url.rstrip("/")
    u = urlsplit(args.url)
    args.origin = args.origin or f"{u.scheme}://{u.netloc}"
    async with httpx.AsyncClient(trust_env=False) as c:
        status = (await c.get(args.url + "/api/status")).raise_for_status().json()
    assert status["ready"]
    request = dict(
        type="start",
        chunk_ms=400,
        delegation_mode="preview",
        backend_model=status["default_model"],
    )
    audio = frames(args.input)
    follow = frames(args.follow) if args.follow else []
    barrier = asyncio.Barrier(args.calls)
    async with asyncio.timeout(args.chunks * 0.4 + 60):
        rows = await asyncio.gather(
            *(call(args, barrier, request, audio, follow) for _ in range(args.calls))
        )
    result = summary(rows)
    print(json.dumps(result), flush=True)
    args.out.write_text(
        json.dumps(dict(summary=result, calls=rows), ensure_ascii=False, indent=2)
    )
    if (
        result["misses"]
        or result["errors"]
        or (args.require_drain and result["drained"] < args.calls)
        or result["gaps"]
        or result["stale"]
        or result["restarts"]
        or result["longest_s"] <= args.min_overlap
        or (
            args.at >= 0
            and min(result[k] for k in ("active", "interrupted", "recovered"))
            < args.calls
        )
    ):
        raise SystemExit("Call verification failed; inspect the per-call report")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--url", default="http://localhost:18885")
    p.add_argument("--origin")
    p.add_argument("--calls", type=int, default=8)
    p.add_argument("--chunks", type=int, default=150)
    p.add_argument("--at", type=int, default=-1, help="Zero-based interrupt chunk")
    p.add_argument("--follow", type=Path, help="Second utterance at the interrupt")
    p.add_argument("--manual", action="store_true")
    p.add_argument("--min-overlap", type=float, default=0)
    p.add_argument(
        "--require-drain",
        action="store_true",
        help="Require every stream to complete synthesis and playout",
    )
    p.add_argument("--text", action="store_true", help="Include transcripts in report")
    p.add_argument("--out", type=Path, required=True)
    opts = p.parse_args()
    if opts.at >= opts.chunks or (opts.at >= 0 and not (opts.manual or opts.follow)):
        p.error("Choose an interrupt inside the call and supply --follow or --manual")
    asyncio.run(run(opts))
