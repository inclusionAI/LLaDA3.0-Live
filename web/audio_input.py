"""Canonical silence for a frontend trained with digitally silent pause chunks."""

import math
from collections import deque

import numpy as np

DEFAULT_SILENCE_DB = -60
DEFAULT_AUTO_MIN_DB = -30
SILENCE_DB_RANGE = (-72, -6)


def silence_settings(
    enabled=True,
    threshold_db=DEFAULT_SILENCE_DB,
    automatic=False,
    minimum_db=DEFAULT_AUTO_MIN_DB,
):
    if not isinstance(enabled, bool):
        raise ValueError("静音归零开关无效。")
    if not isinstance(automatic, bool):
        raise ValueError("自动静音阈值开关无效。")
    if (
        isinstance(minimum_db, bool)
        or not isinstance(minimum_db, (int, float))
        or not math.isfinite(minimum_db)
        or not SILENCE_DB_RANGE[0] <= minimum_db <= SILENCE_DB_RANGE[1]
    ):
        raise ValueError("自动阈值下限必须在 -72 到 -6 dBFS 之间。")
    if (
        isinstance(threshold_db, bool)
        or not isinstance(threshold_db, (int, float))
        or not math.isfinite(threshold_db)
        or not SILENCE_DB_RANGE[0] <= threshold_db <= SILENCE_DB_RANGE[1]
    ):
        raise ValueError("静音阈值必须在 -72 到 -6 dBFS 之间。")
    rms = 10 ** (threshold_db / 20)
    return {
        "silence_gate": enabled,
        "silence_auto": automatic,
        "silence_auto_min_db": minimum_db,
        "silence_threshold_db": threshold_db,
        "rms_threshold": rms,
        # Preserve the original 10:1 peak guard for transient sounds.
        "peak_threshold": rms * 10,
    }


class AdaptiveSilenceGate:
    """Per-call energy noise floor tracking; all timing uses received samples.

    A two-second window of 20 ms RMS levels needs 1.6 s of observations before
    adaptation. Only a stable window (P90 - P10 <= 4 dB) can raise the threshold;
    variable speech cannot ratchet it upwards. The target is P20 + 6 dB, bounded
    to [configured minimum, ceiling] dBFS. The default range is [-30, -28].
    Raising the minimum shifts the ceiling with 2 dB headroom, capped at -6;
    lowering it preserves the original -28 ceiling.
    Rise is 6 dB/s and fall is 12 dB/s. This energy heuristic
    is not a speech classifier; the ceiling and manual mode protect its limits.
    """

    def __init__(self, settings):
        self.configure(settings)

    def configure(self, settings):
        self.settings = silence_settings(
            settings["silence_gate"],
            settings["silence_threshold_db"],
            settings.get("silence_auto", False),
            settings.get("silence_auto_min_db", DEFAULT_AUTO_MIN_DB),
        )
        self.ceiling_db = min(
            SILENCE_DB_RANGE[1], max(-28, self.settings["silence_auto_min_db"] + 2)
        )
        self.threshold_db = float(
            np.clip(
                settings["silence_threshold_db"],
                self.settings["silence_auto_min_db"],
                self.ceiling_db,
            )
        )
        self.levels = deque(maxlen=100)
        self.noise_db = None
        self.hangover = 0
        self.previous_pass = False

    def snapshot(self):
        db = (
            self.threshold_db
            if self.settings["silence_auto"]
            else self.settings["silence_threshold_db"]
        )
        return {
            **self.settings,
            "silence_auto_max_db": self.ceiling_db,
            "effective_silence_threshold_db": round(db, 2),
            "rms_threshold": 10 ** (db / 20),
            "peak_threshold": 10 ** (db / 20) * 10,
            "noise_floor_db": (
                None if self.noise_db is None else round(self.noise_db, 2)
            ),
            "silence_calibrating": self.settings["silence_auto"]
            and len(self.levels) < 80,
        }

    def process(self, samples):
        if not np.isfinite(samples).all():
            raise ValueError("输入音频包含非有限值。")
        active = self.settings["silence_gate"] and self.settings["silence_auto"]
        seconds = len(samples) / 16000
        if active:
            # Digital mute is not an observation of the room's noise floor.
            frames = samples.reshape(-1, 320)
            levels = 20 * np.log10(
                np.maximum(np.sqrt(np.mean(frames * frames, axis=1)), 1e-6)
            )
            self.levels.extend(float(db) for db in levels if db > -119)
            if len(self.levels) >= 80 and np.any(levels > -119):
                low, noise, high = np.percentile(self.levels, [10, 20, 90])
                target = float(
                    np.clip(
                        noise + 6,
                        self.settings["silence_auto_min_db"],
                        self.ceiling_db,
                    )
                )
                if target <= self.threshold_db or high - low <= 4:
                    self.noise_db = float(noise)
                    delta = np.clip(
                        target - self.threshold_db, -12 * seconds, 6 * seconds
                    )
                    self.threshold_db += float(delta)
        settings = self.snapshot()
        result, stats = canonicalize_silence(
            samples,
            settings["silence_gate"],
            settings["rms_threshold"],
            settings["peak_threshold"],
        )
        # A short syllable above the threshold can disappear in the RMS of
        # a 400 ms block. Use frames we already have, without lookahead.
        protected = 0
        passed = not stats["silence_gated"]
        if (
            not passed
            and active
            and settings["silence_auto_min_db"] <= DEFAULT_AUTO_MIN_DB
        ):
            # Require 60 ms of sustained energy and at least 6 dB of contrast.
            # Keep explicitly raised noise floors on the stricter block gate.
            above = levels >= self.threshold_db
            if levels.min() < self.threshold_db - 6 and np.any(
                above[:-2] & above[1:-1] & above[2:]
            ):
                protected = len(samples)
        elif not passed and not active and self.previous_pass and len(samples) > 320:
            # Fixed gate: a fading tail at the start of the next block can
            # survive for one frame only. Require a 3 dB drop in the remainder.
            power = settings["rms_threshold"] ** 2
            if (
                settings["silence_threshold_db"] <= DEFAULT_AUTO_MIN_DB
                and np.mean(samples[:320] ** 2) >= power
                and np.mean(samples[320:] ** 2) < power / 2
            ):
                protected = 320
        self.previous_pass = passed
        if protected:
            # canonicalize_silence allocated a fresh zero buffer for this block.
            result[:protected] = samples[:protected]
            stats.update(
                silence_gated=False, model_input_rms=float(np.sqrt(np.mean(result**2)))
            )
        stats["protected_ms"] = protected // 16
        held = active and stats["silence_gated"] and self.hangover > 0
        if held:
            result = samples
            stats.update(silence_gated=False, model_input_rms=stats["input_rms"])
        if active and not stats["silence_gated"] and not held:
            self.hangover = 0.2
        else:
            self.hangover = max(0, self.hangover - seconds)
        stats.update(silence_hangover=held, input_settings=settings)
        return result, stats


def canonicalize_silence(
    samples, enabled=True, rms_threshold=0.001, peak_threshold=0.01
):
    if not np.isfinite(samples).all():
        raise ValueError("输入音频包含非有限值。")
    rms = float(np.sqrt(np.mean(samples * samples)))
    peak = float(np.max(np.abs(samples)))
    quiet = bool(enabled and rms < rms_threshold and peak < peak_threshold)
    return (np.zeros_like(samples) if quiet else samples), {
        "input_rms": rms,
        "input_peak": peak,
        "input_rms_db": 20 * math.log10(max(rms, 1e-6)),
        "model_input_rms": 0.0 if quiet else rms,
        "silence_gated": quiet,
    }
