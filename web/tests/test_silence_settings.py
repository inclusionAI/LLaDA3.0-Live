"""Check adjustable noise gating while preserving speech, transients and chunk timing."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from web.audio_input import AdaptiveSilenceGate, canonicalize_silence, silence_settings


def apply(samples, settings):
    return canonicalize_silence(
        samples,
        settings["silence_gate"],
        settings["rms_threshold"],
        settings["peak_threshold"],
    )


def main():
    default = silence_settings()
    assert default["rms_threshold"] == 0.001 and default["peak_threshold"] == 0.01
    elevated = silence_settings(True, -45)
    for n in [3200, 6400]:
        noise = np.full(n, 0.003, dtype=np.float32)
        assert not apply(noise, default)[1]["silence_gated"]
        silent, stats = apply(noise, elevated)
        assert stats["silence_gated"] and stats["model_input_rms"] == 0
        assert (
            silent.shape == noise.shape
            and silent.dtype == noise.dtype
            and not silent.any()
        )
        assert (noise == np.float32(0.003)).all(), "input mutated"
        speech = np.full(n, 0.02, dtype=np.float32)
        assert not apply(speech, elevated)[1]["silence_gated"]
        transient = np.zeros(n, dtype=np.float32)
        transient[0] = 0.09
        assert not apply(transient, elevated)[1]["silence_gated"]
        assert not apply(noise, silence_settings(False, -45))[1]["silence_gated"]
    for db in [True, None, "-45", -73, -5, float("nan"), float("inf")]:
        try:
            silence_settings(True, db)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid threshold accepted: {db}")
    for value in [1, 0, "on", None]:
        try:
            silence_settings(value, -60)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid switch accepted")
        try:
            silence_settings(automatic=value)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid automatic switch accepted")
    bounded = AdaptiveSilenceGate(silence_settings(automatic=True))
    assert bounded.snapshot()["effective_silence_threshold_db"] == -30
    for _ in range(50):
        bounded.process(np.full(6400, 0.0001, dtype=np.float32))
    assert bounded.snapshot()["effective_silence_threshold_db"] == -30
    for value in [None, True, -73, -5, float("nan")]:
        try:
            silence_settings(minimum_db=value)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid automatic minimum accepted")
    noisy_speech_checks()
    boundary_checks()
    adaptive_checks()
    print(
        "SILENCE_SETTINGS_PASS: default preserved, larger noise gated, speech/peaks retained, exact chunk size, invalid settings rejected"
    )


def boundary_checks():
    for n in (3200, 6400):
        # 60 ms over -30 dBFS, diluted below the threshold by the pause.
        onset = np.zeros(n, dtype=np.float32)
        onset[-960:] = 0.045
        original = onset.copy()
        gate = AdaptiveSilenceGate(silence_settings(automatic=True))
        out, stats = gate.process(onset)
        assert stats["protected_ms"] == n // 16 and np.array_equal(out, original)
        assert np.array_equal(onset, original)
        for width in (320, 640):
            gate.configure(silence_settings(automatic=True))
            burst = np.zeros_like(onset)
            burst[:width] = 0.045
            assert not gate.process(burst)[0].any()
        gate.configure(silence_settings(automatic=True, minimum_db=-20))
        assert not gate.process(onset * 3)[0].any()

        # Fixed threshold: preserve only the first 20 ms of a fading tail.
        gate.configure(silence_settings())
        tail = np.full(n, 0.0002, dtype=np.float32)
        tail[:320] = 0.0014
        assert not gate.process(tail)[0].any()
        gate.process(np.full(n, 0.02, dtype=np.float32))
        original = tail.copy()
        out, stats = gate.process(tail)
        assert stats["protected_ms"] == 20 and not stats["silence_gated"]
        assert np.array_equal(out[:320], tail[:320]) and not out[320:].any()
        assert np.isclose(stats["model_input_rms"], np.sqrt(np.mean(out**2)))
        assert np.array_equal(original, tail) and not gate.process(tail)[0].any()
        gate.process(onset)
        gate.configure(silence_settings())
        assert not gate.process(tail)[0].any()
        gate.configure(silence_settings(False))
        assert np.array_equal(gate.process(tail)[0], tail)
    print("BOUNDARY_PASS: onset, isolated bursts, strict floors, one-frame tail, reset")


def adaptive_checks():
    rng = np.random.default_rng(734)
    elapsed = []
    for n in [3200, 6400]:
        gate = AdaptiveSilenceGate(silence_settings(automatic=True, minimum_db=-72))
        other = AdaptiveSilenceGate(silence_settings(automatic=True, minimum_db=-72))

        def feed(rms, seconds):
            stats = None
            for _ in range(round(seconds * 16000 / n)):
                samples = rng.normal(0, rms, n).astype(np.float32)
                original = samples.copy()
                before = time.perf_counter()
                output, stats = gate.process(samples)
                elapsed.append((time.perf_counter() - before) * 1000)
                assert output.shape == samples.shape and output.dtype == samples.dtype
                assert np.array_equal(samples, original)
            return stats

        # Startup does not immediately learn a speaker as noise.
        initial = gate.process(np.full(n, 0.02, dtype=np.float32))[1]
        assert (
            not initial["silence_gated"]
            and initial["input_settings"]["silence_calibrating"]
        )
        noisy = feed(0.003, 8)
        db = noisy["input_settings"]["effective_silence_threshold_db"]
        assert -46 < db < -43 and noisy["silence_gated"], noisy
        assert other.snapshot()["effective_silence_threshold_db"] == -60
        # Speech and impulses remain, followed by a short release hold.
        assert not gate.process(np.full(n, 0.02, dtype=np.float32))[1]["silence_gated"]
        tail = gate.process(np.full(n, 0.003, dtype=np.float32))[1]
        assert not tail["silence_gated"] and tail["silence_hangover"]
        impulse = np.zeros(n, dtype=np.float32)
        impulse[0] = 0.09
        assert not gate.process(impulse)[1]["silence_gated"]
        # Digital mute freezes the estimate; it is not room calibration.
        before_mute = gate.snapshot()["effective_silence_threshold_db"]
        for _ in range(20):
            gate.process(np.zeros(n, dtype=np.float32))
        assert gate.snapshot()["effective_silence_threshold_db"] == before_mute
        quiet = feed(0.0001, 8)
        assert quiet["input_settings"]["effective_silence_threshold_db"] == -72, quiet
        # A changing speech envelope cannot drive the estimator upwards.
        gate.configure(silence_settings(automatic=True, minimum_db=-72))
        for _ in range(round(8 * 16000 / n)):
            levels = np.tile(
                np.array([-65, -40, -55, -30], dtype=np.float32), n // 1280
            )
            speech = np.repeat(10 ** (levels / 20), 320)
            gate.process(speech)
        assert gate.snapshot()["effective_silence_threshold_db"] == -60
        feed(0.02, 12)
        assert gate.snapshot()["effective_silence_threshold_db"] > -30
        gate.configure(silence_settings(True, -45, False))
        manual = feed(0.003, 1)
        assert (
            manual["silence_gated"]
            and manual["input_settings"]["effective_silence_threshold_db"] == -45
        )
        gate.configure(silence_settings(False, -45, True))
        assert not feed(0.003, 2)["silence_gated"]
    print(
        "ADAPTIVE_SILENCE_PASS",
        {
            "chunks": len(elapsed),
            "mean_ms": round(float(np.mean(elapsed)), 3),
            "p99_ms": round(float(np.percentile(elapsed, 99)), 3),
        },
    )


def noisy_speech_checks():
    # A changing background voice does not qualify as stable noise. Its energy
    # must still be suppressible immediately through the user-selected minimum.
    for n in [3200, 6400]:
        levels = np.resize(np.array([-34, -29, -25, -31]), n // 320)
        background = np.repeat(10 ** (levels / 20), 320).astype(np.float32)
        baseline = AdaptiveSilenceGate(silence_settings(automatic=True))
        raised = AdaptiveSilenceGate(silence_settings(automatic=True, minimum_db=-20))
        assert not baseline.process(background)[1]["silence_gated"]
        clean, stats = raised.process(background)
        assert stats["silence_gated"] and not clean.any(), stats
        assert stats["input_settings"]["effective_silence_threshold_db"] == -20
        near_end = np.full(n, 10 ** (-12 / 20), dtype=np.float32)
        assert not raised.process(near_end)[1]["silence_gated"]
        raised.process(background)  # Existing release hold after near-end voice.
        assert raised.process(background)[1]["silence_gated"]
        for floor in [-24, -18, -12, -6]:
            raised.configure(silence_settings(automatic=True, minimum_db=floor))
            assert raised.snapshot()["effective_silence_threshold_db"] == floor
        # The estimator itself must also be able to rise beyond the old -28 cap.
        raised.configure(silence_settings(automatic=True, minimum_db=-20))
        for _ in range(round(8 * 16000 / n)):
            _, stats = raised.process(np.full(n, 10 ** (-24 / 20), dtype=np.float32))
        assert -19 < stats["input_settings"]["effective_silence_threshold_db"] < -17, (
            stats
        )
        assert stats["silence_gated"]
    print(
        "LOUD_BACKGROUND_GATE_PASS: -20 floor gates variable background, louder near-end retained, -6 boundary accepted, estimator exceeds old ceiling"
    )


main()
