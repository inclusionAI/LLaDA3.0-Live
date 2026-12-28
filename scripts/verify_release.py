"""Validate an unpacked unified archive using only the standard library."""

import argparse
from pathlib import Path
import runpy
import subprocess
import sys

from sync_shared import ROOT, sync

DOCUMENTS = {
    ".gitignore",
    "web/__init__.py",
    "web/audio_input.py",
    "web/index.html",
    "web/playback.py",
    "web/static/audio-worklet.js",
    "web/static/call.css",
    "web/static/call.js",
    "web/static/i18n.js",
    "web/tests/test_audio_worklet.cjs",
    "web/tests/test_language.cjs",
    "web/tests/test_playback.cjs",
    "web/tests/test_playback.py",
    "web/tests/test_prompt_presets.cjs",
    "web/tests/test_recording_policy.cjs",
    "web/tests/test_silence_settings.py",

    "README.md",
    "LICENSE",
    "LEGAL.md",
    "CONTRIBUTING.md",
    "docs/cookbook/README.md",
    "examples/agent_venus/README.md",
    "examples/agent_venus/bridge.py",
    "examples/agent_venus/button.py",
    "examples/agent_venus/contract.py",
    "examples/agent_venus/desktop.py",
    "examples/agent_venus/desktop_prompt.txt",
    "examples/agent_venus/live_audio.py",
    "examples/agent_venus/macos.py",
    "examples/agent_venus/requirements.txt",
    "examples/agent_venus/run.command",
    "examples/agent_venus/serve.sh",
    "examples/agent_venus/test_desktop.py",
    "scripts/sync_shared.py",
    "scripts/verify_release.py",
}
IMAGES = {
    f"assets/{name}.png"
    for name in (
        "architecture",
        "decoding",
        "duplex-benchmarks",
        "figure-1-benchmarks",
        "figure-2-architecture",
        "interaction-latency",
        "teams",
        "weather",
    )
}
RUNTIMES = ("hf", "sglang")


def verify(root, deny_file=None):
    # Run only validators from the trusted checkout, never code in the archive.
    checks = runpy.run_path(str(ROOT / "hf/scripts/verify_release.py"))
    paths = {p.as_posix() for p in checks["files"](root) if p.parts[0] not in RUNTIMES}
    difference = paths ^ (DOCUMENTS | IMAGES)
    if difference:
        raise ValueError(
            f"Unexpected or missing distribution files: {sorted(difference)}"
        )
    deny = []
    if deny_file:
        deny = [
            v.strip().casefold()
            for v in deny_file.read_text().splitlines()
            if v.strip()
        ]
    for name in DOCUMENTS:
        text = (root / name).read_text(encoding="utf-8")
        checks["check_text"](text, name)
        if any(value in text.casefold() for value in deny):
            raise ValueError(f"Private reference in {name}")
    for name in IMAGES:
        with (root / name).open("rb") as f:
            if f.read(8) != b"\x89PNG\r\n\x1a\n":
                raise ValueError(f"Invalid PNG: {name}")
    for runtime in RUNTIMES:
        folder = root / runtime
        if (folder / "LICENSE").read_bytes() != (root / "LICENSE").read_bytes():
            raise ValueError(f"Inconsistent project license in {runtime}")
        checker = ROOT / runtime / "scripts/verify_release.py"
        cmd = [sys.executable, "-B", checker, "--source", folder]
        if deny_file:
            cmd.extend(["--deny-file", deny_file])
        subprocess.run(cmd, check=True)
    sync(root)
    print("Unified source checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--deny-file", type=Path)
    args = parser.parse_args()
    verify(args.source, args.deny_file)
