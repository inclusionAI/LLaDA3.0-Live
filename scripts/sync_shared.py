"""Keep standalone source trees in sync without cross-package runtime imports."""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Edit the left-hand source. Commit the generated copies with the change.
PAIRS = (
    *(
        (f"hf/llada_live_thinker/{name}.py", f"sglang/src/duplex_live/{name}.py")
        for name in ("duplex_protocol", "system_prompt", "processing_llada_live")
    ),
    ("sglang/src/duplex_live/talker_instruct.py", "hf/llada_live_tts/instruct.py"),
    (
        "sglang/src/talker/mtp_streaming/checkpoint.py",
        "hf/llada_live_tts/checkpoint.py",
    ),
    ("sglang/src/talker/mtp_streaming/graphs.py", "hf/llada_live_tts/graphs.py"),
    (
        "sglang/src/talker/text_normalization.py",
        "hf/llada_live_tts/text_normalization.py",
    ),
)


def sync(root, *, write=False, thinker_dir=None):
    pairs = [(root / source, root, target) for source, target in PAIRS]
    if thinker_dir is not None:
        if not (thinker_dir / "config.json").is_file():
            raise ValueError("Expected a staged Thinker directory with config.json")
        package = root / "hf/llada_live_thinker"
        for source in sorted(package.iterdir()):
            if source.name in {"LICENSE-APACHE-2.0", "LEGAL.md"} or (
                source.suffix == ".py" and source.name != "__init__.py"
            ):
                pairs.append((source, thinker_dir, source.name))

    stale = []
    for source, base, target in pairs:
        content = source.read_bytes()
        destination = base / target
        if destination.is_symlink() or not destination.resolve().is_relative_to(
            base.resolve()
        ):
            raise ValueError(f"Unsafe destination: {target}")
        if destination.is_file() and destination.read_bytes() == content:
            continue
        if write:
            destination.write_bytes(content)
            print(f"Updated {destination}")
        else:
            stale.append(f"{destination} differs from {source}")
    if stale:
        raise SystemExit(
            "\n".join(stale + ["Re-run scripts/sync_shared.py with --write"])
        )
    print(f"Verified {len(pairs)} shared files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Refresh standalone copies"
    )
    parser.add_argument(
        "--thinker-dir",
        type=Path,
        help="Also check or update the Python sources and notices in a staged HF export",
    )
    sync(ROOT, **vars(parser.parse_args()))
