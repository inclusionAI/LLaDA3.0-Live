"""Check an unpacked source archive without importing it."""

import argparse
import re
from pathlib import Path

# Match indicators without echoing potentially sensitive lines in CI logs.
PRIVATE = re.compile(
    r"(?i)(?:(?<!\w)/(?:mnt|home|Users|private/var|root|dev/shm|[a-z]+fs/workspace|[a-z]+/share/user)/"
    r"|(?:file|[a-z]+studio)://"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|\bsk-[a-z0-9_-]{24,}"
    r"|(?:api[_-]?key|access[_-]?token|password)[\"']?\s*[:=]\s*[\"'][a-z0-9_./+-]{16,})"
)


DENY = ()


def check_text(text, name):
    lowered = text.casefold() if DENY else ""
    if "\0" in text or PRIVATE.search(text) or any(word in lowered for word in DENY):
        raise ValueError(f"Private reference or binary content in {name}")


def files(root):
    if not root.is_dir() or root.is_symlink():
        raise ValueError("Expected a real directory")
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"Unsupported entry {rel}")
        if path.is_file():
            yield rel


def verify_source(root):
    required = {
        ".gitignore",
        "LICENSE",
        "AUDIO_LICENSE",
        "README.md",
        "requirements-hf.txt",
        "requirements-mlx.txt",
        "requirements-tts.txt",
        "docs/cookbook/llada_live_hf.md",
        "run_duplex.py",
        "serve_web.py",
        "hf_duplex.py",
        "scripts/verify_release.py",
    }
    required.update(
        f"llada_live_tts/{name}.py"
        for name in (
            "__init__",
            "__main__",
            "checkpoint",
            "graphs",
            "instruct",
            "modeling_talker",
            "runtime",
            "text_normalization",
        )
    )
    required.update(
        f"llada_live_mlx/{name}.py" for name in ("__init__", "model", "session", "talker")
    )
    required.update(
        f"llada_live_thinker/{name}"
        for name in (
            "LEGAL.md",
            "LICENSE-APACHE-2.0",
            "__init__.py",
            "causal_llada_live.py",
            "configuration_llada_live.py",
            "decoding_llada_live.py",
            "duplex_llada_live.py",
            "duplex_protocol.py",
            "experts_llada_live.py",
            "gates_llada_live.py",
            "modeling_llada_live.py",
            "modeling_llada_live_cuda.py",
            "preview_llada_live.py",
            "processing_llada_live.py",
            "system_prompt.py",
            "topk_llada_live.py",
        )
    )
    paths = set(files(root))
    for rel in paths:
        if str(rel) not in required and not (
            len(rel.parts) == 2
            and rel.parts[0] in {"tests", "benchmarks"}
            and rel.suffix == ".py"
            and rel.stem.isidentifier()
        ):
            raise ValueError(f"Unexpected source file {rel}")
        check_text((root / rel).read_text(encoding="utf-8"), rel)
    missing = required - {str(rel) for rel in paths}
    if missing:
        raise ValueError(f"Missing source files: {sorted(missing)}")
    return len(paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--deny-file", type=Path, help="Additional private strings, one per line"
    )
    args = parser.parse_args()
    if args.deny_file:
        DENY = tuple(
            line.strip().casefold()
            for line in args.deny_file.read_text().splitlines()
            if line.strip()
        )
    count = verify_source(args.source)
    print(f"Release checks passed for {count} files")
