"""Check an unpacked standalone source release."""

import argparse
import re
from pathlib import Path

GUIDE = Path("docs/cookbook/llada_live.md")
SOURCE_SUFFIXES = set(
    ".py .js .cjs .css .html .md .json .sh .txt .patch .example".split()
)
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
    paths = set(files(root))
    for rel in paths:
        if rel != GUIDE:
            if rel.parts[0] not in {
                "benchmarks",
                "config",
                "requirements",
                "scripts",
                "src",
                "tests",
                "third_party",
                "LICENSE",
                "README.md",
                "CONTRIBUTING.md",
                ".gitignore",
            } or (
                rel.name not in {".gitignore", "LICENSE"}
                and rel.suffix not in SOURCE_SUFFIXES
            ):
                raise ValueError(f"Unexpected file {rel}")
            if rel.parts[0] == "config" and rel.name not in {
                "protocol.json",
                "local.env.example",
                "selfspec.env.example",
                "responses_backend.example.json",
            }:
                raise ValueError(f"Local configuration {rel}")
        check_text((root / rel).read_text(encoding="utf-8"), rel)
    for rel in (
        GUIDE,
        Path("LICENSE"),
        Path("third_party/sglang/LICENSE"),
        Path("src/duplex_live/duplex_protocol.py"),
        Path("src/duplex_live/system_prompt.py"),
        Path("src/duplex_live/processing_llada_live.py"),
        Path("README.md"),
    ):
        if rel not in paths:
            raise ValueError(f"Missing distribution file {rel}")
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
