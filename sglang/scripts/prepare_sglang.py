"""Build a streaming LLaDA-Live source tree from public SGLang."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / "third_party/sglang"
UPSTREAM = "https://github.com/sgl-project/sglang.git"
REVISION = "17ba2c2e7c7b81f31a8a9e693e7435ab262c16b4"
# The formatter symlink points outside the Python source archive.
FORMAT_LINK = "python/sglang/srt/mem_cache/cpp_radix_tree/.clang-format"
PACKAGE_TREE = "02ca0fe2d98befbf7cb1dc85f71febd46d9f66ca"
LICENSE_BLOB = "9c422689c8f5c317c7c65153b1209349ec57007e"
PATCHES = [
    ROOT / f"scripts/patches/sglang-{part}.patch" for part in ("llada_live", "clover")
]
STAMP = ".duplex-sglang"


def inputs():
    return sorted((OVERLAY / "python").rglob("*.py")) + [
        OVERLAY / "examples/llada_live/serve_clover.sh"
    ]


def fingerprint():
    digest = hashlib.sha256(REVISION.encode())
    for file in PATCHES + inputs():
        digest.update(file.relative_to(ROOT).as_posix().encode())
        digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def patched_digest(tree):
    digest = hashlib.sha256()
    for patch in PATCHES:
        for line in patch.read_text().splitlines():
            if line.startswith("+++ b/"):
                digest.update(hashlib.sha256((tree / line[6:]).read_bytes()).digest())
    return digest.hexdigest()


def prepare(output, archive=None, check=False):
    stamp = f"{REVISION} {fingerprint()}\n"
    if output.exists() or check:
        marker = output / STAMP
        if not marker.is_file() or marker.read_text() != stamp + patched_digest(output):
            raise SystemExit(
                "Missing or stale engine. Run prepare_sglang.py with a fresh output path."
            )
        for file in inputs():
            if (output / file.relative_to(OVERLAY)).read_bytes() != file.read_bytes():
                raise SystemExit(f"Modified engine overlay: {file.name}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        tree = Path(tmp) / "source"
        tree.mkdir()

        def git(*args):
            return subprocess.check_output(
                ["git", "-c", "core.autocrlf=false", *args], cwd=tree, text=True
            ).strip()

        git("init", "-q")
        if not archive:
            git("fetch", "--depth=1", "--no-tags", UPSTREAM, REVISION)
            archive = Path(tmp) / "source.tar"
            git("archive", "-o", archive, REVISION, "python/sglang", "LICENSE")
        with tarfile.open(archive) as tar:
            for item in tar:
                name = item.name
                if name == FORMAT_LINK and item.issym():
                    continue
                if name not in {
                    "LICENSE",
                    "python",
                    "python/sglang",
                } and not name.startswith("python/sglang/"):
                    raise ValueError(f"Unexpected archive entry: {name}")
                if ".." in Path(name).parts or not (item.isfile() or item.isdir()):
                    raise ValueError(f"Invalid archive path: {name}")
                tar.extract(item, tree, filter="data")
        git("add", "-f", "python/sglang", "LICENSE")
        if (
            git("write-tree", "--prefix=python/sglang/") != PACKAGE_TREE
            or git("hash-object", "LICENSE") != LICENSE_BLOB
        ):
            raise SystemExit(
                "SGLang source or license differs from the pinned public revision"
            )
        for patch in PATCHES:
            git("apply", "--index", "--whitespace=error", patch)
        for file in inputs():
            target = tree / file.relative_to(OVERLAY)
            if target.exists():
                raise FileExistsError(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
        shutil.rmtree(tree / ".git")
        (tree / STAMP).write_text(stamp + patched_digest(tree))
        tree.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, nargs="?", default=ROOT / "runtime/sglang-selfspec"
    )
    parser.add_argument(
        "--archive", type=Path, help="Offline git archive of python/sglang and LICENSE"
    )
    parser.add_argument(
        "--check", action="store_true", help="Check installed overlay without fetching"
    )
    args = parser.parse_args()
    prepare(args.output.absolute(), args.archive, args.check)
    print(f"LLaDA-Live source ready at {args.output} (SGLang {REVISION})")
