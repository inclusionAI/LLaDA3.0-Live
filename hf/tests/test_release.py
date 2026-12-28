"""Offline checks for release boundaries, using temporary fixtures."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_release import (
    check_text,
    files,
    verify_source,
)


class ReleaseTests(unittest.TestCase):
    def test_source_rejects_local_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in (".env", "model.safetensors", "recording.wav", "key.pem"):
                path = root / name
                path.touch()
                with self.assertRaisesRegex(ValueError, "Unexpected source file"):
                    verify_source(root)
                path.unlink()

    def test_symbolic_link(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "link").symlink_to(root)
            with self.assertRaises(ValueError):
                list(files(root))

    def test_private_metadata(self):
        for text in (
            "/" + "home/user/checkpoint",
            "sk-" + "x" * 32,
            "unexpected\0binary",
        ):
            with self.assertRaises(ValueError):
                check_text(text, "metadata")


if __name__ == "__main__":
    unittest.main()
