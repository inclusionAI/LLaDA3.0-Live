"""Ensure that the model and all tools use only declared runtime dependencies."""

import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class StandaloneTests(unittest.TestCase):
    def test_independent_runtime(self):
        def deps(file):
            return {
                line.split("==")[0].replace("-", "_")
                for line in (ROOT / file).read_text().splitlines()
                if line and not line.startswith("#")
            }

        thinker = deps("requirements-hf.txt")
        talker = deps("requirements-tts.txt") | {"torch"}
        mlx = deps("requirements-mlx.txt")
        self.assertFalse(
            {"sglang", "sglang_omni", "tensorrt", "onnx"} & (thinker | talker | mlx)
        )
        packages = ("llada_live_thinker", "llada_live_tts", "llada_live_mlx")
        for directory in (".", "scripts", "benchmarks", *packages):
            allowed = sys.stdlib_module_names | {
                "llada_live_tts": talker,
                "llada_live_mlx": mlx | {"llada_live_thinker", "llada_live_tts"},
            }.get(directory, thinker)
            if directory in (".", "benchmarks"):
                allowed = allowed | {"hf_duplex", "llada_live_thinker"}
            if directory == ".":
                allowed = allowed | {"llada_live_tts", "llada_live_mlx", "mlx", "scripts", "web"}
            for path in (ROOT / directory).glob("*.py"):
                for node in ast.walk(ast.parse(path.read_text())):
                    if isinstance(node, ast.ImportFrom):
                        if node.level:
                            self.assertEqual(node.level, 1)
                            self.assertIn(directory, packages)
                            self.assertTrue(
                                (path.parent / (node.module + ".py")).is_file()
                            )
                            continue
                        names = [node.module]
                    elif isinstance(node, ast.Import):
                        names = [item.name for item in node.names]
                    else:
                        continue
                    for name in names:
                        self.assertIn(
                            name.partition(".")[0],
                            allowed,
                            f"{path.name}:{node.lineno}",
                        )


if __name__ == "__main__":
    unittest.main()
