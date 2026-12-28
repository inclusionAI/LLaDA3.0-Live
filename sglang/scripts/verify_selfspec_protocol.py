"""Reject a checkpoint without the interaction protocol before opening the UI."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live.selfspec_frontend import SelfSpecFrontend  # noqa: E402

frontend = SelfSpecFrontend()
try:
    print("SELFSPEC_DUPLEX_PROTOCOL_PASS", frontend.warmup(), "chunks")
finally:
    frontend.stop()
