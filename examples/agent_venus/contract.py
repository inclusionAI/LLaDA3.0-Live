"""Fetch only the public Agent-Venus prompt and schemas. Never import remote code."""

import base64
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

REV = "d7ea1fa7e4b6bb62796eea1857d590e5d517fa60"
FILES = {
    "system.txt": ("156666d265020d391bf3ee2221e6ab2aaa7de696",
                   "1f3fe5fffc80cbd9555b3d1ab63a7f2463aa5587c6b1e154d0983fb4d46e4f50"),
    "tools.json": ("ab9f37137174319db7daace93135e8941378b8a0",
                   "4896452186e7d89d842e9f2eb79d3a86b367b55d1db29b645dc1e89194c57280"),
}


def get_contract(checkout=None):
    if checkout:
        return Path(checkout).expanduser()
    root = Path.home() / "Library/Caches/LiveVenus" / REV
    folder = root / "codebook/osworld-verified"
    folder.mkdir(parents=True, exist_ok=True)
    for name, (blob, digest) in FILES.items():
        path = folder / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        print("Fetching public Agent-Venus", name, flush=True)
        locations = [f"https://raw.githubusercontent.com/inclusionAI/Agent-Venus/{REV}/codebook/osworld-verified/{name}",
                     f"https://api.github.com/repos/inclusionAI/Agent-Venus/git/blobs/{blob}"]
        for url in locations:
            try:
                with urlopen(url, timeout=12) as response:
                    data = response.read(65536)
                if "api.github.com" in url:
                    data = base64.b64decode(json.loads(data)["content"])
                if hashlib.sha256(data).hexdigest() == digest:
                    path.write_bytes(data)
                    break
            except (OSError, KeyError, ValueError):
                continue
        else:
            raise RuntimeError(f"Cannot fetch {name}. Set VENUS_REPO to your Agent-Venus checkout.")
    return root


def load_contract(repo):
    path = repo / "codebook" / "osworld-verified"
    template = (path / "system.txt").read_text(encoding="utf-8")
    tools = json.loads((path / "tools.json").read_text(encoding="utf-8"))
    names = {tool["function"]["name"] for tool in tools}
    if len(tools) != 19 or len(names) != 19 or not {"Click", "Type", "Finished"} <= names:
        raise ValueError("Expected the Agent-Venus desktop tool set")
    template = template.replace(" The password of the computer is {sudo_password}.", "")
    prefix, marker, task = template.partition("### User Task")
    if not marker or "{sudo_password}" in template or "{user_task}" not in task:
        raise ValueError("Check the Agent-Venus system template version")
    # Adapt Linux shortcut examples before inserting any user text.
    return prefix.replace("(ctrl+", "(cmd+"), marker + task, tools
