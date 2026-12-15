"""Check the frozen ten-seed protocol and its source files without running a fit."""
import argparse
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE / "protocol.json"
# Pin every setting, shared rule and required source path. The source digests
# themselves are verified below, avoiding a circular hash of this checker.
CONFIG_SHA256 = "177ec3b31c22d190107daef06fca5e5ec462ae5f81b2ec657328b57fd901b212"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    protocol = read(PROTOCOL)
    sources = protocol["source_sha256"]
    config = {**protocol, "source_sha256": sorted(sources)}
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(encoded).hexdigest() != CONFIG_SHA256:
        raise ValueError("The frozen protocol or its list of source files has changed")
    for name, expected in sources.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen source differs: {name}")
    return protocol


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="Check the existing file (default, read-only)")
    cli.parse_args()
    frozen = check()
    print(f"Validated {len(frozen['settings'])} settings, {len(frozen['methods'])} methods, "
          f"{len(frozen['formal_seeds'])} seeds and {len(frozen['source_sha256'])} source files. "
          f"Protocol SHA-256 {digest(PROTOCOL)}")
