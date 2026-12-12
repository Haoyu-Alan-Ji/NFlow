"""Portable subset used by the unmodified local stagewise fit adapters."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys

SNAP=Path(os.environ["NF10_SNAPSHOT"]).resolve()

def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write(path, obj):
    path=Path(path)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
