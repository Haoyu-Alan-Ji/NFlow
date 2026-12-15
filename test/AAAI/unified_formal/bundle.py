"""Package the source files needed by the MSI run, preserving their frozen bytes."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import zipfile

from .freeze import PROTOCOL, ROOT, check


def bundle(out):
    frozen = check()
    names = set(frozen["source_sha256"])
    names.add(PROTOCOL.relative_to(ROOT).as_posix())
    sources = {name: (ROOT / name).read_bytes() for name in sorted(names)}
    if b"\r" in sources["test/AAAI/unified_formal/job.sh"]:
        raise ValueError("Slurm shell entry point needs Unix line endings")
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in sources.items()}
    if any(hashes[k] != v for k, v in frozen["source_sha256"].items()):
        raise ValueError("Changed scientific source")
    sources["SHA256SUMS"] = "".join(h+"  "+k+"\n" for k,h in hashes.items()).encode()
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in sources.items():
            z.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(buf.getvalue())
    print(json.dumps(dict(files=len(hashes), bytes=out.stat().st_size,
                          sha256=hashlib.sha256(buf.getvalue()).hexdigest(),
                          protocol_sha256=hashes[PROTOCOL.relative_to(ROOT).as_posix()])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    bundle(p.parse_args().out)
