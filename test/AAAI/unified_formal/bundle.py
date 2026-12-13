"""Package the source files needed by the MSI run, preserving their frozen bytes."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import zipfile

from .freeze import PROTOCOL, ROOT, build, read


def bundle(out):
    frozen = read(PROTOCOL)
    if frozen != build():
        raise ValueError("VI protocol does not match its sources")
    names = set(frozen["source_sha256"])
    # The canonical scorer imports the coupled framework and MFVB via ratflow.runner.
    names.update("Python/" + name + ".py" for name in
                 ("__init__", "framework", "utils", "artifact", "checkpoint_rule", "config", "model", "simfun"))
    names.update(["Python/ratflow/mfvb.py", "Python/ratflow/__init__.py", "R/mh_time_projection.R",
                  "test/AAAI/historical_mh/run_mh_hard_dss.R"])
    stage = "test/AAAI/unified_formal/"
    names.update(stage + name for name in ("cases.py", "freeze.py", "protocol.json", "vi.py", "score.py",
                  "mh.py", "summarize.py", "submit.py", "bundle.py", "job.sh"))
    sources = {name: (ROOT / name).read_bytes() for name in sorted(names)}
    if b"\r" in sources[stage+"job.sh"]:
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
                          protocol_sha256=hashes[stage+"protocol.json"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    bundle(p.parse_args().out)
