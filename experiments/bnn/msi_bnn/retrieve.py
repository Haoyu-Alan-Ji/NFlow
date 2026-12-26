"""Check both the archive and all member hashes, extracting only verified ordinary files."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import tarfile


def digest(f):
    h=hashlib.sha256()
    for piece in iter(lambda:f.read(2**20),b""):
        h.update(piece)
    return h.hexdigest()


def verify(root):
    receipt=json.loads((root/"complete.json").read_text(encoding="utf8"))
    if receipt.get("ok") is not True or not {"report.md","summary.csv","runs.csv","memory.md","merge.md"}<=set(receipt["files"]):
        raise ValueError("Missing required final outputs")
    path=root/"compact.tar.gz"
    with path.open("rb") as f:
        if digest(f)!=receipt["sha256"]:
            raise ValueError("Incorrect archive digest")
    names=set()
    with tarfile.open(path,mode="r:gz") as z:
        for info in z:
            if info.isdir():
                continue
            p=PurePosixPath(info.name)
            if not info.isfile() or not p.parts or p.parts[0]!="compact" or ".." in p.parts or ":" in info.name or "\\" in info.name:
                raise ValueError("Invalid entry")
            rel=p.relative_to("compact").as_posix()
            if rel in names or rel not in receipt["files"]:
                raise ValueError("Unregistered archive member")
            names.add(rel)
            target=root/p
            target.resolve().relative_to((root/"compact").resolve())
            target.parent.mkdir(parents=True,exist_ok=True)
            with z.extractfile(info) as f:
                payload=f.read()
            if hashlib.sha256(payload).hexdigest()!=receipt["files"][rel]:
                raise ValueError("Changed member: "+rel)
            if target.exists() and target.read_bytes()!=payload:
                raise FileExistsError("Keep local changes: "+str(target))
            if not target.exists():
                target.write_bytes(payload)
    if names!=set(receipt["files"]):
        raise ValueError("Missing member")
    print("Verified",len(names),"files and",receipt["unique"],"unique fits")
    print(root/"compact"/"report.md")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    verify(p.parse_args().path)
