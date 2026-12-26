"""Freeze the real source, including untracked modules, without exporting the whole worktree."""
import argparse
from io import BytesIO
import os
from pathlib import Path
import re
import subprocess
import tarfile

from .common import design_record, write, read, ident, sha, SEEDS, now, encode

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = Path(__file__).resolve().parent


def history():
    # Match the planned seed identifiers, including seeds used as directory names.
    wanted=set(sum(SEEDS.values(), []))
    assert not wanted.intersection(list(range(561,581))+list(range(42101,42109)))
    hits=set()
    seen=set()
    inspected=0
    sizes={}
    for tree in ("results/bnn","data/bnn","experiments/bnn","test/bnn","codex"):
        sizes[tree]=0
        for p in (ROOT/tree).rglob("*"):
            if any(n in p.parts for n in ("msi_bnn","__pycache__")) or not p.is_file():
                continue
            if p.name.startswith("test_msi_"):
                continue
            sizes[tree]+=1
            text=p.relative_to(ROOT).as_posix()
            if p.suffix.lower() in (".csv",".md",".txt",".json",".py",".yaml",".tsv") and p.stat().st_size<=30_000_000:
                inspected+=1
                text+="\n"+p.read_text(encoding="utf8",errors="replace")
            if "730" in text:
                for m in re.finditer(r"(?<![\d.])730[123]\d{2}(?!\d)",text):
                    if int(m[0]) in wanted:
                        hits.add(p.relative_to(ROOT).as_posix()+":"+m[0])
    if hits:
        raise ValueError(sorted(hits))
    return dict(scanned=sizes,text_files=inspected,overlap=sorted(hits),
                scope="local path identifiers and text outputs <=30MB, scripts and research notes")


def freeze(out):
    out.mkdir(parents=True,exist_ok=True)
    f=out/"protocol.json"
    spec=design_record()
    if f.is_file():
        if ident(read(f)["design"])!=ident(spec):
            raise RuntimeError("Changed frozen protocol")
        return
    write(f,dict(frozen_at=now(),design=spec,history=history()),True)


def archive(out):
    freeze(out)
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=ROOT).decode("utf8").strip()
    assert git("branch","--show-current")=="main"
    files=[ROOT/f for f in ["Python/__init__.py","Python/bnn/__init__.py","experiments/__init__.py",
        "experiments/bnn/__init__.py","test/__init__.py","test/bnn/__init__.py"] if (ROOT/f).exists()]
    files.extend(ROOT/"Python/bnn"/(k+".py") for k in ("model","train","metrics","flow"))
    files.extend(ROOT/"experiments/bnn"/(k+".py") for k in ("design","fit"))
    files.extend(PACKAGE.glob("*.py"))
    files.extend(PACKAGE.glob("*.sh"))
    files.extend((ROOT/"test/bnn").glob("test_msi_*.py"))
    payload={p.relative_to(ROOT).as_posix():p.read_bytes() for p in sorted(files)}
    assert not any(b"\r" in d for k,d in payload.items() if k.endswith(".sh"))
    import hashlib
    hashes={n:hashlib.sha256(v).hexdigest() for n,v in payload.items()}
    version=dict(head=git("rev-parse","HEAD"),revision=ident(hashes),sources=hashes,
                 status=git("-c","core.quotepath=false","status","--porcelain","-uall","--",*payload.keys()).splitlines(),
                 protocol_sha256=sha(out/"protocol.json"))
    write(out/"source.json",version)
    with tarfile.open(out/"source.tar.gz","w:gz") as tf:
        for n,content in [("src/"+n,v) for n,v in payload.items()]+[
                ("source.json",encode(version)),("protocol.json",(out/"protocol.json").read_bytes())]:
            p=tarfile.TarInfo(n)
            p.size=len(content)
            p.mode=0o700 if n.endswith(".sh") else 0o600
            tf.addfile(p,BytesIO(content))
    print(len(files),"files",version["revision"],sha(out/"source.tar.gz"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--seeds-only",action="store_true")
    args=parser.parse_args()
    (freeze if args.seeds_only else archive)(args.out)
    print("Frozen",read(args.out/"protocol.json")["history"])
