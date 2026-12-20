"""Shared archive locations and provenance. Formal cases require a locked protocol."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from ..fit import ROOT, fingerprint, software
from ..run import save, read
from . import basis, design

HERE = Path(__file__).resolve().parent
DATA = ROOT / "data/bnn/poly_transfer"
RESULTS = ROOT / "results/bnn/poly_transfer"
FIGURES = ROOT / "figures/bnn/poly_transfer"
DEV = (811,812,813)
FRESH = tuple(range(31001,31011))
NS = (100,2000)
STUDIES = ("development", "oracle", "formal")
COMPARISONS = {"N0":(None,None,"natural"),"N2":("P2","B3","natural"),
               "N6":("P3","B3","natural"),"N1":(None,None,"cp"),
               "N3":("P2","B3","cp"),"N4":("P2",None,"function"),"N5":("P2","B3","function"),
               "N7":("P3","B3","cp"),"N8":("P3",None,"function"),"N9":("P3","B3","function")}


def cases(study):
    assert study in STUDIES
    for n in NS:
        for seed in (FRESH if study=="formal" else DEV):
            for shape in (design.SHAPES if study=="formal" else design.SHAPES[:-1]):
                if study=="oracle" and not (shape=="sin_product" or
                                           (n==100 and shape in ("square","product"))):
                    continue
                yield study, shape, seed, n


def folder(study, shape, seed, n):
    return DATA/study/shape/str(seed)/str(n)


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def sources(names):
    paths = [HERE/(name+".py") if "/" not in name else ROOT/name for name in names]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}


@lru_cache(None)
def runtime():
    return software("cuda")


def signature(case, data, names):
    tr = data["train"]
    return dict(case=list(case), train_hash=fingerprint(data["X"][tr],data["y"][tr]),
                fold_seed=case[2]+3000000, runtime=runtime(), sources=sources(names))


def get(path, cfg, calc):
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            old = json.loads(str(f["config"]))
            if old != json.loads(json.dumps(cfg,sort_keys=True)):
                raise RuntimeError(f"Configuration differs: {path}. Keep the old archive separately.")
            return {k:f[k] for k in f.files if k!="config"}
    try:
        out = calc()
        save(path,config=json.dumps(cfg,sort_keys=True),**out)
        return out
    except Exception:
        path.parent.mkdir(parents=True,exist_ok=True)
        (path.parent/f"{path.stem}_error_{time.time_ns()}.txt").write_text(
            traceback.format_exc(),encoding="utf8")
        raise


def dataset(case):
    study, shape, seed, n = case
    if case not in cases(study):
        raise ValueError(case)
    if study == "formal":
        from .protocol import verify_lock
        verify_lock()
    data = design.generate(shape, seed, n)
    data["fold"] = basis.folds(n,seed)
    path = folder(*case)/"data.npz"
    if path.exists():
        old = read(path)
        for k in data:
            np.testing.assert_array_equal(old[k], data[k])
    else:
        save(path,**data)
    return data


def setup():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError("The study protocol requires CUDA")
