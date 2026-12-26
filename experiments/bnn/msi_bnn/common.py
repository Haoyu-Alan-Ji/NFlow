"""Frozen paired units, daily run I/O and calibration; no dependency on the home checkout."""
import datetime as dt
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

STAGES = ("s1", "s2", "s3", "s4", "confirm", "transfer")
SIZES = dict(zip(STAGES, (64, 384, 288, 384, 160, 160)))
SEEDS = {"dev": list(range(730101, 730109)), "confirm": list(range(730201, 730221)),
         "transfer": list(range(730301, 730321))}
STEPS, DRAWS = 2000, 500


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False,
                       separators=(",", ":"))+"\n").encode("utf-8")


def ident(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write(path, obj, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = encode(obj)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    tmp = Path(f.name)
    if immutable:
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"Frozen content changed: {path}")
        finally:
            tmp.unlink(missing_ok=True)
    else:
        tmp.replace(path)


def units():
    result = {}
    index = 0
    for cohort, seeds in SEEDS.items():
        result[cohort] = []
        for s in seeds:
            for rep in (1, 2):
                index += 1
                result[cohort].append(dict(seed=s, a_seed=90000000+s, rep=rep,
                      dgp="product" if cohort == "transfer" else "sine",
                      init_seed=11000000+index, flow_seed=22000000+index,
                      mc_seed=33000000+4096*index, final_seed=44000000+index))
    return result


def calibrate():
    from scipy.integrate import quad
    from scipy.optimize import brentq
    from scipy.special import expit, erfc
    def pdf(x):
        return math.exp(-x*x/4)/(2*math.sqrt(math.pi))
    def integrate(f, end):
        return quad(lambda x: pdf(x)*f(x)**2, 0, end, epsabs=2.e-13, epsrel=2.e-13)
    a, ea = integrate(lambda x: x*x/(1+x*x), math.inf)
    b, eb = integrate(lambda x: 2*x/(1+x*x)**2, math.inf)
    def smooth(w):
        def z(x):
            return w/(w-x)-w/x
        def d(x):
            return expit(z(x))*expit(-z(x))*w*((w-x)**-2+x**-2)
        v, ev = integrate(lambda x: expit(z(x)), w)
        grad, eg = integrate(d, w)
        return float(v+0.5*erfc(w/2)), grad, ev, eg
    def rel(w):
        v, g, _, _ = smooth(w)
        return v/a-1, g/b-1
    w1, w2 = (brentq(lambda w: rel(w)[k], 1., 5., xtol=2e-13) for k in range(2))
    w = brentq(lambda u: sum(rel(u)), w1, w2, xtol=2e-13)
    assert abs(a-.14756381)<1e-7 and abs(b-.09045409)<1e-7
    assert [round(x, 5) for x in (w1,w2,w)] == [2.56467,2.96113,2.78642]
    return dict(requ=[a,b], error_bounds_estimated=[ea,eb], match_a=w1, match_b=w2, minimax=w,
                smooth_at_minimax=smooth(w), relative_errors=rel(w),
                adam_300_at_400=(.999**100-.999**400)/(1-.999**400))


def design_record():
    from .selection import RULE, ANCHOR, WIDTHS, NETWORKS, ORIGINAL
    return dict(version="msi-bnn-v1", units=units(), anchor=ANCHOR, baseline=ORIGINAL,
                widths=WIDTHS, networks=NETWORKS, rule=RULE, calibration=calibrate(), capacity=SIZES,
                outcomes="Independent noisy A (n=1000) only: finite, sd>=1e-4 and beats train mean SSE. "
                "B signal uses ddof=0 including negative scores. All 2 repeats retained.",
                training=dict(steps=STEPS,readout=DRAWS,latent_dim=4703,layout=[200,20,20,1],
                lr=.0003,beta=[.9,.999],eps=1e-8,sigma2=1.,kl=1.,slab="identity",prior="iid N(0,1)",
                scale_clamp=[-5.,2.],init_sd=.5,slab_sd_ratio=.1,slab_bias_sd=.02,jitter=.05,
                iaf_layers=6,role_order="cyclic3",made=[128,128],dtype="float32",tf32=False,
                all_on="likelihood only", mc_pairing="per-update 256 prefix",native_steps=True),
                g90="linear empirical 90th percentile over finite pre-clip natural-step norms of completed anchor fits (all A outcomes)",
                transfer="s4 lock only; original product center and scale also applied to A",
                retry_limit=2)
