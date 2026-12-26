"""Build the reproducible allow-listed source snapshot and freeze the paired design."""
import argparse
from pathlib import Path
import subprocess
import tarfile

from ..msi_bnn import common as c
from . import selection as sel


def design():
    seeds = list(range(842201, 842206))
    units = []
    for seed in seeds:
        for rep in range(1, 5):
            i = len(units)
            units.append(dict(seed=seed, a_seed=90000000+seed, rep=rep, dgp="sine",
                              init_seed=18000000+i, flow_seed=28000000+i,
                              mc_seed=38000000+i*4096, final_seed=48000000+i))
    if set(seeds).intersection(s for group in c.SEEDS.values() for s in group):
        raise ValueError("Historical seed")
    return dict(stages=list(sel.STAGES), grid=sel.GRID, rule=sel.RULE, seeds=seeds,
                units=units, planned_new=[480, 240, 1360], steps=2000, draws=500,
                observations=[200, 500, 1000, 1500, 1750, 2000], include_warmup_end=True,
                validation="noisy A, finite, sd>=1e-4 and SSE<train-mean baseline",
                purpose="sine development only, A chooses repetition, B compares configurations",
                fixed=dict(mc=256, flow=6, roles="rotating", made="boundary", made_layers=2,
                           prior="original", latent=["U","V","tau"], slab="identity",
                           gate="smooth_step", delta=2.25, scale_clip=3., activation="ReLU",
                           likelihood="Gaussian", kl=1, adam="carry", full_batch=True,
                           groups="outgoing", thresholds=["input","hidden"], jitter=.05),
                dgp=dict(source="experiments.bnn.design.generate", shape="sine", p=200, active=10,
                         train=4000, noisy_a=1000, signal_b=1000, noise_var=1, signal_sd=1.5))


def sources():
    packages = {
        "Python/bnn": "flow model metrics train",
        "experiments/bnn": "design fit",
        "experiments/bnn/msi_bnn": "client common engine evaluation conditioners retrieve",
    }
    paths = [Path(p)/f"{n}.py" for p, names in packages.items() for n in names.split()]
    paths.extend(Path("test/bnn").glob("test_finetune*.py"))
    here = Path("experiments/bnn/finetune")
    for pat in ("*.py", "*.sh", "*.cmd", "*.ps1"):
        paths.extend(here.glob(pat))
    for p in [*packages, "Python", "experiments", "test", "test/bnn"]:
        init = Path(p)/"__init__.py"
        if init.is_file():
            paths.append(init)
    return sorted(set(paths))


def freeze(root):
    root.mkdir(parents=True, exist_ok=True)
    c.write(root/"protocol.json", design(), immutable=True)
    paths = sources()
    hashes = {p.as_posix():c.sha(p) for p in paths}
    version = dict(head=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                   sources=hashes, revision=c.ident(hashes), frozen=c.now(),
                   protocol_sha256=c.sha(root/"protocol.json"), run=root.name)
    c.write(root/"source.json", version)
    with tarfile.open(root/"source.tar.gz", "w:gz") as tar:
        for p in paths:
            tar.add(p, "src/"+p.as_posix(), recursive=False)
        for name in ("source.json", "protocol.json"):
            tar.add(root/name, name)
    print(version["head"], version["revision"], len(paths), (root/"source.tar.gz").stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    freeze(parser.parse_args().root)
