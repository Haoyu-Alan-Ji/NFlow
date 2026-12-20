"""Write the finite formal design once, after development; verify it before data generation."""
import argparse
from functools import lru_cache
import json

from . import common as c, predictors, run, starts, estimate, evaluate, paired
from ..fit import key

LOCK = c.HERE / "protocol.json"


def streams():
    # The two sample sizes and all shapes are intentionally paired within a data seed.
    numbers = []
    for seed in c.FRESH+c.DEV:
        cfg = starts.settings(seed,"cuda")
        numbers.extend([seed+i for i in (0,10000,20000,30000,710000,720000,3000000)])
        numbers.extend(starts.streams(seed).values())
        numbers.extend(cfg[k] for k in ("fit_seed","train_seed","diagnostic_seed","jitter_seed"))
        numbers.append(cfg["model"]["flow_seed"])
        for i in range(6):
            for candidate in estimate.CANDIDATES[1:]:
                s = estimate.polyseed(seed,i,candidate)
                numbers.extend((s,s+estimate.dss.SETTINGS["posterior_seed_offset"]))
    numbers.extend([base+i for base in (evaluate.DEV_SEED,evaluate.FORMAL_SEED)
                    for i in range(evaluate.R)])
    numbers.append(paired.BOOT_SEED)
    if len(set(numbers)) != len(numbers):
        raise ValueError("Seed collision")
    return len(numbers)


def settings():
    names = set(run.SOURCES+run.EVALUATION+predictors.SOURCES+("protocol","paired","formal",
                "Python/bnn/model.py","Python/bnn/metrics.py","Python/bnn/flow.py",
                "Python/bnn/train.py","experiments/bnn/fit.py","experiments/bnn/design.py",
                "experiments/bnn/homogeneous/training.py","experiments/bnn/run.py",
                "test/AAAI/unified_formal/protocol.json"))
    net = starts.settings(0,"cuda")
    return json.loads(json.dumps(dict(
        baseline="6dfe4aa18bd8d40387e1c265a5fba593708fc458",
        version=1, sources_sha256_lf=c.sources(sorted(names)),
        formal_seeds=c.FRESH, dev_only=c.DEV, distinct_streams=streams(),
        data=dict(shapes=c.design.SHAPES, mixed=c.design.MIXED, n=c.NS, p=20, signal_variance=2.25,
                  input="iid Uniform(-2.5,2.5)", components="disjoint population standardized, equal energy",
                  noise="independent N(0,1)", first_test=25, first_train=100, appended_train=1900,
                  seed_offsets=dict(X=0,columns=10000,noise=20000,split=30000,more_X=710000,more_noise=720000)),
        validation=dict(folds=5,seed_offset=3000000,folds_rule="permuted row positions mod 5",
                        candidates=estimate.CANDIDATES, maximum_degree=6, path=estimate.PATH,
                        dictionary="normalized Legendre main and all positive bidegrees within total degree",
                        preprocessing="fold-only mean and ddof=0 SD; center y; free intercept",
                        score="pooled noisy OOF MSE; refit chosen path on full training set",
                        tolerance=estimate.TOL, ties="intercept, low D, cold 6, expanded 6; larger penalty",
                        failure="stop and retain error; retry same row and settings; retain all finite fits"),
        estimators=dict(P1=dict(mse_ridge=estimate.RHO.tolist(),solver="smaller primal/dual eigensystem"),
                        P2=dict(**estimate.vem.SETTINGS,em_interval=24,final_e=10,pi_initial=.1,clip=50.,
                                expansion="carry old theta, pi and slab variance; new columns as in cold start"),
                        P3=dict(**estimate.dss.SETTINGS,donor="fold- and stage-matched P2",
                                seed="4000000+100*seed+10*fold+candidate_index, full fold=5")),
        bnn=dict(**{k:net[k] for k in ("train","model","optimizer","slab","prior")},
                 widths=net["layout"]["widths"],r=net["layout"]["r"],M50=.5,
                 seeds="model.flow_seed is offset; fit +100020, jitter +199193, train +300000, eval +400000"),
        starts=dict(rule="B2 only for both estimators; zero varying coefficients => M50 and ordinary CP",
                    offsets=starts.streams(0), groups=starts.GROUPS, nodes=starts.NODES, knots=starts.KNOTS,
                    directions="signed axes; 12 nonaxis multiples of pi/8 per pair",
                    structure_scope="B1/B3, development and Oracle only",structure_X=starts.OMP_ROWS,readout=starts.READ_DRAWS,ridge=starts.RIDGE,
                    route="first W=1.5d,b=-1.125k; second W=2 diagonal,b=0",
                    function_steps=starts.UPDATES, fresh_X=starts.BATCH, mean_draws=starts.BASES,
                    bases="fixed scrambled Sobol normals, threshold first",adam=starts.LR,check=starts.CHECK_ROWS),
        cp=dict(auxiliary="fresh iid X each step, n/256 weights, sigma2=1, unit output residual",
                lam="1 through 20, (40-s)/20 until 40, then 0", t="0 through 40, (s-40)/80 until 120, then 1",
                early_draws=run.training.STEPS),
        matrix=run.formal.COMPARISONS, comparison=dict(primary=paired.CORE,secondary=paired.CP,timed=paired.TIME,
                timed_seeds=c.FRESH[:3],budget="N2 and N6 independent fit incl. CV, refit, starts and train; no scoring",
                bootstrap=[paired.BOOT_SEED,paired.REPEATS],unit="paired data seed; pooled within seed first"),
        evaluation=dict(primary="1 - population MSE / 2.25 at natural step 1000",
                        sobol_base=evaluate.FORMAL_SEED,groups=evaluate.R,points=evaluate.POINTS,
                        projection="intercept + 20 mains and true-pair terms through degree 10; cross-scramble squares",
                        inclusion="PIP strictly greater than .5; no ridge PIP")
    )))


@lru_cache(1)
def verify_lock():
    current = settings()
    if not LOCK.is_file() or json.loads(LOCK.read_text(encoding="utf8")) != current:
        raise RuntimeError("Formal methods or source do not match protocol.json")
    return key(current)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    if p.parse_args().freeze and not LOCK.exists():
        for study in ("development","oracle"):
            for case in c.cases(study):
                for name in [*predictors.names(study),*run.comparisons(case)]:
                    if not (c.folder(*case)/"scores"/(name+".npz")).exists():
                        raise RuntimeError(f"Missing development result {case} {name}")
        if (c.DATA/"formal").exists():
            raise RuntimeError("Refusing to lock after generation")
        with LOCK.open("x",encoding="utf8",newline="\n") as f:
            json.dump(settings(),f,ensure_ascii=False,sort_keys=True,indent=2)
            f.write("\n")
    print("Formal protocol SHA-256",verify_lock())
