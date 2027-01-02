"""Frozen inputs and archive contract for the Smooth CPU study."""
from pathlib import Path
from ..msi_bnn.common import now, sha, read, write, ident, encode
from ..depth_tuning.protocol import folder, data_dir
from ..rwf_gating.protocol import FILES, REPLAY, replay_dir
from ..rwf_gating.protocol import valid
from . import RUN, BASE, PRIOR, PRIOR_REV, PRIOR_COMMIT, design as d

ROOT=Path(__file__).resolve().parents[4]


def random_plan():
    from ..multistart550.datasets import seed_map
    from ..depth_tuning.models import streams
    from ..gh103.latent import extra_seeds
    seeds=(*d.CONFIRM,d.PILOT)
    ids=[s+r for s in seeds for r in range(1 if s==d.PILOT else 10)]
    return dict(data={str(s):seed_map(s) for s in seeds},replacement={str(s):3700000000+s for s in seeds},
                models={f'{p}/{u}':streams(u,p) for p in (200,1000) for u in ids},
                extra={str(u):extra_seeds(u) for u in ids})


def source_plan():
    from ..gh500.protocol import source_plan as old_plan
    plan=old_plan()
    plan.update(run_id=RUN,head=BASE,prior=PRIOR,prior_commit=PRIOR_COMMIT,prior_revision=PRIOR_REV,
                configs={n:d.config(n) for n in d.ALL},tasks=d.tasks(),pilot=d.pilots(),history_tasks=d.historical(),
                streams=random_plan(),dgp=d.SCENARIOS,omega=[1,2,3],p=[200,1000],variance='see calibration.json',
                gates='force all 1-225, force X 226-375, natural 376-2000. X cutoff 0.05, hidden cutoff 0.',
                predictive_activations=dict(S='silu'),updates=d.UPDATES,probes={n:d.checkpoints(d.config(n)) for n in d.ALL},
                interactions={n:d.diff(d.config(n)) for n in d.ALL},fits=175,new_fits=175,history_fits=25,
                candidates=200,groups=20,history_groups=5,decisions=100,subsets=5040,subset_decisions=10080,
                history_decisions=5,new_decisions=95,policy='min noisy A MSE then r. Nested 5, all 10, all 252 subsets per pool',
                selection='Ten starts: first non-all-hidden within 1.10 times best valid A MSE, otherwise best. Also plain and strict majority controls.')
    return plan


def verify(root=ROOT):
    meta=read(root/'source.json')
    if root.name!=RUN or meta['run_id']!=RUN or ident(meta['sources'])!=meta['revision'] or meta['head']!=BASE:
        raise ValueError('Wrong source snapshot')
    for base,files in ((root/'src',meta['sources']),(root,meta['artifacts'])):
        for k,v in files.items():
            if sha(base/k)!=v:
                raise ValueError('Frozen file changed '+k)
    return meta


def replay_valid(root,t,rev,strict=True):
    path=replay_dir(root,t)
    try:
        r=read(path/'done.json')
        if (t['scenario']!=d.SCENARIOS[t['name']][0] or r['task']!=t or r['revision']!=rev or set(r['files'])!=REPLAY
                or r['activation']!=t['activation']):
            return False
        return not strict or (r['fit_sha']==sha(folder(root,t)/'done.json')
                and r['lock_sha']==sha(root/'decisions/frozen.json')
                and all(sha(path/k)==v for k,v in r['files'].items()))
    except (OSError,KeyError,ValueError,TypeError):
        return False
