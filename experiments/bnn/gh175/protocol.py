"""Frozen inputs and archive contract for the Smooth CPU study."""
from pathlib import Path
from ..msi_bnn.common import now, sha, read, write, ident, encode
from ..depth_tuning.protocol import folder, data_dir
from ..rwf_gating.protocol import FILES, REPLAY, replay_dir
from ..activation600.protocol import replay_valid
from . import SINGLE, SINGLE_REV, SINGLE_COMMIT, RUN, BASE, PRIOR, PRIOR_REV, PRIOR_COMMIT, OLD, OLD_REV, OLD_COMMIT, design as d

ROOT = Path(__file__).resolve().parents[4]


from ..gh425.protocol import random_plan


def source_plan():
    from ..gh425.protocol import source_plan as single_plan
    from ..gh425 import design as previous
    if d.PILOT!=previous.PILOT or d.CONFIRM!=previous.CONFIRM:
        raise ValueError('Unexpected unpaired dataset')
    plan=single_plan()
    del plan['recombined_decisions']
    plan.update(run_id=RUN,head=BASE,single=SINGLE,single_revision=SINGLE_REV,single_commit=SINGLE_COMMIT,
                configs={n:d.config(n) for n in (*d.ALL,*d.PREFIXES)},tasks=d.tasks(),prefixes=d.prefixes(),
                prefix_map=d.PARENT,reconstructed_prefixes=d.MATCH,previous_states=0,
                prefix_updates=46875,endpoint_updates=284375,updates=d.UPDATES,
                pilot=d.pilots(),pilot_prefixes=d.prefixes(True),history_tasks=d.historical(),
                probes={n:d.checkpoints(d.config(n)) for n in d.ALL},fits=175,groups=60,candidates=300,
                decisions=60,history_fits=125,history_decisions=25,new_decisions=35,
                selection='A noisy natural mean 500 joint draws, minimum float64 MSE then r, no tolerances',
                gate_rule='u=V-tau-b for inputs and V-tau for hidden, strict event u>0, amplitude g(u)')
    d.candidates()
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


def files_for(t,failure=False):
    extra={'prefix.pt'} if t['group']=='prefix' else {'branch.pt'}
    return FILES | (extra if not failure else set())


def valid(root,t,rev,strict=True):
    path=folder(root,t)
    try:
        row=read(path/'done.json')
        fail=row['numeric_failure']
        if (row['task']!=t or row['revision']!=rev or row['stage']!=t['cohort']
                or not isinstance(fail,str) or not 0<=row['steps']<=t['endpoint']
                or (not fail and row['steps']!=t['endpoint']) or
                set(row['files']) not in (files_for(t,fail),files_for(t))):
            return False
        if not strict:
            return True
        ds=read(data_dir(root,t)/'data.json')
        if t['group']=='X' and row['prefix_receipt']!=sha(folder(root,d.prefix_for(t))/'done.json'):
            return False
        return (all(row[k]==ds[k] for k in ('data_hash','split_hash'))
                and all(sha(path/k)==v for k,v in row['files'].items()))
    except (OSError,KeyError,ValueError,TypeError):
        return False
