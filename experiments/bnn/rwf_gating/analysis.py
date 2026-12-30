"""Post-lock scoring and compact diagnostics. All truth-dependent calculations live here."""
import csv
import gzip
import hashlib
import io
import json
import math
from contextlib import ExitStack
import numpy as np

from ..depth_tuning.stats import finite, pick
from ..u_init import analysis as previous
from ..u_init.stats import FIT, PAIRS
from . import CPU, design as d, stats
from .diagnostics import READOUTS, ROW_FIELDS
from .protocol import RUN, folder, data_dir, read, replay_dir, replay_valid, sha

INDEX=(*FIT,'name')
POINT=(*INDEX,'step','draws','readout')


def replacements(seed,n):
    return np.random.default_rng(3_700_000_000+seed).uniform(-2.5,2.5,(n,6)).astype(np.float32)


def difference(corners):
    x,i,j,ij=np.moveaxis(np.asarray(corners,dtype=np.float64),-2,0)
    return x-i-j+ij


def interaction_score(truth,pred):
    # Use identical contiguous reductions for the target and the error. A zero
    # difference prediction then scores exactly zero even on a strided column.
    truth=np.ascontiguousarray(truth,np.float64)
    den=float(truth@truth)
    err=np.ascontiguousarray(truth-np.asarray(pred,np.float64))
    sse=float(err@err)
    return dict(den=den,sse=sse if finite(sse) else None,
                r2_int=1-sse/den if den>0 and finite(sse) else None,
                reason='zero_denominator' if den==0 else 'invalid_prediction' if not finite(sse) else '')


def tail_terms(x,cal):
    u=x[:,4:10].astype(np.float64)
    return cal['scale']*np.sin(cal['omega']*(u[:,::2]+u[:,1::2]))


def truth_diff(x,xp,cal):
    a,b=x[:,4:10:2].astype(float),x[:,5:10:2].astype(float)
    c,e=xp[:,::2].astype(float),xp[:,1::2].astype(float)
    # Other terms cancel exactly since every tail variable occurs in just one sine.
    terms=np.stack([(cal['scale']*np.sin(cal['omega']*t)).T for t in (a+b,c+b,a+e,c+e)],axis=1)
    return difference(terms)


def prediction(b,pred,h):
    if not np.isfinite(pred).all():
        return dict(r2=None,c_h=None,r2_minus_c_h=None)
    obs=previous.projection(dict(b=b,pred_b=pred,components=h))
    err=b-pred
    obs['r2']=1-float(err@err)/obs['b_total_ss']
    obs['r2_minus_c_h']=obs['r2']-obs['c_h']
    for label,column in zip(PAIRS,h.T,strict=True):
        x=column-column.mean()
        ss=float(x@x)
        obs['beta_'+label]=float(x@pred)/ss if ss else None
        obs['gain_'+label]=float((x@b)**2-(x@err)**2)/(ss*obs['b_total_ss']) if ss else None
    return obs


def structure(gates,amps,cfg):
    """Each readout changes amplitudes only. PIP and paths always use natural events."""
    widths=[cfg['p'],*cfg['hidden']]
    if (gates.shape!=amps.shape or gates.dtype!=np.bool_ or gates.shape[1]!=sum(widths)
            or not np.isfinite(amps).all() or amps.min()<0 or amps.max()>1):
        raise ValueError('Invalid joint gate samples')
    cuts=np.cumsum(widths)[:-1]
    groups=np.split(gates,cuts,axis=1)
    k=np.array([g.sum(1) for g in groups])
    out=dict(path_rate=float((k>0).all(0).mean()),hidden_paths=float(k[1:].prod(0).mean()),
             hidden_density=float(k[1:].prod(0).mean()/math.prod(widths[1:])),
             path_density=float(k.prod(0).mean()/math.prod(widths)),gate_mean=float(amps.mean()))
    for name,g,a in zip(('x','h1','h2','h3'),groups,np.split(amps,cuts,axis=1)):
        out[name+'_pip_count']=int((g.mean(0)>.5).sum())
        out[name+'_amp']=float(a.mean())
    return {**out,**previous.tail_events(gates,amps)}


def _check_variance(v):
    if (not np.isfinite(v).all() or np.min(v)<0
            or not np.allclose(v[...,0]+v[...,1],v[...,2],rtol=1e-7,atol=1e-9)):
        raise ValueError('Joint preactivation variance mismatch')


def _response(y,pred):
    y=y.astype(np.float64)
    e=y-pred
    return float(e@e/len(y)),1-float(e@e)/float(np.square(y-y.mean()).sum())


def _scored(t,row,checks,a,b,h,train):
    cfg=t['config']
    inputs=dict(row,**t,**{k:a.get(k) for k in ('pred_b','gates','amplitudes')},
                b=b,components=h,diagnostics=checks,run_id=RUN)
    run=previous.score(inputs)
    prefix=cfg['rwf'] if cfg['p']==200 else run['hidden']
    run.update(rwf=cfg['rwf'],gate=cfg['gate'],name=prefix+'-'+cfg['gate'],
               t_x=cfg['t_x'],t_h=cfg['t_h'],warmup=cfg['warmup'],r2_int=None,
               clip_count=row['clip_count'],clip_rate=row['clip_count']/max(row['steps'],1))
    if run['structure_valid']:
        train_mse,train_r2=_response(train,a['pred_train'])
        gap=run['mse_a']-train_mse if finite(run['mse_a']) else None
        if not np.allclose([row['final_train_r2'],row['final_train_mse']],[train_r2,train_mse],atol=1e-6,rtol=1e-5):
            raise ValueError('Final training readout mismatch')
        run.update(end_train_r2=train_r2,end_train_mse=train_mse,end_a_r2=row['a_r2'],
                   end_a_mse=run['mse_a'],end_gap=gap)
        run['all_input_gap']=(run['all_inputs'] and not run['corrected'] and
                              train_r2>0 and finite(row['a_r2']) and row['a_r2']<=0)
        run['failure_type']=previous._stratum(run)
        dims=structure(a['gates'],a['amplitudes'],cfg)
        if dims['path_rate']!=run['path_rate'] or dims['hidden_paths']!=run['path_mean']:
            raise ValueError('Path mismatch')
        run.update(path_density=dims['path_density'],hidden_density=dims['hidden_density'])
    return run


def _one(root,t,aval,rev,cal,raw,pilot):
    dst=folder(root,t)
    cfg=t['config']
    f=read(dst/'done.json')
    audit=read(dst/'audit.json')
    checks=json.loads(gzip.decompress((dst/'probes.json.gz').read_bytes()))
    with np.load(dst/'arrays.npz',allow_pickle=False) as z:
        a={k:z[k] for k in z.files}
    b,x,y=raw
    h=tail_terms(x,cal)
    replay={}
    diff=None
    corners={}
    if cfg['p']==200:
        if not replay_valid(root,t,rev):
            raise ValueError('Unverified interaction replay '+d.key(t))
        dest=replay_dir(root,t)
        replay=read(dest/'done.json')
        if CPU and any(replay[k]!=f[k] for k in ('device','cpu_threads','mkl_cbwr')):
            raise ValueError('Inconsistent CPU replay '+d.key(t))
        xp=replacements(t['data_seed'],len(x))
        if hashlib.sha256(xp.tobytes()).hexdigest()!=replay['replacement_sha']:
            raise ValueError('Interaction replacement stream drift')
        diff=truth_diff(x,xp,cal)
        with np.load(dest/'corners.npz',allow_pickle=False) as z:
            corners={int(k):z[k] for k in z.files}
        steps=set(d.PILOT_DIFF if pilot else d.DIFF)&{c['step'] for c in checks}
        if f['numeric_failure']:
            steps.discard(t['endpoint'])
        if set(corners)!=steps or any(v.shape!=(3,3,4,len(b)) for v in corners.values()):
            raise ValueError('Four-corner coverage mismatch')
    row=dict(f,**aval)
    row.update(audit=audit,replay_s=replay.get('replay_s',0.),replay_steps=len(corners))
    run=_scored(t,row,checks,a,b,h,y)
    return run,a,checks,corners,diff,h,f,replay,audit


def _emitters(stack,out):
    """Stream node tables so memory use does not grow with the number of features."""
    counts={}
    def new(name,fields):
        raw=stack.enter_context((out/name).open('wb'))
        stream=stack.enter_context(io.TextIOWrapper(
            gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=4)
            if name.endswith('.gz') else raw,encoding='utf8',newline=''))
        w=csv.writer(stream,lineterminator='\n')
        w.writerow(fields)
        counts[name]=0
        def add(*cells):
            if len(cells)!=len(fields):
                raise ValueError('Column mismatch '+name)
            counts[name]+=1
            w.writerow(cells)
        return add
    return counts,new


def _compact(v):
    return format(v,'.7g') if v is not None and math.isfinite(v) else ''


def _trajectory(run,t,a,checks,b,h,corners,diff,pilot,emit):
    cfg=t['config']
    tag=pick(run,(*INDEX,'rwf','gate'))
    key=tuple(tag[k] for k in INDEX)
    n=len(checks)
    if any(len(a[k])!=n for k in a if k.startswith('probe_')):
        raise ValueError('Inconsistent probe counts')
    if len(a['grad_norm'])!=run['steps'] or int((a['grad_norm']>cfg['clip']).sum())!=run['clip_count']:
        raise ValueError('Invalid gradient counts')
    if n:
        _check_variance(a['probe_variance'])
        norms=np.linalg.norm(a['probe_loc'],axis=-1)
        if not np.allclose(norms,a['probe_rows'][:,:,1],rtol=1e-5,atol=1e-7):
            raise ValueError('Inconsistent RWF norms')
        gaps=np.linalg.norm(a['probe_flow_mean']-a['probe_loc'],axis=-1)
        if not np.allclose(gaps,a['probe_rows'][:,:,ROW_FIELDS.index('flow_loc_gap')],rtol=1e-5,atol=1e-7):
            raise ValueError('Inconsistent flow shifts')
    for i,cp in enumerate([*checks]+([None] if 'final_b' in a else [])):
        final=cp is None
        if final:
            step,draws=t['endpoint'],500
            v=a['final_variance']
            _check_variance(v)
            g,amp=a['gates'],a['amplitudes']
            training=amp
            pred=a['final_b']
        else:
            step,draws=cp['step'],64
            g,amp,training,pred=(a['probe_'+k][i] for k in ('gates','amplitudes','training','b'))
            v=a['probe_variance'][i]
            for j,row in enumerate(a['probe_rows'][i],1):
                emit['rwf'](*key,step,j,*map(_compact,row))
        if g.shape!=(draws,cfg['p']+sum(cfg['hidden'])) or pred.shape!=(3,len(b)):
            raise ValueError('Draw or prediction shape')
        w=3 if pilot else cfg['warmup']
        end=6 if pilot else w+275
        if step<=w and (not np.array_equal(pred[0],pred[1]) or not np.all(training==1)):
            raise ValueError('Not full-open at warmup')
        if step>=end and (not np.array_equal(pred[1],pred[2]) or not np.array_equal(amp,training)):
            raise ValueError('Not natural after restoration')
        for j,(label,amps) in enumerate(zip(READOUTS,(np.ones_like(amp),training,amp),strict=True)):
            rec=dict(tag,step=step,draws=draws,readout=label,**structure(g,amps,cfg))
            rec.update(prediction(b,pred[j],h))
            if not final:
                prefix=('forced_','training_','')[j]
                rec.update({k:cp.get(prefix+k) for k in ('train_r2','a_r2','train_mse','a_mse','gap',
                    'relu1_active','relu2_active','relu3_active','relu1_dead','relu2_dead','relu3_dead')})
                rec.update(pick(cp,('loc_norm','flow_loc_gap','w1_mean_rms','clip_rate','xw1_var',
                    'force_x','force_h','beta_x','beta_h','grad_pre','lr_base','lr_made','lr_w1_shift',
                    'elbo_per_n','kl_per_n')))
                rec.update(w1_sd=cp.get('w1_flow_draw_sd'),scale_mean=cp.get('scale'),mu_step=cp.get('loc_step'))
            elif label=='natural':
                rec.update({k:run.get('end_'+k) for k in ('train_r2','a_r2','train_mse','a_mse','gap')})
            if not final or label=='natural':
                vv=v if final else v[:,j,:]
                rec.update(pre_draw=float(vv[:,0].mean()),pre_signal=float(vv[:,1].mean()))
                for idx,node in enumerate(vv,1):
                    emit['variance'](*key,step,draws,label,idx,*map(_compact,node))
            rec['r2_int']=None
            if step in corners and (step!=t['endpoint'] or final):
                values=[]
                batch=corners[step][j]
                if not np.allclose(batch[:,0,:],pred[j],rtol=2e-5,atol=2e-5):
                    raise ValueError('Inconsistent first corner')
                for pair,target,est in zip(PAIRS,diff,difference(batch),strict=True):
                    score=interaction_score(target,est)
                    rec['r2_int_'+pair]=score['r2_int']
                    values.append(score['r2_int'])
                    emit['int'](*key,step,draws,label,pair,score['den'],score['sse'],score['r2_int'],score['reason'])
                if all(finite(v) for v in values):
                    rec['r2_int']=sum(values)/3
            if final and label=='natural':
                if run['scorable'] and (not np.isclose(run['r2'],rec['r2']) or not np.isclose(run['c_h'],rec['c_h'])):
                    raise ValueError('Main score disagrees with the final 500-draw trajectory')
                run.update({k:v for k,v in rec.items() if k.startswith(('r2_int','gain_'))})
            yield rec


def _data(root,t,cal):
    from ..multistart550.datasets import _signal
    dest=data_dir(root,t)
    with np.load(dest/'truth.npz',allow_pickle=False) as z:
        b=z['b'].astype(float)
    with np.load(dest/'fit.npz',allow_pickle=False) as z:
        x,y=z['xb'],z['y']
    if not np.allclose(b,_signal(x,cal),rtol=2e-6,atol=2e-6):
        raise ValueError('Truth disagrees with calibrated DGP')
    return b,x,y


def summarize(root,out,tasks,rows,choices,meta,pilot=False):
    frozen=read(root/'decisions/frozen.json')
    if (frozen['revision']!=meta['revision'] or frozen['subsets']!=len(choices)
        or frozen['choices_sha256']!=sha(root/'decisions/choices.json.gz')):
        raise ValueError('A lock required for any B analysis')
    from ..depth_tuning.analysis import _csv
    cal=read((root.parent if pilot else root)/'calibration.json')['scenarios']
    runs,trajectory,resources,initials=[],[],[],[]
    cache={}
    with ExitStack() as stack:
        counts,table=_emitters(stack,out)
        emit={'rwf':table('rwf.csv.gz',(*INDEX,'step','neuron',*ROW_FIELDS)),
              'variance':table('preactivation.csv.gz',(*POINT,'neuron','draw','signal','total')),
              'int':table('interactions.csv.gz',(*POINT,'pair','den','sse','r2_int','reason'))}
        pip=table('inclusion.csv.gz',(*INDEX,'layer','index','pip','amplitude'))
        for t,aval in zip(tasks,rows,strict=True):
            seed,scene=t['data_seed'],t['scenario']
            if (seed,scene) not in cache:
                cache[seed,scene]=_data(root,t,cal[scene])
            raw=cache[seed,scene]
            run,a,checks,corners,diff,h,f,replay,audit=_one(root,t,aval,meta['revision'],cal[scene],raw,pilot)
            trajectory.extend(_trajectory(run,t,a,checks,raw[0],h,corners,diff,pilot,emit))
            tag=pick(run,INDEX)
            if run['structure_valid']:
                widths=(run['p'],*t['config']['hidden'])
                k=0
                for label,width in zip(('x','h1','h2','h3'),widths):
                    avg=a['amplitudes'][:,k:k+width].mean(0,dtype=float)
                    for idx,amp in enumerate(avg,1):
                        pip(*tag.values(),label,idx,float(run['pip'][k+idx-1]),_compact(amp))
                    k+=width
            resources.append(dict(tag,**pick(f,('job_id','array','array_task','host','gpu','steps','numeric_failure',
                         'train_s','diag_s','score_s','fit_wall_s','wall_s','prior_attempts','attempt_s','peak_gpu_mb',
                         'peak_reserved_mb','clip_count','train_block','read_block')),
                         replay_job_id=replay.get('job_id'),replay_s=replay.get('replay_s'),replay_peak_mb=replay.get('peak_gpu_mb')))
            if CPU:
                fields=('device','cpu_model','cpu_threads','cpu_capability','mkl_cbwr','peak_rss_mb')
                resources[-1].update(pick(f,fields))
                resources[-1].update({'replay_'+k:replay.get(k) for k in (*fields,'host','attempt_s','prior_attempts')})
            initials.append(dict(tag,**pick(audit,('rwf_seed','template_sha256','buffers_sha256','effective_init_sha256',
                                                   'atol','rtol')),prefix_sha=f['prefix_sha'],
                                 **{'s0_'+str(i):s for i,s in enumerate(audit['s0'],1)},
                                 **{'max_error_'+k:v for k,v in audit['init_max_error'].items()}))
            runs.append(run)
            if len(runs)%100==0:
                print('Verified endpoints',len(runs),flush=True)
    counts['trajectory.csv.gz']=_csv(out/'trajectory.csv.gz',trajectory,compact=True)
    counts['resources.csv']=_csv(out/'resources.csv',resources)
    counts['initialization.csv.gz']=_csv(out/'initialization.csv.gz',initials)
    cohort='pilot' if pilot else 'confirm'
    summary=stats.summarize(out,runs,choices,trajectory,{cohort:dict(tasks=tasks)},pilot=pilot)
    summary['tables'].update(counts)
    return summary
