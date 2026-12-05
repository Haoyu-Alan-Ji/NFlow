from __future__ import annotations
import contextlib, gc, inspect, io, os, random, time, sys
from pathlib import Path
import numpy as np
import torch

from Python import model2 as md
from Python import bnn_metric as bm
from Python import bnn_mcmc as mcmc
from .fit_metrics import function_metrics, selection_metrics, topk_indices, encode_indices
from . import experiment_config as cfg


def _device(name):
    if name=='auto': return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d=torch.device(name)
    if d.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    return d


def load_dataset(path, device):
    z=np.load(path,allow_pickle=False)
    X=torch.as_tensor(z['X'],dtype=torch.float32,device=device)
    y=torch.as_tensor(z['y'],dtype=torch.float32,device=device)
    signal=torch.as_tensor(z['signal'],dtype=torch.float32,device=device)
    truth=z['feature_true'].astype(float)
    tr=z['train_idx'].astype(int); ev=z['eval_idx'].astype(int); te=z['test_idx'].astype(int)
    sigma2=float(z['sigma2'].item()) if 'sigma2' in z.files else float(cfg.SIGMA2)
    return dict(X=X,y=y,signal=signal,truth=truth,tr=tr,ev=ev,te=te,sigma2=sigma2,
                condition=str(z['condition'].item()),data_seed=int(z['seed'].item()),
                setting=str(z['setting'].item()),n_true_units=int(z['n_true_units'].item()))


def _build_model(d, hidden_dims, selection_mode, fit_seed):
    ti=torch.as_tensor(d['tr'],device=d['X'].device,dtype=torch.long)
    kwargs=dict(
        X=d['X'][ti],y=d['y'][ti],input_dim=int(d['X'].shape[1]),hidden_dims=tuple(hidden_dims),out_dim=1,
        selection_mode=selection_mode,family='gaussian',sigma2=d['sigma2'],init_sd=cfg.INIT_SD,
        K_flow=cfg.K_FLOW,flow_type='iaf',flow_hidden_units=cfg.FLOW_HIDDEN_UNITS,
        flow_hidden_layers=cfg.FLOW_HIDDEN_LAYERS,scale_clip=cfg.SCALE_CLIP,flow_seed=int(fit_seed)+17,
        iaf_ordering_scheme=cfg.IAF_ORDERING,iaf_shuffle_within_role=True,
        gate_type=cfg.GATE_TYPE,gate_scale=cfg.GATE_SCALE,
    )
    sig=inspect.signature(md.GroupedBNNVI.__init__).parameters
    if 'slab_init' in sig:
        kwargs.update(slab_init=cfg.SLAB_INIT,slab_sd_ratio=cfg.SLAB_SD_RATIO,slab_bias_sd=cfg.SLAB_BIAS_SD)
    model=md.GroupedBNNVI(**kwargs).to(d['X'].device)
    g=torch.Generator(device=model.q0.loc.device); g.manual_seed(int(fit_seed)+99173)
    with torch.no_grad():
        model.q0.loc.add_(cfg.INIT_LOC_JITTER*torch.randn(model.q0.loc.shape,generator=g,device=model.q0.loc.device,dtype=model.q0.loc.dtype))
    return model


def _fit_vi(d, mode, fit_seed, epochs=None, warmup=None, R_train=None, R_final=None, hidden_dims=None):
    if mode=='mlp':
        hidden=cfg.MLP_HIDDEN_DIMS if hidden_dims is None else tuple(hidden_dims); selection='feature_unit_induced_edge'
        epochs=cfg.EPOCHS if epochs is None else int(epochs); warmup=cfg.WARMUP_EPOCHS if warmup is None else int(warmup)
    elif mode=='predictor':
        hidden=(cfg.SHALLOW_FIT_UNITS,) if hidden_dims is None else tuple(hidden_dims); selection='feature_group'
        epochs=cfg.SHALLOW_EPOCHS if epochs is None else int(epochs); warmup=cfg.SHALLOW_WARMUP_EPOCHS if warmup is None else int(warmup)
    elif mode=='unit':
        hidden=(cfg.SHALLOW_FIT_UNITS,) if hidden_dims is None else tuple(hidden_dims); selection='unit_group'
        epochs=cfg.SHALLOW_EPOCHS if epochs is None else int(epochs); warmup=cfg.SHALLOW_WARMUP_EPOCHS if warmup is None else int(warmup)
    else: raise ValueError(mode)
    R_train=cfg.R_TRAIN if R_train is None else int(R_train); R_final=cfg.R_FINAL if R_final is None else int(R_final)
    model=_build_model(d,hidden,selection,fit_seed)
    opt=torch.optim.Adam(model.parameters(),lr=cfg.LR)
    dev=d['X'].device
    if dev.type=='cuda': torch.cuda.synchronize()
    t0=time.perf_counter()
    for ep in range(1,int(epochs)+1):
        model.train(); opt.zero_grad(set_to_none=True); is_warm=ep<=int(warmup)
        if is_warm:
            xi,logq=model.sample_posterior(R_train)
            elbo=model.log_likelihood(xi,force_all_on=True)+model.log_prior(xi)-logq
        else:
            elbo=model.elbo_draws(R_train)['elbo']
        (-elbo.mean()).backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.GRAD_CLIP); opt.step()
    if dev.type=='cuda': torch.cuda.synchronize()
    runtime=time.perf_counter()-t0
    model.eval()
    with torch.no_grad(): xi,_=model.sample_posterior(R_final)
    return model,xi,float(runtime),hidden,selection


def _mcmc_fidelity(d, vi_model, vi_xi, hidden, selection, seed):
    # Compliance rule: the reference exists in memory only. No chain, draw,
    # diagnostic, seed, timing, stdout, stderr, or reference path is persisted.
    ti=torch.as_tensor(d['tr'],device=d['X'].device,dtype=torch.long)
    ref=md.GroupedBNNVI(
        X=d['X'][ti],y=d['y'][ti],input_dim=int(d['X'].shape[1]),hidden_dims=tuple(hidden),out_dim=1,
        selection_mode=selection,family='gaussian',sigma2=d['sigma2'],
        K_flow=0,flow_type='meanfield',gate_type=cfg.GATE_TYPE,gate_scale=cfg.GATE_SCALE,
    ).to(d['X'].device)
    sink=io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        rr=mcmc.run_bnn_mcmc_chains(
            ref,n_chains=cfg.MCMC_CHAINS,initial_state='prior',
            N=cfg.MCMC_N,burnin=cfg.MCMC_BURNIN,thin=cfg.MCMC_THIN,
            seed=int(seed),print_every=None,
        )
    ref_xi=torch.as_tensor(rr['xi_draws'],device=d['X'].device,dtype=d['X'].dtype)
    truth={
        'feature_true':d['truth'],
        'active_features':np.flatnonzero(d['truth']>.5).tolist(),
        'n_true_units':int(d['n_true_units']),
    }
    rec=bm.posterior_recovery(
        vi_model.decoder,vi_xi,ref.decoder,ref_xi,truth,
        min_active_draws=cfg.MCMC_MIN_ACTIVE_DRAWS,
    )
    out={'active_skl':float(rec['active_skl']),'zero_js':float(rec['zero_js'])}
    del ref_xi,rr,ref,rec; gc.collect()
    if d['X'].device.type=='cuda': torch.cuda.empty_cache()
    return out


def run(data_path, mode, fit_seed=None, device='auto', epochs=None, warmup=None,
        R_train=None, R_final=None, with_mcmc=True, hidden_dims=None):
    dev=_device(device); d=load_dataset(data_path,dev)
    if fit_seed is None:
        offset={'mlp':100000,'predictor':110000,'unit':120000}[mode]
        fit_seed=offset+d['data_seed']+int(d['X'].shape[1])
    fit_seed=int(fit_seed)
    random.seed(fit_seed); np.random.seed(fit_seed); torch.manual_seed(fit_seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(fit_seed)
    model,xi,runtime,hidden,selection=_fit_vi(d,mode,fit_seed,epochs,warmup,R_train,R_final,hidden_dims=hidden_dims)
    row={
        'method':'DSS-LVR','condition':d['condition'],'data_seed':d['data_seed'],'setting':mode,
        'status':'ok','runtime_sec':runtime,
        'mse':np.nan,'r2':np.nan,'active_skl':np.nan,'zero_js':np.nan,
        'tpr':np.nan,'fpr':np.nan,'accuracy':np.nan,'auroc':np.nan,'auprc':np.nan,
        'selected_support':np.nan,'dparam':np.nan,'network_density':np.nan,'path_density':np.nan,
        'topk_indices':'',
    }
    truth_bool=d['truth']>.5
    if mode=='mlp':
        te=torch.as_tensor(d['te'],device=dev,dtype=torch.long)
        with torch.no_grad():
            pred=model.decoder(d['X'][te],xi).mean(0).cpu().numpy()
            fp=model.decoder.feature_semantics(xi)['active'].float().mean(0).cpu().numpy()
            up=model.decoder.unit_semantics(xi)['active'].float().mean(0).cpu().numpy()
            row['network_density']=float(bm.network_density(model.decoder,xi))
            row['path_density']=float(bm.active_path_density(model.decoder,xi))
        row.update(function_metrics(d['signal'][te].cpu().numpy(),pred))
        row.update(selection_metrics(fp,truth_bool,cfg.SUPPORT_THRESHOLD))
        row['topk_indices']=encode_indices(topk_indices(fp,int(truth_bool.sum())))
        sf=int(np.sum(fp>cfg.SUPPORT_THRESHOLD)); unit_counts=[]; start=0
        for h in hidden:
            unit_counts.append(int(np.sum(up[start:start+h]>cfg.SUPPORT_THRESHOLD))); start+=h
        sparse=[sf]+unit_counts+[1]; dense=[int(d['X'].shape[1])]+list(hidden)+[1]
        retained=sum(sparse[i]*sparse[i+1] for i in range(len(sparse)-1)); candidate=sum(dense[i]*dense[i+1] for i in range(len(dense)-1))
        row['dparam']=float(retained/candidate)
    elif mode=='predictor':
        te=torch.as_tensor(d['te'],device=dev,dtype=torch.long)
        with torch.no_grad():
            score=model.decoder.feature_semantics(xi)['active'].float().mean(0).cpu().numpy()
            pred=model.decoder(d['X'][te],xi).mean(0).cpu().numpy()
        row.update(function_metrics(d['signal'][te].cpu().numpy(),pred))
        row.update(selection_metrics(score,truth_bool,cfg.SUPPORT_THRESHOLD))
        row['topk_indices']=encode_indices(topk_indices(score,int(truth_bool.sum())))
        if with_mcmc: row.update(_mcmc_fidelity(d,model,xi,hidden,selection,seed=fit_seed+900001))
    elif mode=='unit':
        # Hidden units are exchangeable. We retain the fit for function curves,
        # without inventing teacher labels or reporting label-based unit metrics.
        z=np.load(data_path,allow_pickle=False)
        if 'curve_X' not in z: raise ValueError('regenerate shallow dataset with curve_X')
        Xcurve=torch.as_tensor(z['curve_X'],device=dev,dtype=torch.float32)
        with torch.no_grad():
            row['curve_pred']=model.decoder(Xcurve,xi).mean(0).cpu().numpy().tolist()
    del xi,model; gc.collect()
    if dev.type=='cuda': torch.cuda.empty_cache()
    return row
