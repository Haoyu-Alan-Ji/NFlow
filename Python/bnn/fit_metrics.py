from __future__ import annotations
import math
import numpy as np
from ..metric import selection_auc


def function_metrics(signal, pred):
    signal=np.asarray(signal,float).reshape(-1); pred=np.asarray(pred,float).reshape(-1)
    mse=float(np.mean((pred-signal)**2))
    den=float(np.sum((signal-signal.mean())**2))
    r2=float(1.0-np.sum((pred-signal)**2)/max(den,1e-12))
    return {"mse":mse,"r2":r2}


def selection_metrics(scores, truth, threshold=.5, selected=None):
    scores=np.asarray(scores,float).reshape(-1); truth=np.asarray(truth,bool).reshape(-1)
    if selected is None: selected=scores>float(threshold)
    selected=np.asarray(selected,bool).reshape(-1)
    if scores.size!=truth.size or selected.size!=truth.size: raise ValueError('selection arrays must have equal length')
    tp=np.sum(selected & truth); fp=np.sum(selected & ~truth); fn=np.sum(~selected & truth); tn=np.sum(~selected & ~truth)
    out={
        "tpr": float(tp/max(tp+fn,1)),
        "fpr": float(fp/max(fp+tn,1)),
        "accuracy": float((tp+tn)/len(truth)),
        "selected_support": int(selected.sum()),
        "expected_support": float(np.nansum(scores)),
    }
    out["auroc"], out["auprc"] = selection_auc(truth, scores)
    return out


def topk_indices(scores,k):
    scores=np.asarray(scores,float)
    if scores.size<int(k) or not np.any(np.isfinite(scores)): return np.asarray([],dtype=int)
    safe=np.where(np.isfinite(scores),scores,-np.inf)
    return np.argsort(-safe,kind='stable')[:int(k)].astype(int)


def encode_indices(idx):
    return ';'.join(map(str,np.asarray(idx,int).tolist()))


