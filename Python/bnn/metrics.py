"""Draw-aligned structural inference and out-of-sample signal recovery."""
import numpy as np
import torch
from sklearn.metrics import average_precision_score


def selection(pip, truth, threshold=.5):
    active = np.asarray(truth, bool)
    selected = pip > threshold
    fp = np.count_nonzero(selected & ~active)
    return dict(tpr=selected[active].mean(), fpr=selected[~active].mean(),
                fdp=fp / max(selected.sum(), 1), n_selected=selected.sum(),
                selected=np.flatnonzero(selected)+1, auprc=average_precision_score(active, pip))


def recovery(signal, prediction):
    f = np.asarray(signal, float)
    mse = np.mean((f - np.asarray(prediction, float))**2)
    return dict(mse=mse, r2=1 - mse / max(f.var(), 1e-12))


@torch.no_grad()
def posterior(decoder, xi, X, masks, pairs):
    """Use identical joint draws for all summaries and interventions.

    Input PIP, joint events and masks here refer to a selectable node per
    input. General scalar-only structures have no such input estimand.
    """
    layout = decoder.layout
    if any((0, j) not in layout.nodes for j in range(layout.widths[0])):
        raise ValueError("Input PIP requires an explicit group for every input")
    events = decoder.events(xi)
    opened = events["active"]
    inputs = decoder.by_layer(opened)[0]
    pip = inputs.float().mean(0).cpu().numpy()
    joint = torch.stack([(inputs[:, a] & inputs[:, b]).float().mean() for a, b in pairs])
    paths = decoder.paths(xi)
    pred = {"full": decoder(X, xi).mean(0).cpu().numpy()}
    for name, mask in masks.items():
        pred[name] = decoder(X, xi, input_mask=mask(pip)).mean(0).cpu().numpy()
    stats = dict(pip=pip, joint=joint.cpu().numpy(), group_pip=opened.float().mean(0).cpu().numpy(),
                 path_density=paths.mean().item(), empty_fraction=(paths == 0).float().mean().item(),
                 path_draws=paths.cpu().numpy())
    return stats, pred
