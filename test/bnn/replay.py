"""Run only inside an extracted 79070b35 checkout. Use the original fit loop."""
from pathlib import Path
import random
import sys
import numpy as np
import torch


def main(source, device):
    sys.path.insert(0, str(source))
    from Python.bnn import final_mlp_simulator as sim, dss_runner as old
    from Python import bnn_metric
    assert Path(old.__file__).resolve().is_relative_to(source)
    torch.use_deterministic_algorithms(True)
    for regime, seed in (("baseline", 561), ("paired_product_0924", 561),
                         ("paired_product_0924", 562)):
        name = f"{regime}_{seed}"
        path = sim.save_dataset(source / (name + ".npz"), regime, seed)
        d = old.load_dataset(path, torch.device(device))
        fit_seed = 100000 + seed + d["X"].shape[1]
        random.seed(fit_seed)
        np.random.seed(fit_seed)
        torch.manual_seed(fit_seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(fit_seed)
        model, xi, seconds, _, _ = old._fit_vi(d, "mlp", fit_seed)
        with torch.no_grad():
            test = torch.as_tensor(d["te"], device=device)
            pred = model.decoder(d["X"][test], xi).mean(0).cpu().numpy()
            pip = model.decoder.feature_semantics(xi)["active"].float().mean(0).cpu().numpy()
            stats = old.function_metrics(d["signal"][test].cpu().numpy(), pred)
            scores = old.selection_metrics(pip, d["truth"], .5)
            stats.update(tpr=scores["tpr"], fpr=scores["fpr"],
                         path_density=bnn_metric.active_path_density(model.decoder, xi))
        print(name, seconds, stats, np.flatnonzero(pip > .5) + 1, flush=True)
        np.savez(source / ("old_" + name + ".npz"), **stats, seconds=seconds,
                 pip=pip, selected=np.flatnonzero(pip > .5)+1, prediction=pred)
        del xi, model


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
