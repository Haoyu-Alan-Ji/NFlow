"""After transfer, cross-check final predictions with a separate double precision forward pass."""
import numpy as np
import torch

from .. import design
from ..fit import LAYOUT
from . import base as b
from .selection import table


@torch.inference_mode()
def predict(x, draws):
    # Fold each continuous outgoing multiplier into the corresponding weight columns.
    # xi already holds w in original coordinates. No training responses are necessary here.
    l = LAYOUT
    xi = torch.as_tensor(draws, device="cuda", dtype=torch.float64)
    v = xi[:, l.J:l.J+l.G]
    threshold = torch.as_tensor(l.r, device=xi.device)-1
    m = v-xi[:, -l.R:].index_select(1, threshold)
    z = m.clamp(1e-12, 1.-1e-12)
    g = torch.sigmoid((1.-z).reciprocal()-z.reciprocal()).split(l.widths[:-1], dim=1)
    layers = []
    for i, (w, bias) in enumerate(l.blocks):
        matrix = xi[:, w].reshape(len(xi), l.widths[i+1], l.widths[i])
        layers.append(((matrix*g[i][:, None, :]).transpose(1, 2), xi[:, None, bias]))
    out = []
    for rows in torch.as_tensor(x, device=xi.device, dtype=xi.dtype).split(256):
        h = rows
        for i, (weights, bias) in enumerate(layers):
            h = h @ weights + bias
            if i < len(layers)-1:
                h = h.clamp_min(0.)
        out.append(h[:, :, 0].mean(0))
    return torch.cat(out).cpu().numpy()


def main():
    b.setup()
    rows = []
    assert len(b.records("transfer")) == len(b.FORMAL)
    for phase in ("main", "transfer"):
        for r in b.records(phase):
            row = {k: r[k] for k in ("dgp", "seed", "ax", "a1", "a2", "mode", "status")}
            if r["status"] == "ok":
                d = design.generate(r["seed"], "sine" if phase == "main" else 1.)
                with np.load(b.ROOT/r["path"]) as z:
                    mu = predict(d["X"], z["xi"])
                    delta = np.max(np.abs(mu[d["test_idx"]]-z["test_pred"]))
                row["max_prediction_diff"] = delta
                for split in ("train", "test"):
                    idx = d[split+"_idx"]
                    f, y = d["signal"][idx].astype(float), d["y"][idx].astype(float)
                    row[split+"_r2"] = 1.-np.mean((mu[idx]-f)**2)/f.var()
                    row[split+"_y_mse"] = np.mean((mu[idx]-y)**2)
                np.testing.assert_allclose(row["test_r2"], r["r2"], atol=1e-5, rtol=1e-5)
                np.testing.assert_allclose(row["test_y_mse"], r["test_y_mse"], atol=1e-5, rtol=1e-5)
                np.testing.assert_allclose(delta, 0., atol=2e-5)
            rows.append(row)
        print(phase, len(rows), "checked cumulatively", flush=True)
    table("generalization", rows, list(dict.fromkeys(k for row in rows for k in row)))


if __name__ == "__main__":
    main()
