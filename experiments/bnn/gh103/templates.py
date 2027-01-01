"""Verify original GH500 initialization directly against its archived audit."""
import numpy as np
import torch

from ..depth_tuning.models import digest, noise, streams
from ..gh500 import design as old_design
from ..gh500.diagnostics import indices
from ..gh500.model import initialize
from ..gh500.protocol import data_dir, folder, ident, read, sha


def describe(net, unit):
    """Exclude X and y from the mask digest, since the target changes in 3A and 3B."""
    return dict(tau0_original=float(net.q0.loc[-2].detach()),
                mask_sha256=digest(b for k, b in net.named_buffers() if k not in ("X", "y")),
                diagnostic_sha256=digest([noise(net, unit, "diagnostic", 64)]),
                mc1_sha256=digest([noise(net, unit, 1, 256)]),
                template_index_sha256=digest([net.template_index]))


def reconstruct(old, t):
    if (t["recipe"] not in ("L1", "H2")
            or t != old_design.make("S", t["recipe"], t["data_seed"], t["r"])):
        raise ValueError("Expected an original GH500 S-L1 or S-H2 task")
    path = data_dir(old, t)
    src = path/"fit.npz"
    info = read(path/"data.json")
    dst = folder(old, t)
    receipt = read(dst/"done.json")
    unit = streams(t["run_seed"], 200)
    if (receipt["task"] != t or receipt["streams"] != unit
            or receipt["data_hash"] != info["data_hash"]
            or sha(src) != info["files"][src.name]
            or sha(dst/"audit.json") != receipt["files"]["audit.json"]):
        raise ValueError("Old training archive or stream assignment changed")
    with np.load(src, allow_pickle=False) as data:
        x, y = [torch.as_tensor(data[k], dtype=torch.float32, device="cpu") for k in ("x", "y")]
    net, audit = initialize(t["config"], unit, x, y)
    audit["activation_probe_indices"] = indices(len(x))
    if ident(audit) != ident(read(dst/"audit.json")):
        raise ValueError("Reconstructed template differs from the original GH500 audit")
    return dict(describe(net, unit), **{k: audit[k] for k in
                ("template_sha256", "effective_init_sha256", "buffers_sha256")})
