"""Independent checks on development archives only, before formal runs."""
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import torch

from ..poly_transfer import common
from ..component_transfer.base import clock
from . import base, model, training


def paired():
    for shape, n, width in base.ENVS:
        if shape not in ("product", "square"):
            continue
        case = ("development", shape, 811, n)
        _, x, y, t, _ = base.inputs(case)
        z = training.Run(x, y, 811, width)
        line = z.advance(1000)
        xi = z.posterior()
        with np.load(base.previous.folder(case)/f"w{width}/bnn/plain.npz") as prev:
            np.testing.assert_array_equal(line.cpu().numpy(), prev["trace"][:, :4])
            np.testing.assert_array_equal(xi.numpy(), prev["xi"])
        print("development plain matched", shape, width)
        del z

    case = ("development", "product", 811, 100)
    _, x, y, t, _ = base.inputs(case)
    g = model.features(t, x)
    energy = float(t.beta @ t.beta)
    z = training.Run(x, y, 811, 20, g, energy)
    a = z.advance(1000)
    before = z.signature()
    xi = z.posterior()
    assert z.signature() == before
    with TemporaryDirectory(dir=base.DATA) as tmp:
        p = Path(tmp)/"check.pt"
        training.save(p, z, dict(step=1000), xi, a)
        expected = z.advance(2)
        final = z.posterior()
        del z
        state = training.load(p)
        other = training.Run(x, y, 811, 20, g, energy, restore=state)
        torch.testing.assert_close(xi, other.posterior(), atol=0, rtol=0)
        torch.testing.assert_close(expected, other.advance(2), atol=0, rtol=0)
        torch.testing.assert_close(final, other.posterior(), atol=0, rtol=0)
        del other, state
    print("step 1000 saved, restored and continued exactly", xi.shape)


def resource():
    # Stress the largest shape without selecting any formal fit or tuning a scale.
    _, x, y, t, _ = base.inputs(("development", "square", 811, 2000))
    g = model.features(t, x)
    padding = np.random.default_rng(21).normal(0, 1e-6, (len(x), 1070-g.shape[1]))
    g = np.column_stack([g, padding])
    energy = float(t.beta@t.beta)
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    z = training.Run(x, y, 811, 64, g, energy)
    print("maximum size", model.dimensions(z.net), "sd", model.scales(energy),
          "setup", clock()-start)
    first = z.advance(1)
    s = clock()
    last = z.advance(30)
    print("seconds per step", (clock()-s)/30, "peak MiB", torch.cuda.max_memory_allocated()/2**20,
          "first", first[0].tolist(), "last", last[-1].tolist())
    print("readout", z.posterior().shape, "peak MiB", torch.cuda.max_memory_allocated()/2**20)


if __name__ == "__main__":
    common.setup()
    base.DATA.mkdir(parents=True, exist_ok=True)
    paired()
    resource()
