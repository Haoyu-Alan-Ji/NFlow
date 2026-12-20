"""Full-budget replays from development starts and independent scoring of archives."""
import argparse

import numpy as np
import torch

from . import base as c, network, training, protocol, evaluate, prepare
from ..hidden_layers import engine as h
from ..poly_transfer import basis, common as old
from test.bnn.test_component_training import independent_replay


def replay(width):
    case = ("development","square",811,2000)
    root = c.folder(case)
    data = c.read(root/"data.npz")
    chosen = prepare.choose()["choice"]
    loc = c.read(root/f"w{width}/starts/{chosen}_component.npz")["loc"]
    independent_replay(data, loc, case[2],width)
    fit = c.read(root/f"w{width}/bnn/component_hold.npz")
    dec = network.decoder(width)
    x = torch.as_tensor(c.read(root/"poly/components.npz")["check_x"],device="cuda")
    d0,d1 = torch.as_tensor(fit["early_xi"][:2],device="cuda")
    change = []
    with torch.no_grad():
        for block in x.split(256):
            a,b = network.contributions(dec, block, d0)
            u,v = network.contributions(dec, block, d1)
            torch.testing.assert_close(a,u,rtol=0,atol=0)
            change.append(float(abs(b-v).max()))
    assert max(change)>0
    print("Independent check points, 500 draws, exact protected predictions, free max",max(change))


def rescore(case, width):
    root = c.folder(case)
    scores = root/"scores"
    data = c.read(root/"data.npz")
    teacher = basis.Teacher.load(c.read(root/"poly/teacher.npz"))
    fit = c.read(root/f"w{width}/bnn/component_hold.npz")
    tr = data["train"]
    restored = network.restore(data["X"][tr],data["y"][tr],case[2],fit,width)
    eps = h.source_noise(restored,500,restored.layout.dim,h.generator(restored,case[2]+400000))
    with torch.no_grad():
        rebuilt = h.as_array(h.sample(restored,eps)[0])
    np.testing.assert_array_equal(rebuilt,fit["xi"])
    for name, param in (("teacher",dict(teacher=teacher)),
                        (f"w{width}/component_hold_start",dict(xi=fit["early_xi"][0])),
                        (f"w{width}/component_hold",dict(xi=rebuilt))):
        result = evaluate.score(data,width=width,formal=case[0]=="formal",**param)
        with np.load(scores/(name+".npz")) as ref:
            for k in ("test_pred","a","a6","loss","c6","c"):
                np.testing.assert_allclose(result[k],ref[k],atol=1e-11,rtol=1e-11)
    print("Reintegrated teacher, merged start and restored final:",case,width,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study",choices=("development","formal"))
    args=parser.parse_args()
    old.setup()
    widths = ([20,64] if protocol.width_decision()["expand"] else [20])
    if args.study=="formal":
        widths=protocol.verify()["widths"]
    for width in widths:
        if args.study=="development":
            replay(width)
        seed = c.DEV[0] if args.study=="development" else protocol.verify()["seeds"][0]
        rescore((args.study,"sin_product",seed,2000),width)
