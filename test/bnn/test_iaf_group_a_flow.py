"""CPU float64 checks of the joint IAF A algebra, density and backward graph."""
from collections import defaultdict
from types import SimpleNamespace
import math
import unittest

import numpy as np
import torch

from Python.bnn.flow import AffineIAFLayer
from Python.bnn.model import Layout
from Python.bnn.train import initialize
from experiments.bnn.finetune import engine as old
from experiments.bnn.msi_bnn import engine as original
from experiments.bnn.iaf_group_a import flow as A


UNIT = dict(init_seed=730019, flow_seed=730033)
SMALL = Layout((2, 2, 1), R=2, r=(1, 1, 2, 2))
DT = torch.float64
MAX = defaultdict(float)


def check(label, value, expected=0., tol=1e-7):
    err = float((torch.as_tensor(value, dtype=DT).detach() -
                 torch.as_tensor(expected, dtype=DT).detach()).abs().max())
    if not err <= tol:
        raise AssertionError(f"{label} error {err} exceeds {tol}")
    MAX[label] = max(err, MAX[label])


def tearDownModule():
    for label, err in sorted(MAX.items()):
        print(f"max_abs {label} {err:.10g}", flush=True)


def one(order):
    return dict(id="toy", orders=[order], structured=[1])


def tiny(cfg):
    x = torch.tensor([[.31, -.72], [.24, .67], [-.4, .12]], dtype=DT)
    y = torch.tensor([.8, -.4, .1], dtype=DT)
    net = initialize(x, y, SMALL, UNIT["init_seed"], flow_seed=UNIT["flow_seed"],
                     flow_hidden_units=SMALL.dim-1, **dict(old.FIXED, K_flow=len(cfg["orders"])))
    A.configure(net, cfg)
    # All hidden ReLUs have a safe positive margin, both output heads are active.
    with torch.no_grad():
        for i, layer in enumerate(net.flow.layers):
            for h in layer.conditioner.hidden:
                h.weight.uniform_(.004, .023)
                h.bias.uniform_(.29, .41)
            layer.conditioner.output.weight.uniform_(-.015, .025)
            layer.conditioner.output.bias.uniform_(-.05, .04)
            if hasattr(layer, "lam"):
                layer.lam.fill_(.17 if i % 2 else -.15)
    return net


def probe():
    u = [.27, -.5, .4, .3, .47, .66, .57, -.4, .33]
    return torch.tensor([u+list(v)+[.12, -.13] for v in
                         ([-1]*4, [.94, 1.4, 1.25, .89], [3.6]*4, [-1, 1.1, 3.5, .94])],
                        dtype=DT)


def constant_layer():
    # Two gated U and an independent bias in the five-coordinate worked example.
    layout = SimpleNamespace(J=3, G=1, R=1, dim=5, nodes=(0,), sources=(0,),
                             members=((0, 1),), groups=(), blocks=((slice(0, 2), slice(2, 3)),))
    decoder = SimpleNamespace(layout=layout, gate_type="smooth_step", gate_scale=2.25,
                              thresholds=torch.tensor([0]))
    perm = torch.tensor([1, 2, 0, 3, 4])
    layer = A.GroupLayer(AffineIAFLayer(5, perm, 4, 2, 3).double(), decoder, 1)
    mu = torch.tensor([.25, -.4, .1, -.2, -.15], dtype=DT)
    sigma = torch.tensor([.8, 1.25, 1.1, .9, 1.2], dtype=DT)
    with torch.no_grad():
        layer.lam.fill_(.2)
        layer.conditioner.output.bias.copy_(torch.cat((3*(sigma[perm].log()/3).atanh(), mu[perm])))
    return layer


def numpy_flow(net, z):
    """Independent scalar reference with explicit memberships and unclipped group c."""
    x = z.copy()
    J, G = net.layout.J, net.layout.G
    total = 0.
    for layer in net.flow.layers:
        p = layer.permutation.tolist()
        h = x[p]
        made = layer.conditioner
        for linear in (*made.hidden, made.output):
            weights = linear.weight.detach().numpy() * linear.mask.numpy()
            h = weights @ h + linear.bias.detach().numpy()
            if linear is not made.output:
                assert h.min() > .05
        raw, shifts = np.split(h, 2)
        s, m = (3*np.tanh(raw/3))[np.argsort(p)], shifts[np.argsort(p)]
        y = x * np.exp(s) + m
        total += s.sum()
        if hasattr(layer, "lam"):
            for k, group in enumerate(net.layout.members):
                delta = 0.
                for j in group:
                    prec = 1/math.exp(s[j])**2
                    delta += prec*m[j]*y[j] - .5*(prec-1)*y[j]**2
                y[J+k] += layer.lam.item()*delta
                gap = y[J+k] - y[J+G+net.layout.r[k]-1]
                a = 0. if gap <= 0 else 1. if gap >= 2.25 else 1/(1+math.exp(2.25/gap-2.25/(2.25-gap)))
                for j in group:
                    # In natural parameters the effective precision is 1 + a² c.
                    precision = 1 + a*a*(math.exp(-2*s[j])-1)
                    y[j] = a*m[j]*math.exp(-2*s[j])/precision + x[j]/math.sqrt(precision)
                    total += -.5*math.log(precision) - s[j]
        x = y
    return x, total


def numpy_objective(net, eps):
    q = net.q0
    sd = np.exp(q.raw_log_scale.detach().numpy().clip(-5., 2.))
    z = q.loc.detach().numpy() + sd*eps
    xi, ld = numpy_flow(net, z)
    log2pi = math.log(2*math.pi)
    logq = -.5*(eps**2 + 2*np.log(sd) + log2pi).sum()-ld
    u, v, tau = xi[:9], xi[9:13], xi[13:]
    effects = u.copy()
    for k, group in enumerate(SMALL.members):
        d = v[k] - tau[SMALL.r[k]-1]
        assert 0.1 < d < 2.15
        gate = 1/(1+math.exp(2.25/d-2.25/(2.25-d)))
        effects[list(group)] *= gate
    hidden = net.X.numpy() @ effects[1:5].reshape(2, 2).T + effects[5:7]
    assert hidden.min() > .05
    pred = np.maximum(hidden, 0.) @ effects[7:9] + effects[0]
    ll = -.5*((net.y.numpy()-pred)**2+log2pi).sum()
    return ll - .5*(xi**2 + log2pi).sum() - logq


class MathChecks(unittest.TestCase):
    def test_worked_example_and_gradient_at_zero(self):
        layer = constant_layer()
        x = torch.tensor([[.6, -.3, .4, 1.3, .2]], dtype=DT)
        s, m = layer.heads(x)
        bar = m + x*s.exp()
        check("worked_bar", bar, [.73, -.775, .54, .97, .09], 2e-14)
        B, C, delta = layer.scores(m[:, :2], s[:, :2], bar[:, :2])
        check("worked_B_C_delta", torch.cat((B,C,delta), dim=1), [.48355625, .08353125, .441790625], 2e-14)
        y, ld = layer(x, True)
        check("worked_y", y, [.7106770980734468, -.4044987733116439, .54, 1.058358125, .09], 2e-14)
        check("worked_ld", ld, .16088810856147284, 2e-14)
        a = layer.gates(y)
        check("worked_gate", a, .3617076934071041, 2e-14)
        check("worked_D", layer.denominator(a, s[:, :2]), [.6870996839691595, 1.4889067437981882], 2e-14)
        with torch.no_grad():
            layer.lam.zero_()
        y0 = layer(x)
        check("lambda_zero_derivative", torch.autograd.grad(y0[0,3], layer.lam)[0], .441790625, 2e-14)
        self.assertGreater(float((bar[:, :2]-y0[:, :2]).abs().max()), .1)
        check("lambda_zero_v", y0[:, 3], bar[:, 3], 0.)

    def test_endpoints(self):
        for dtype in [torch.float64, torch.float32]:
            layer = constant_layer().to(dtype=dtype)
            with torch.no_grad():
                layer.lam.zero_()
                layer.conditioner.output.bias.view(2, 5)[:, 3:].zero_()
            x = torch.tensor([[.6, -.3, .4, d, 0.] for d in
                              [-1., 0., 1e-35, 1e-10, 1e-6, 2.25-1e-6, 2.25-1e-10, 2.25, 3.]],
                             dtype=dtype, requires_grad=True)
            y, ld = layer(x, True)
            check("closed_identity", y[:2,:2], x[:2,:2], 0.)
            s, m = layer.heads(x)
            check("open_affine", y[-2:,:2], (m+s.exp()*x)[-2:,:2], 0.)
            check("bias_normal", y[:,2], (m+s.exp()*x)[:,2], 0.)
            (y.sum()+ld.sum()).backward()
            for t in (x,*layer.parameters()):
                self.assertTrue(torch.isfinite(t.grad).all())
            self.assertTrue(torch.isfinite(ld).all() and torch.isfinite(y).all())

    def verify(self, cfg, title):
        net = tiny(cfg)
        x = probe()
        flow = net.flow
        calls = []
        hooks = [l.conditioner.register_forward_hook(lambda *a: calls.append(1)) for l in flow.layers]
        y, ld = flow(x, True)
        self.assertEqual(len(calls),len(flow.layers))
        for hook in hooks:
            hook.remove()
        with torch.no_grad():
            for i, row in enumerate(x):
                yi, li = numpy_flow(net, row.numpy())
                check("numpy_forward", y[i], yi)
                check("numpy_logdet", ld[i], li)
                check("draw_independence", flow(row[None,:]), y[i])
            z, inv_ld = flow.inverse(y, True)
            check("forward_inverse", z, x)
            check("logdet_cancellation", ld+inv_ld)
            target = x+.03
            z2, inv_ld2 = flow.inverse(target, True)
            y2, ld2 = flow(z2, True)
            check("inverse_forward", y2, target)
            check("logdet_cancellation", ld2+inv_ld2)
        for i, row in enumerate(x):
            jac = torch.autograd.functional.jacobian(lambda a: flow(a[None,:])[0], row, vectorize=True)
            sign, full = torch.linalg.slogdet(jac)
            self.assertEqual(float(sign),1.)
            check("slogdet_"+title, ld[i], full)
        return net, y

    def test_nonconstant_mixed_gate_jacobians(self):
        for order in ("UVT","UTV","TUV"):
            net, y = self.verify(one(order),order)
            gates = net.decoder.events(y)["gate"]
            self.assertTrue((gates[0]==0).all() and (gates[2]==1).all())
            self.assertTrue(((gates[1]>0)&(gates[1]<1)).all())
            self.assertTrue(gates[3].min()==0 and gates[3].max()==1 and 0<gates[3,1]<1)
            src = probe()[1]
            s, m = net.flow.layers[0].heads(torch.stack((src,src+.7)))
            for h in (s,m):
                self.assertGreater(float((h[0]-h[1]).abs().max()),.0001)

    def test_all_flows(self):
        for code,cfg in A.CONFIGS.items():
            with self.subTest(code=code):
                self.verify(cfg,code)

    def test_input_gradient_and_nontriangularity(self):
        for order in ("UVT","UTV","TUV"):
            net = tiny(one(order))
            x = probe()[1].requires_grad_(True)
            coeff = torch.linspace(.3,1.1,SMALL.dim,dtype=DT)
            y, ld = net.flow(x[None,:], True)
            gradient, = torch.autograd.grad(y[0] @ coeff + ld[0], x)
            def ref(z):
                values, logdet = numpy_flow(net,z)
                return values @ coeff.numpy() + logdet
            center = x.detach().numpy()
            h=1e-5
            numerical = [(ref(center+h*e)-ref(center-h*e))/(2*h) for e in np.eye(SMALL.dim)]
            check("gradient_input", gradient, numerical)
            # U' also sees later V through the newly recomputed gates.
            jac = torch.autograd.functional.jacobian(lambda z: net.flow(z[None,:])[0],x)
            self.assertGreater(float(jac[:SMALL.J,SMALL.J:SMALL.J+SMALL.G].abs().max()),1e-5)

    def test_independent_elbo_and_gradients(self):
        for order in ("UVT","UTV","TUV"):
            net = tiny(one(order))
            layer = net.flow.layers[0]
            with torch.no_grad():
                net.q0.loc.copy_(probe()[1])
            eps = torch.linspace(-.17,.16,SMALL.dim,dtype=DT,requires_grad=True)
            xi,logq = A.transform(net,eps[None,:])
            obj = (net.log_likelihood(xi)+net.log_prior(xi)-logq).mean()
            obj.backward()
            def ref():
                return numpy_objective(net,eps.detach().numpy())
            check("one_draw_elbo",obj,ref())
            def difference(label,param,ids):
                h=1.e-5
                with torch.no_grad():
                    for j in ids:
                        orig=param[j].item()
                        param[j]=orig+h
                        hi=ref()
                        param[j]=orig-h
                        lo=ref()
                        param[j]=orig
                        check("gradient_"+label,param.grad[j],(hi-lo)/(2*h))
            difference("base_noise",eps,range(SMALL.dim))
            difference("lambda",layer.lam,[()])
            difference("base_mean",net.q0.loc,range(SMALL.dim))
            difference("base_log_sd",net.q0.raw_log_scale,range(SMALL.dim))
            linear = layer.conditioner.output
            for i,label in enumerate(["scale","shift"]):
                ids = range(i*SMALL.dim,(i+1)*SMALL.dim)
                difference(label+"_bias",linear.bias,ids)
                difference(label+"_weight",linear.weight,[(j,0) for j in ids])
            self.assertGreater(abs(float(layer.lam.grad)),1e-6)


class BoundaryAndPairing(unittest.TestCase):
    def test_invalid_permutations_and_overlaps(self):
        for order in ("VUT", "VTU", "TVU", "VTT", "UUT", "UV"):
            with self.assertRaises(ValueError):
                A.validate(one(order))
        for invalid in ([0], [2], [1,1], [True]):
            with self.assertRaises(ValueError):
                A.validate(dict(one("UVT"), structured=invalid))
        with self.assertRaises(ValueError):
            A.validate(dict(A.CONFIGS["07"], orders=A.CONFIGS["05"]["orders"]))
        overlap = Layout((2,2,1), R=2, r=(1,1,2,2,1), groups=((1,),))
        net = initialize(torch.zeros(2,2), torch.zeros(2), overlap, UNIT["init_seed"],
                         flow_hidden_units=10, **dict(old.FIXED, K_flow=1))
        with self.assertRaises(ValueError):
            A.configure(net, one("UVT"))

    def test_production_masks_group_indices_and_paired_streams(self):
        x = torch.zeros(2,200)
        y = torch.zeros(2)
        layout=A.LAYOUT
        self.assertEqual((layout.J,layout.G,layout.R,layout.dim),(4461,240,2,4703))
        self.assertEqual([len(g) for g in layout.members],[20]*220+[1]*20)
        self.assertEqual(layout.members[0],tuple(range(1,4001,200)))
        self.assertEqual(layout.members[-1],(4460,))
        self.assertEqual(layout.r,(1,)*200+(2,)*40)
        self.assertEqual(list(A.CONFIGS),[f"{i:02d}" for i in range(1,12)])
        affine_hash, pair_hash, reach = {},{},set()
        base, nparams = None,{}
        for code,cfg in A.CONFIGS.items():
            net = A.prepare(cfg, UNIT, x,y)
            flow=net.flow
            self.assertEqual(flow.structured,tuple(cfg['structured']))
            self.assertEqual(flow.orders,tuple(cfg["orders"]))
            self.assertEqual(len(flow.layers),len(cfg["orders"]))
            self.assertEqual(len({id(l.conditioner) for l in flow.layers}),len(flow.layers))
            n=sum(p.numel() for p in net.parameters())-len(cfg["structured"])
            self.assertEqual(n,nparams.setdefault(flow.K,n))
            if base is None:
                base=original._digest(net.q0.parameters())
            self.assertEqual(base,original._digest(net.q0.parameters()))
            for i,(layer,order) in enumerate(zip(flow.layers,flow.orders)):
                self.assertEqual(hasattr(layer,"lam"), i+1 in flow.structured)
                if hasattr(layer,"lam"):
                    self.assertIsInstance(layer.lam,torch.nn.Parameter)
                    self.assertEqual(layer.lam.ndim,0)
                    self.assertEqual(float(layer.lam),0.)
                    self.assertEqual(len(layer.idx),4420)
                    self.assertEqual(layer.thresholds.tolist(),[0]*200+[1]*40)
                    self.assertEqual(layer.owner.tolist(),[k for k in range(220) for _ in range(20)]+list(range(220,240)))
                    self.assertEqual(layer.idx.tolist(),[w for g in layout.members for w in g])
                    self.assertNotIn(0,layer.idx)
                made=layer.conditioner
                h=original._digest(made.parameters())
                self.assertEqual(h,affine_hash.setdefault(i,h))
                h=original._digest([layer.permutation,*made.buffers()])
                self.assertEqual(h,pair_hash.setdefault((i,order),h))
                roles=[{"U":"U","V":"V","T":"tau"}[c] for c in order]
                expected=[]
                for role in roles:
                    values=list(layout.roles()[role])
                    seed=UNIT["flow_seed"] + 100003*(i+1)+sum((k+1)*ord(c) for k,c in enumerate(role))
                    g=torch.Generator().manual_seed(seed)
                    expected.append(torch.tensor(values)[torch.randperm(len(values),generator=g)])
                self.assertTrue(torch.equal(layer.permutation,torch.cat(expected)))
                self.assertTrue(torch.equal(layer.permutation,flow.orderings[i]))
                self.assertTrue(torch.equal(layer.permutation[layer.inverse_permutation],torch.arange(layout.dim)))
                if order in reach:
                    continue
                reach.add(order)
                cuts = (len(expected[0]),len(expected[0])+len(expected[1]))
                self.assertEqual(len(made.hidden),2)
                # Each row represents a prefix. Trace its rightmost reachable
                # coordinate at every hidden layer and both output heads.
                coord=torch.arange(1,layout.dim+1)
                prev=coord
                for h in made.hidden:
                    mask=h.mask.bool()
                    self.assertEqual(mask.size(0),64)
                    bound=(mask*prev[None,:]).amax(1)
                    self.assertTrue(torch.equal(mask,prev[None,:]<=bound[:,None]))
                    for b in cuts:
                        self.assertEqual(int((bound==b).sum()),1)
                    prev=bound
                mask=made.output.mask.bool()
                self.assertTrue(torch.equal(mask,prev[None,:]<coord.repeat(2)[:,None]))
                reached=(mask*prev[None,:]).amax(1)
                self.assertTrue((reached<coord.repeat(2)).all())
                for b in cuts:
                    self.assertEqual(int(reached[b]),b)
                    self.assertEqual(int(reached[b+layout.dim]),b)
        self.assertEqual(reach,{"UVT","TUV","VTU","UTV","TVU","VUT"})

    def test_previous_anchor_value_and_gradient(self):
        rng=torch.Generator().manual_seed(112)
        x=torch.randn(6,200,generator=rng)
        y=torch.randn(6,generator=rng)
        cfg=dict(mlp=[20,20],made=64,G=40000,warmup=225,lr=.0003)
        original_net,_=old.prepare(cfg,UNIT,x,y)
        net=A.prepare(A.CONFIGS["05"],UNIT,x,y)
        state=net.state_dict()
        self.assertEqual(state.keys(),original_net.state_dict().keys())
        for k,v in original_net.state_dict().items():
            self.assertTrue(torch.equal(v,state[k]),k)
        with torch.no_grad():
            for layer in original_net.flow.layers:
                layer.conditioner.output.weight.uniform_(-.0005,.0005,generator=rng)
                layer.conditioner.output.bias.uniform_(-.002,.002,generator=rng)
        net.load_state_dict(original_net.state_dict())
        eps=torch.randn(8,4703,generator=rng)
        xi0,logq0,_ = original.transform(original_net,eps)
        xi,logq = A.transform(net,eps)
        check("anchor_output",xi,xi0,0.)
        check("anchor_logq",logq,logq0,0.)
        z = net.q0.loc + net.q0.raw_log_scale.clamp(-5,2).exp()*eps
        check("anchor_ld",net.flow(z,True)[1],original_net.flow(z,True)[1],0.)
        elbo = (net.log_likelihood(xi)+net.log_prior(xi)-logq).mean()
        old_elbo = (original_net.log_likelihood(xi0)+original_net.log_prior(xi0)-logq0).mean()
        check("anchor_elbo",elbo,old_elbo,0.)
        elbo.backward()
        old_elbo.backward()
        for a,b in zip(net.parameters(),original_net.parameters()):
            check("anchor_gradient",a.grad,b.grad,0.)

    def test_reconstruction_and_diagnostics(self):
        for code in ("09","11"):
            cfg=A.CONFIGS[code]
            net=tiny(cfg)
            eps=torch.randn(4,SMALL.dim,dtype=DT)
            state=net.state_dict()
            again=tiny(cfg)
            again.load_state_dict(state,strict=True)
            diag=[]
            rng=torch.get_rng_state()
            xi,logq=A.transform(again,eps,diag)
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            ref,ref_logq=A.transform(net,eps)
            check("readout_output",xi,ref,0.)
            check("readout_logq",logq,ref_logq,0.)
            self.assertEqual([r["layer"] for r in diag],cfg["structured"])
            for entry in diag:
                self.assertGreater(entry["delta_rms"],0.)
                check("diagnostic_shift",entry["shift_rms"],abs(entry["lam"])*entry["delta_rms"],1e-13)


if __name__ == "__main__":
    unittest.main()
