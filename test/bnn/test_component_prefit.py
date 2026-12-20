"""Numerical checks for the stochastic profiled readout."""
import unittest

import torch

from experiments.bnn.component_transfer import prefit as f, network


class Readout(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(817)
        torch.set_num_threads(4)
        self.h = torch.randn(9, 17, 5, dtype=torch.double)
        self.y = torch.randn(17, 317, dtype=torch.double)
        self.var = torch.linspace(.01, .1, 6, dtype=torch.double)

    def test_stack_and_sum(self):
        s, m, _ = self.h.shape
        stats = f.moments(self.h, self.y, 4, self.var)
        g, b = stats[:2]
        h = torch.cat((self.h[:, :, :4], torch.ones_like(self.h[..., :1])), -1)
        a = f.solve(g,b)
        penalty = torch.eye(5,dtype=torch.double)[:4]*(.001*s*m)**.5
        stack = torch.cat((h.flatten(0,1),penalty))
        target = torch.cat((self.y.repeat(s,1),self.y.new_zeros(4,self.y.shape[1])))
        torch.testing.assert_close(a,torch.linalg.lstsq(stack,target).solution,rtol=1e-10,atol=1e-11)
        self.assertGreater(float((g - h.mean(0).T@h.mean(0)/m).norm()),.5)
        u = f.moments(self.h,self.y.sum(1,keepdim=True),4,self.var)
        torch.testing.assert_close(a.sum(1),f.solve(*u[:2]).flatten(),atol=1e-10,rtol=1e-10)
        error = h@a-self.y
        explicit = (error.square().sum() + error.sum(2).square().sum())/(s*m)
        reg = .001*(a[:-1].square().sum()+a[:-1].sum(1).square().sum())
        torch.testing.assert_close(f.objective(stats,True),explicit+reg+stats[-1])
        torch.testing.assert_close(f.objective(u,False),
                                   error.sum(2).square().mean()+.001*a[:-1].sum(1).square().sum()+u[-1])

    def test_output_variance(self):
        h = self.h.requires_grad_()
        v = f.moments(h, self.y, 4, self.var)[-1]
        x = torch.cat((h.detach(),torch.ones_like(h[..., :1])),2).flatten(0,1)
        z = torch.randn(6,16000,dtype=torch.double)*self.var.sqrt()[:,None]
        torch.testing.assert_close((x@z).square().mean(),v,atol=0.,rtol=.025)
        torch.testing.assert_close(torch.autograd.grad(v,h)[0],2*h*self.var[:-1]/(9*17))

    def test_envelope_two_layers(self):
        x = torch.randn(17,4,dtype=torch.double)
        z = torch.randn(9,4,6,dtype=torch.double)
        q = torch.randn(9,6,5,dtype=torch.double)
        y = self.y[:, :6]
        def cost(a,b,multi):
            h = ((x @ (a+z)).relu() @ (b+q)).relu()
            return f.objective(f.moments(h,y if multi else y.sum(1,keepdim=True),4,self.var),multi)
        parameters = [torch.randn(*v.shape[1:],dtype=torch.double,requires_grad=True) for v in (z,q)]
        grad = torch.autograd.grad(cost(*parameters,True),parameters)
        other = torch.autograd.grad(cost(*parameters,False),parameters)
        for i, g in enumerate(grad):
            self.assertGreater(g.norm().item(),1e-6)
            self.assertGreater((g-other[i]).norm().item(),1e-6)
            direction = torch.randn_like(g)
            def perturbed(step):
                args = list(parameters)
                args[i] = args[i]+direction*step
                return cost(*args, True)
            finite = (perturbed(1e-6)-perturbed(-1e-6))/(2e-6)
            torch.testing.assert_close(finite,(direction*g).sum(),rtol=1e-5,atol=1e-7)

    def test_same_draw_merger(self):
        for width in (20,64):
            dec = network.decoder(width,"cpu")
            p = 3*width//4
            loc = torch.randn(dec.layout.dim,dtype=torch.double)
            a = torch.randn(p+1,11,dtype=torch.double)
            xi = f.merge(loc,dec.layout,a,.45)
            noise = torch.randn(5,len(loc),dtype=torch.double)
            x = torch.randn(12,20,dtype=torch.double)
            h = network.features(dec,x,xi+noise)
            w,b = dec.layout.blocks[-1]
            expected = (h[:,:,:p]@a[:-1]+a[-1]).sum(2)+.45
            expected += (h*noise[:,None,w]).sum(2)+noise[:,b]
            torch.testing.assert_close(expected,dec(x,xi+noise),atol=1e-10,rtol=1e-10)


if __name__=="__main__":
    unittest.main()
