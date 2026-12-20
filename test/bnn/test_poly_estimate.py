import copy
import unittest

import numpy as np
import torch

from experiments.bnn.poly_transfer import basis, design, estimate as est, vem


class Dictionary(unittest.TestCase):
    def test_indices_orthogonal_and_permuted(self):
        x = np.random.default_rng(42).uniform(-2.5,2.5,(50,20))
        cols = basis.indices()
        for d,count in enumerate((20,230,630,1220,2000,2970),1):
            t = basis.indices(d)
            self.assertEqual(len(t),count)
            np.testing.assert_array_equal(cols[:count],t)
        self.assertEqual(len(set(map(tuple,cols))),2970)
        j,r,k,s = cols.T
        self.assertTrue(np.all(((k==-1)&(s==0))|((j<k)&(s>0))))
        a = basis.dictionary(x,cols)
        q = np.random.default_rng(33).permutation(20)
        v = np.argsort(q)
        reindexed = np.array([(v[i],h,-1,0) if l<0 else
                              (v[i],h,v[l],z) if v[i]<v[l] else (v[l],z,v[i],h)
                              for i,h,l,z in cols])
        np.testing.assert_allclose(a,basis.dictionary(x[:,q],reindexed),atol=1e-13)
        grid, weights = np.polynomial.legendre.leggauss(9)
        x2 = 2.5*np.column_stack([np.repeat(grid,9),np.tile(grid,9)])
        full = np.column_stack([np.ones(81),basis.dictionary(x2,basis.indices(width=2))])
        np.testing.assert_allclose(full.T@(np.kron(weights,weights)[:,None]*full/4),
                                   np.eye(full.shape[1]),atol=1e-13)

    def test_high_order_nonhierarchical_round_trip(self):
        x = np.random.default_rng(42).uniform(-2.5,2.5,(350,2))
        t = basis.indices(width=2)
        a = basis.dictionary(x,t)
        ix = np.where(np.all(t==[0,1,1,5],axis=1))[0][0]
        y = 3.1-.7*a[:,ix]
        f = basis.Center.fit(a[:270],y[:270])
        b = np.linalg.lstsq(f.transform(a[:270]),y[:270]-f.intercept,rcond=None)[0]
        offset,beta = f.invert(b)
        self.assertAlmostEqual(offset,3.1)
        self.assertAlmostEqual(beta[ix],-.7)
        np.testing.assert_allclose(beta[np.arange(len(t))!=ix],0.,atol=1e-13)
        teacher = basis.Teacher(t,offset,beta)
        np.testing.assert_allclose(teacher(x[270:]),y[270:],atol=1e-13)
        self.assertAlmostEqual(teacher.energy[0,1],.49)

    def test_fold_isolation_and_ridge(self):
        rng = np.random.default_rng(65)
        data = design.generate("square",811,100)
        test = copy.deepcopy(data)
        test["groups"][:] = 19
        test["signal"][:] = 0
        test["y"][data["test"]] = 99
        f = basis.folds(100,811)
        self.assertEqual(np.bincount(f).tolist(),[20]*5)
        def run(obj, corrupt):
            idx = obj["train"]
            x,y = obj["X"][idx],obj["y"][idx].astype(float)
            if corrupt:
                x[f==0] *= .2
                y[f==0] += 100
            t = basis.indices(2)
            a = basis.dictionary(x,t)
            return est.fit_fold(a,y,t,811,0,np.where(f!=0)[0],np.where(f==0)[0],
                                {"P1":("1","2")})
        original = run(data,False)
        for other in (run(test,False),run(test,True)):
            for key in ("mean","scale","response","P11_b","P12_b"):
                np.testing.assert_array_equal(original[key],other[key])
        for n,p in [(23,64),(64,23)]:
            a,y = rng.normal(size=(n,p)),rng.normal(size=n)
            coef = est.ridge(a,y)
            for b,rho in zip(coef.T,est.RHO):
                np.testing.assert_allclose(a.T@(a@b-y)/n+rho*b,0.,atol=1.e-11)

    def test_event_group_and_ties(self):
        terms = np.array([(0,1,-1,0),(0,1,1,1),(0,2,1,1)])
        z = np.array([[1,1,1],[0,0,0],[1,1,1],[0,0,0]],bool)
        pip = z.mean(0)
        self.assertEqual(basis.groups(terms,pip)[0,0],.875)
        self.assertEqual(basis.groups(terms,pip)[0,1],.75)
        self.assertEqual(basis.groups(terms,pip,z)[0,1],.5)
        scores = {c:[1.] for c in est.CANDIDATES}
        self.assertEqual(est.choose(scores),("0",0))
        scores.update(joint=[.5,.5])
        scores["6"] = [.5]
        self.assertEqual(est.choose(scores),("joint",1))
        self.assertEqual(est.plan("6"),("1","2","3","4","6"))
        self.assertEqual(est.plan("joint"),("joint",))
        self.assertTrue(basis.Teacher(np.empty((0,4),int),1.,np.empty(0)).constant)


class GaussianEM(unittest.TestCase):
    def test_vem_replay_and_restart(self):
        rng = np.random.default_rng(999)
        x = rng.normal(size=(80,10))
        y = x[:,1]+rng.normal(size=80)
        ref = vem.reference(x,y)
        self.assertEqual((ref["em_iterations"],ref["restarts"]),(30,1))
        self.assertEqual(ref["optimizer"],"gaussian_Adam_variational_EM")
        for device in (["cpu","cuda"] if torch.cuda.is_available() else ["cpu"]):
            impl = vem.Engine(80,10,device)
            fit = impl.fit(x,y,None)
            for k in ("pip","mean_active","sd_active","slab_prior_var","pi_hat"):
                np.testing.assert_allclose(fit[k],ref[k],atol=.01)
            self.assertAlmostEqual(fit["neg_elbo_bound"],ref["neg_elbo_bound"],delta=.03)
            warm = vem.Engine(80,12,device)
            warm.initialize(np.column_stack((x,x[:, :2])),y,fit)
            np.testing.assert_array_equal(warm.theta.detach().cpu().numpy()[:,:10],fit["theta"])
            self.assertEqual(warm.i.item(),0)
            self.assertEqual(warm.pi.item(),fit["pi_hat"])
            np.testing.assert_array_equal(fit["theta"],impl.fit(x,y,None)["theta"])


if __name__=="__main__":
    unittest.main()
