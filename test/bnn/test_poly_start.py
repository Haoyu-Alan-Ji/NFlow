import unittest
import numpy as np
import torch

from experiments.bnn.poly_transfer import basis, common as c, formal, starts


class LockedStart(unittest.TestCase):
    def test_separate_function_equivalence(self):
        rng = np.random.default_rng(800)
        x = rng.uniform(-2.5,2.5,(100,20)).astype(np.float32)
        y = rng.normal(size=100).astype(np.float32)
        device="cuda" if torch.cuda.is_available() else "cpu"
        if device=="cpu":
            torch.set_num_threads(4)
        teacher = basis.Teacher(np.array([[0,2,-1,0],[0,1,1,1]]),.18,np.array([.5,-.3]))
        a = starts.prepare(x,y,811,teacher,ablate=True,device=device)
        b = formal.prepare(x,y,811,teacher,device=device)
        for k in ("B0","B2","B2_loss","B2_pred","check_x","check_y"):
            np.testing.assert_array_equal(a[k],b[k])
        self.assertEqual(b["structure_s"],0.)
        teach0 = basis.Teacher(np.empty((0,4),dtype=int),1.,np.empty(0))
        b0 = formal.prepare(x,y,811,teach0,device=device)
        self.assertTrue(b0["fallback"])
        np.testing.assert_array_equal(b0["B2"],a["B0"])
        self.assertEqual([k for k,v in formal.COMPARISONS.items() if v[1]=="B2"],
                         ["N2","N6","N3","N5","N7","N9"])
        self.assertEqual(len(list(c.cases("formal"))),120)
