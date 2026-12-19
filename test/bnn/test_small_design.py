import unittest

import numpy as np
from scipy.special import sici

from experiments.bnn.small_n.design import SHAPES, generate, moments, truth


class SmallDesign(unittest.TestCase):
    def test_population_scales(self):
        a = 2.5
        # E[cos(tXZ)] = Si(t a²)/(t a²) for independent symmetric uniforms.
        c, c2 = np.sin(a)/a, np.sin(2*a)/(2*a)
        h, h2 = sici(a*a)[0]/a**2, sici(2*a*a)[0]/(2*a*a)
        expected = {
            "linear": (0, a**2/3),
            "square": (a**2/3, a**4*(1/5 - 1/9)),
            "cubic": (0, a**6/7),
            "poly": (0, a**6/7 - 6*a**4/5 + 3*a**2),
            "relu": (a/4, a**2*(1/6 - 1/16)),
            "sine": (0, (1-c2)/2),
            "cosine": (c, (1+c2)/2 - c*c),
            "product": (0, a**4/9),
            "sin_product": (0, (1-h2)/2),
            "cos_product": (h, (1+h2)/2 - h*h),
        }
        for name in SHAPES["A1"]:
            np.testing.assert_allclose(moments(name), expected[name], atol=1e-13, rtol=1e-13)
        x = np.array([-1., 0., 1.])
        np.testing.assert_allclose(truth("relu", x),
                                   1.5*(np.maximum(x, 0)-a/4)/np.sqrt(expected["relu"][1]))
        np.testing.assert_allclose(truth("cos_product", x, 2.),
                                   1.5*(np.cos(2*x)-h)/np.sqrt(expected["cos_product"][1]))

    def test_raw_design_and_split(self):
        reference = generate("A2", "linear", 73)
        columns = reference["active"]
        for stage, p in (("A1", 6), ("A2", 20), ("A3", 50), ("B", 20)):
            for shape in SHAPES[stage]:
                d = generate(stage, shape, 73)
                self.assertEqual(d["X"].shape, (125, p))
                self.assertLessEqual(np.max(np.abs(d["X"])), 2.5)
                np.testing.assert_array_equal(d["X"][:, :20], reference["X"][:, :p])
                for key in ("noise", "train", "test"):
                    np.testing.assert_array_equal(d[key], reference[key])
                self.assertEqual((len(d["train"]), len(d["test"])), (100, 25))
                np.testing.assert_array_equal(np.sort(np.r_[d["train"], d["test"]]), np.arange(125))
                np.testing.assert_array_equal(np.sort(d["permutation"]), np.arange(p))
                arity = 2 if "product" in shape else 1
                if stage == "A1":
                    columns_a1 = generate("A1", "product", 73)["active"]
                    np.testing.assert_array_equal(d["active"], columns_a1[:arity])
                    k, component_var = 1, 2.25
                else:
                    np.testing.assert_array_equal(d["active"], columns)
                    k, component_var = (5, .45) if arity == 2 else (10, .225)
                np.testing.assert_array_equal(d["groups"], d["active"].reshape(k, arity))
                self.assertEqual(len(np.unique(d["active"])), k*arity)
                self.assertEqual(d["population_component_var"], component_var)
                self.assertEqual(k*component_var, d["population_var"])
                for j, group in enumerate(d["groups"]):
                    part = truth(shape, *d["X"][:, group].T) / np.sqrt(k)
                    np.testing.assert_allclose(d["parts"][:, j], part, atol=1e-14, rtol=0)
                np.testing.assert_array_equal(d["parts"].sum(1).astype(np.float32), d["signal"])
                np.testing.assert_array_equal((d["signal"] + d["noise"]).astype(np.float32), d["y"])

    def test_only_extra_noise_columns_change(self):
        for seed in (73, 74):
            for shape in SHAPES["A3"]:
                d, e = generate("A2", shape, seed), generate("A3", shape, seed)
                np.testing.assert_array_equal(e["X"][:, :20], d["X"])
                for key in ("active", "groups", "parts", "signal", "y", "noise", "train", "test"):
                    np.testing.assert_array_equal(d[key], e[key])
                extra = np.random.default_rng(seed + 40000).uniform(-2.5, 2.5, (125, 30))
                np.testing.assert_array_equal(e["X"][:, 20:], extra.astype(np.float32))
        with self.assertRaises(ValueError):
            generate("A3", "linear", 73)
