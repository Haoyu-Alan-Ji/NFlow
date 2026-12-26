"""Pre-specified search size, union, tie-breaking, feasibility and fallback."""
import unittest

from experiments.bnn.persistent_cp import selection as s


def row(order, start, mode, r2, tpr=.8, fp=4., failed=0):
    return dict(order=order, **s.spec(start, mode), r2=r2, tpr=tpr, fp=fp, hidden=15.,
                train_s=12., failures=failed)


class Selection(unittest.TestCase):
    def test_candidates(self):
        self.assertEqual(len(s.FIRST), 30)
        first = [row(i, s.pos(r), r["mode"], i if r["mode"] == "ordinary" else -i)
                 for i, r in enumerate(s.FIRST)]
        second = s.second(first)
        self.assertEqual(len(second), 40)
        self.assertEqual(sum(r in s.FIRST for r in second), 8)
        self.assertEqual(sum(r["advanced"] for r in first), 4)
        grid = s.review([row(i, s.pos(r), r["mode"], i if r["mode"] == "ordinary" else -i)
                         for i, r in enumerate(second)])
        self.assertEqual(len(grid), 12)
        self.assertIn(s.BASE, grid)
        self.assertEqual(len(s.formal(s.BASE)), 4)
        self.assertEqual(len(s.formal(s.spec((0., .3, .5), "unit"))), 5)

    def test_joint_requirement(self):
        rows = [row(0, s.ZERO, "ordinary", .4), row(1, s.ZERO, "full", .9, fp=5.),
                row(2, s.ZERO, "short", .6, tpr=.7), row(3, s.ZERO, "unit", .8, failed=1)]
        self.assertEqual(s.select(rows)[0], s.BASE)
        self.assertEqual([r["eligible"] for r in rows], [1, 0, 0, 0])
        rows[1].update(fp=4., r2=.4)
        self.assertEqual(s.select(rows)[0], s.BASE)
        rows[1].update(r2=.5)
        self.assertEqual(s.select(rows)[0]["mode"], "full")

    def test_ties_and_failures(self):
        rows = [row(0, s.ZERO, "ordinary", .1), row(1, s.ZERO, "unit", .4),
                row(2, s.ZERO, "short", .4), row(3, s.ZERO, "full", .4)]
        self.assertEqual(s.select(rows)[0]["mode"], "unit")
        rows[2]["train_s"] = 10.
        self.assertEqual(s.select(rows)[0]["mode"], "short")
        rows[3]["hidden"] = 10.
        self.assertEqual(s.select(rows)[0]["mode"], "full")
        rows[1]["fp"] = 3
        self.assertEqual(s.select(rows)[0]["mode"], "unit")
        rows[0]["failures"] = 1
        with self.assertRaises(ArithmeticError):
            s.select(rows)
        self.assertEqual(s.select(rows, True)[0]["mode"], "unit")
        for r in rows:
            r.update(failures=1)
        with self.assertRaises(ArithmeticError):
            s.select(rows, True)
