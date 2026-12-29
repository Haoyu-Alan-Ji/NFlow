"""CPU study costs and distinction between observed and A-selected hits."""
import unittest
from unittest.mock import patch

from experiments.bnn.u_init import analysis, design, report, selection, stats
from test.bnn.test_u_init_analysis import payload, synthetic


class CpuReport(unittest.TestCase):
    def test_costs_and_missed_hit(self):
        tasks = design.tasks([design.osc()], "confirm")[:10]
        rows = [dict(synthetic(t,"confirm"), cpu_threads=4, peak_rss_mb=842., cpu_model="Zen",
                     device="cpu") for t in tasks]
        rows[0]["mse_a"] = .01
        plans = {"confirm":dict(tasks=tasks)}
        costs = tuple(dict.fromkeys((*stats.COSTS, "attempt_thread_hours")))
        with patch.object(analysis, "CPU", True), patch.object(stats, "COSTS", costs):
            runs = [analysis.score(row) for row in payload(rows)]
            locks = stats.verify(runs, selection.choose(rows), plans)
            billed, = analysis._costs(runs, plans)
            self.assertEqual(billed["cpu_models"], "Zen")
            self.assertEqual(billed["peak_rss_mb"], 842.)
            self.assertAlmostEqual(billed["attempt_thread_hours"], 80/3600)
            overview, *_ = stats.budgets(runs,locks)
            best = next(r for r in overview if r["mode"]=="best10")
            self.assertEqual((best["any_corrected_n"], best["corrected_n"], best["missed_corrected_n"]),
                             (1,0,1))
            self.assertAlmostEqual(best["attempt_thread_hours"],80/3600)

    def test_cpu_evidence(self):
        obs = {("U0-L0","single"):dict(corrected_n=13),
               ("U0-L0","best10"):dict(any_corrected_n=8, corrected_n=6, missed_corrected_n=1,
                                        unknown_n=2,unknown_with_corrected_n=1,attempt_thread_hours=3.)}
        decisions = dict(u4="U4a",u_star="U1",l_star="L3")
        pairs = []
        for configs,modes in stats.comparisons(decisions):
            if modes!=("best10","best10"):
                continue
            p = dict(contrast=" vs ".join(configs),mode="best10",reference_mode="best10",
                     corrected_rescued=2,corrected_lost=1,corrected_unknown=2,
                     r2_n_data=8,corrected_common=4,delta_corrected_common_r2=.04)
            for key in ("any_corrected","corrected","r2"):
                p.update({"delta_"+key:.1,key+"_lo":-.2,key+"_hi":.3})
            pairs.append(p)
        lines,memory = [],[]
        report.cpu_summary(lines,memory,decisions,obs,pairs,dict(attempt_thread_hours=50.))
        for doc in (lines,memory):
            self.assertIn("不能保证", "\n".join(doc))
            self.assertIn("U0-L0 | 13 | 8 | 6 | 1 | 2", "\n".join(doc))
            self.assertIn("20x40-H1 − 20x40-H0","\n".join(doc))
        self.assertIn("共同成功 4 对的 ΔR² 为 0.0400","\n".join(memory))
        obs["U0-L0","best10"]["unknown_with_corrected_n"]=0
        with self.assertRaises(ValueError):
            report.cpu_summary([],[],decisions,obs,pairs,dict(attempt_thread_hours=50.))


if __name__ == "__main__":
    unittest.main()
