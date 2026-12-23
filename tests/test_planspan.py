import unittest
from fractions import Fraction as F

from planspan.core import (CANONICAL, TWO_PHASE, TWO_PHASE_REVERSED,
                           best_fixed, cue_policy, estimation_error,
                           fixed_horizon, optimal_policy,
                           success_by_queries, wager, wager_threshold)


def pct(p):
    return round(float(p) * 100, 2)


class TestFixedHorizon(unittest.TestCase):
    def test_no_disruption_shortest_wins(self):
        # d=0, staleness slope > 0: success strictly falls with h.
        successes = [fixed_horizon(CANONICAL, h, F(0))[0]
                     for h in [1, 2, 3, 4, 6, 8, 12, 24]]
        self.assertEqual(successes, sorted(successes, reverse=True))
        self.assertEqual(pct(successes[0]), 88.67)

    def test_small_disruption_moves_optimum(self):
        h, s, q = best_fixed(CANONICAL, F(1, 100))
        self.assertEqual((h, q), (3, 8))
        self.assertEqual(pct(s), 77.80)
        # h=1 pays 23 disruption draws and loses despite freshest plans.
        self.assertEqual(pct(fixed_horizon(CANONICAL, 1, F(1, 100))[0]),
                         70.37)

    def test_optimum_grows_with_disruption(self):
        optima = [best_fixed(CANONICAL, d)[0]
                  for d in [F(0), F(1, 100), F(1, 50), F(3, 100),
                            F(1, 20), F(1, 10)]]
        self.assertEqual(optima, [1, 3, 4, 5, 6, 8])

    def test_flat_hazard_longest_wins(self):
        # b=0: staleness never bites, only disruption matters.
        s, q, horizons = optimal_policy([(24, F(1, 200), F(0))], F(1, 50))
        self.assertEqual((q, horizons), (1, (24,)))
        self.assertEqual(pct(s), 88.67)


class TestAdaptiveDP(unittest.TestCase):
    def test_two_phase_dominates_best_fixed(self):
        bh, bs, bq = best_fixed(TWO_PHASE, F(3, 100))
        s, q, horizons = optimal_policy(TWO_PHASE, F(3, 100))
        self.assertEqual((bh, bq), (2, 12))
        self.assertEqual(pct(bs), 49.20)
        self.assertEqual(pct(s), 56.42)
        self.assertEqual(q, 10)
        self.assertEqual(horizons, (8, 8) + (1,) * 8)

    def test_order_matters(self):
        # Same phases reversed: adaptive still gains success but now
        # spends MORE queries than the best fixed horizon.
        bh, bs, bq = best_fixed(TWO_PHASE_REVERSED, F(3, 100))
        s, q, horizons = optimal_policy(TWO_PHASE_REVERSED, F(3, 100))
        self.assertEqual((bh, bq), (3, 8))
        self.assertEqual(pct(s), 57.70)
        self.assertEqual(q, 9)
        self.assertGreater(q, bq)

    def test_no_disruption_dp_is_all_ones(self):
        s, q, horizons = optimal_policy(TWO_PHASE, F(0))
        self.assertEqual(q, 24)
        self.assertTrue(all(h == 1 for h in horizons))
        self.assertEqual(pct(s), 78.52)

    def test_dp_never_worse_than_fixed(self):
        for d in [F(0), F(1, 100), F(3, 100), F(1, 20)]:
            _, fs, _ = best_fixed(TWO_PHASE, d)
            s, _, _ = optimal_policy(TWO_PHASE, d)
            self.assertGreaterEqual(s, fs)

    def test_success_hump_in_query_count(self):
        # More queries than the optimum actively hurts (disruption).
        par = success_by_queries(TWO_PHASE, F(3, 100))
        self.assertEqual(pct(par[10]), 56.42)
        self.assertLess(par[14], par[10])
        self.assertLess(par[6], par[10])
        self.assertEqual(max(par, key=lambda q: par[q]), 10)


class TestWager(unittest.TestCase):
    def test_threshold(self):
        p_star = wager_threshold(8, 1)
        self.assertAlmostEqual(float(p_star), 0.8014, places=4)
        w = wager(p_star, horizons=(1, 8))
        self.assertEqual(w[1][0], w[8][0])

    def test_intermediate_horizon_dominates_wide_range(self):
        wins = {}
        for i in range(101):
            w = wager(F(i, 100))
            best = max(w, key=lambda h: w[h][0])
            wins[best] = wins.get(best, 0) + 1
        self.assertEqual(wins, {1: 33, 2: 50, 4: 16, 8: 2})

    def test_best_h_by_p(self):
        best = [max(wager(F(i, 10)), key=lambda h: wager(F(i, 10))[h][0])
                for i in range(11)]
        self.assertEqual(best, [1, 1, 1, 1, 2, 2, 2, 2, 2, 4, 8])


class TestCueHeuristic(unittest.TestCase):
    def test_cue_needs_high_accuracy(self):
        bf = max(wager(F(1, 2)).values(), key=lambda x: x[0])[0]
        self.assertEqual(pct(bf), 80.38)
        self.assertLess(cue_policy(F(4, 5), F(4, 5))[0], bf)
        self.assertGreater(cue_policy(F(9, 10), F(9, 10))[0], bf)
        self.assertEqual(pct(cue_policy(F(1), F(1))[0]), 83.63)

    def test_cue_census(self):
        bf = max(wager(F(1, 2)).values(), key=lambda x: x[0])[0]
        worse = sum(1 for si in range(11) for pi in range(11)
                    if cue_policy(F(si, 10), F(pi, 10))[0] < bf)
        self.assertEqual(worse, 111)


class TestQueryCost(unittest.TestCase):
    def test_lambda_thresholds(self):
        vals = {h: fixed_horizon(CANONICAL, h, F(1, 50))
                for h in range(1, 25)}
        lam45 = (vals[4][0] - vals[5][0]) / (vals[4][1] - vals[5][1])
        self.assertAlmostEqual(float(lam45), 0.00371, places=5)
        for lam, expected_h in [(F(0), 4), (F(1, 200), 5),
                                (F(1, 50), 6)]:
            bh = max(vals, key=lambda h: vals[h][0] - lam * vals[h][1])
            self.assertEqual(bh, expected_h)


class TestLearningAndShift(unittest.TestCase):
    def test_estimation_far_from_threshold(self):
        wrong, regret = estimation_error(F(1, 2), 40)
        self.assertEqual(pct(wrong), 5.05)
        self.assertAlmostEqual(float(regret * 100), 0.766, places=3)

    def test_estimation_near_threshold_stays_wrong(self):
        # Success gap only 2.58pp: 8x data barely moves P(wrong).
        wrong5, _ = estimation_error(F(3, 4), 5)
        wrong40, regret40 = estimation_error(F(3, 4), 40)
        self.assertEqual(pct(wrong5), 30.36)
        self.assertEqual(pct(wrong40), 33.42)
        self.assertAlmostEqual(float(regret40 * 100), 0.865, places=3)

    def test_regime_shift_census(self):
        suboptimal = 0
        for ti in range(11):
            w_train = wager(F(ti, 10))
            h = max(w_train, key=lambda x: w_train[x][0])
            for ei in range(11):
                w_test = wager(F(ei, 10))
                if w_test[h][0] < max(v[0] for v in w_test.values()):
                    suboptimal += 1
        self.assertEqual(suboptimal, 78)


if __name__ == "__main__":
    unittest.main()
