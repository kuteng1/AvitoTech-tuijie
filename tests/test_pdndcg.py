import math
import unittest

import numpy as np

from avito_5090.pdndcg import aggregate, dcg30, feed_metrics, idcg30, ranks


class RankConvention(unittest.TestCase):
    def test_rank_is_one_based_and_ties_put_negatives_first(self):
        # Official order: equal scores -> label 0 before label 1.
        labels = np.array([1, 0, 1])
        scores = np.array([0.5, 0.5, 0.9])
        np.testing.assert_array_equal(ranks(labels, scores), [3, 2, 1])

    def test_dcg30_truncates_the_tail_to_zero(self):
        self.assertAlmostEqual(float(dcg30(1)), 1.0)
        self.assertAlmostEqual(float(dcg30(5)), 1 / math.log2(6))
        self.assertAlmostEqual(float(dcg30(30)), 1 / math.log2(31))
        self.assertEqual(float(dcg30(31)), 0.0)
        self.assertEqual(float(dcg30(255)), 0.0)


class UserTable(unittest.TestCase):
    """Reproduce the gain table the user specified."""

    def gain(self, ref_rank, new_rank, m=1):
        # Feed with one positive at ref_rank and one at new_rank; pad to 255 candidates.
        size = 255
        labels = np.zeros(size, dtype=int)
        labels[0] = 1
        ref = -np.arange(size, dtype=float)      # candidate 0 ranked 1st by default
        new = -np.arange(size, dtype=float)
        ref[0], ref[ref_rank - 1] = ref[ref_rank - 1], ref[0]
        new[0], new[new_rank - 1] = new[new_rank - 1], new[0]
        fed = feed_metrics(labels, ref, new)
        self.assertEqual(fed["positives"], m)
        return fed

    def test_255_to_1_earns_full_rank1_gain(self):
        fed = self.gain(255, 1)
        self.assertAlmostEqual(fed["gain"], 1.0)
        self.assertAlmostEqual(fed["p_delta"], 1.0)
        self.assertEqual(fed["rescued"], 1)
        self.assertEqual(fed["blind"], 1)

    def test_100_to_1_and_31_to_1_are_also_full(self):
        for ref_rank in (100, 31):
            fed = self.gain(ref_rank, 1)
            self.assertAlmostEqual(fed["gain"], 1.0, msg=f"ref {ref_rank}")
            self.assertEqual(fed["rescued"], 1)

    def test_partial_rescues_match_dcg30_of_the_new_rank(self):
        for new_rank, expected in ((5, 1 / math.log2(6)), (10, 1 / math.log2(11)), (30, 1 / math.log2(31))):
            fed = self.gain(255, new_rank)
            self.assertAlmostEqual(fed["gain"], expected, places=12)
            self.assertEqual(fed["rescued"], 1)

    def test_decline_contributes_zero(self):
        fed = self.gain(1, 100)
        self.assertEqual(fed["gain"], 0.0)
        self.assertEqual(fed["p_delta"], 0.0)
        self.assertEqual(fed["rescued"], 0)

    def test_still_inside_top30_but_worse_is_zero(self):
        fed = self.gain(20, 25)
        self.assertEqual(fed["gain"], 0.0)

    def test_improvement_inside_top30_is_a_difference_of_dcg(self):
        fed = self.gain(20, 5)
        self.assertAlmostEqual(fed["gain"], 1 / math.log2(6) - 1 / math.log2(21), places=12)
        self.assertEqual(fed["rescued"], 0)

    def test_three_positive_example_from_the_user(self):
        # A: 2 -> 50 (ignored), B: 80 -> 8, C: 255 -> 1
        size = 255
        labels = np.zeros(size, dtype=int)
        labels[[0, 1, 2]] = 1                     # A, B, C

        def build(placement):
            """placement: {candidate: 1-based rank}; negatives fill remaining ranks."""
            ranks_left = [r for r in range(1, size + 1) if r not in placement.values()]
            scores = np.zeros(size, dtype=float)
            for candidate, rank in placement.items():
                scores[candidate] = -float(rank)
            for i in range(3, size):
                scores[i] = -float(ranks_left.pop(0))
            return scores

        ref = build({0: 2, 1: 80, 2: 255})
        new = build({0: 50, 1: 8, 2: 1})
        fed = feed_metrics(labels, ref, new)
        self.assertEqual(fed["positives"], 3)
        self.assertEqual(fed["blind"], 2)          # B(80) and C(255) were outside ref top30
        self.assertEqual(fed["rescued"], 2)        # both come back inside new top30
        self.assertAlmostEqual(fed["gain"], 1 / math.log2(9) + 1.0, places=12)
        expected_idcg = 1.0 + 1 / math.log2(3) + 1 / math.log2(4)
        self.assertAlmostEqual(fed["idcg"], expected_idcg, places=12)
        self.assertAlmostEqual(fed["p_delta"], (1 / math.log2(9) + 1.0) / expected_idcg, places=12)


class Aggregation(unittest.TestCase):
    def test_feed_equal_mean_and_rescue_rate(self):
        a = {"positives": 1, "gain": 1.0, "idcg": 1.0, "p_delta": 1.0, "blind": 1, "rescued": 1,
             "ref_top30_positives": 0, "new_top30_positives": 1}
        b = {"positives": 1, "gain": 0.0, "idcg": 1.0, "p_delta": 0.0, "blind": 1, "rescued": 0,
             "ref_top30_positives": 0, "new_top30_positives": 0}
        c = {"positives": 0, "gain": 0.0, "idcg": 0.0, "p_delta": None, "blind": 0, "rescued": 0,
             "ref_top30_positives": 0, "new_top30_positives": 0}
        out = aggregate([a, b, c], bootstrap=200)
        self.assertAlmostEqual(out["p_delta_ndcg30"], 0.5)
        self.assertEqual(out["feeds"], 2)
        self.assertEqual(out["feeds_without_positives"], 1)
        self.assertAlmostEqual(out["rescue_at_30"], 0.5)
        self.assertEqual(out["feeds_with_any_rescue"], 1)
        self.assertEqual(len(out["bootstrap_95ci"]), 2)
        self.assertLessEqual(out["bootstrap_95ci"][0], out["bootstrap_95ci"][1])

    def test_idcg_uses_minus_thirty(self):
        self.assertAlmostEqual(idcg30(0), 0.0)
        self.assertAlmostEqual(idcg30(2), 1.0 + 1 / math.log2(3))
        self.assertAlmostEqual(idcg30(40), idcg30(30))


if __name__ == "__main__":
    unittest.main()
