import unittest

from effgs_stop import EffGSPlateau, effgs_stop_reason


class TestPlateau(unittest.TestCase):
    def series(self, values):
        rule = EffGSPlateau()
        return [rule.update(30000 + 500 * i, y) for i, y in enumerate(values)]

    def test_flat(self):
        self.assertEqual(self.series([30, 30.01, 30, 30.01]), [False, False, False, True])

    def test_trends(self):
        for d in [0.04, -0.04]:
            self.assertFalse(any(self.series([30 + d * i for i in range(30)])))

    def test_oscillation(self):
        self.assertFalse(any(self.series([30, 30.2, 30.2, 30])))

    def test_prune(self):
        p = EffGSPlateau()
        self.assertEqual(
            [p.update(i, 30 if i != 1500 else 29, reset=i == 1500) for i in range(0, 3501, 500)],
            [False] * 7 + [True],
        )

    def test_units(self):
        rule = EffGSPlateau()
        for t in (0, 500, 1000, 1500):
            rule.update(t, 30 + t * 0.00002)
        self.assertAlmostEqual(rule.slope, 0.02)

    def test_safety_cap(self):
        self.assertEqual(effgs_stop_reason(False, 80000, None), "continue")
        self.assertEqual(effgs_stop_reason(False, 60000, 60000), "cap")
        self.assertEqual(effgs_stop_reason(True, 33001, None), "plateau")

    def test_invalid(self):
        with self.assertRaises(ValueError):
            EffGSPlateau().update(1, float("nan"))
