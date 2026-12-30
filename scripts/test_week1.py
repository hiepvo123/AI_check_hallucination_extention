import unittest
from compound_metrics import localization, audit
from evaluate_pipeline import stats


class Metrics(unittest.TestCase):
    case = dict(id="x", claim="a b c d", target_wrong_span="b c", compound_type="mixed")

    def score(self, *pairs):
        return localization(self.case, [dict(start=a,end=b) for a,b in pairs])

    def test_exact(self):
        self.assertTrue(self.score((2,5))["exact"])

    def test_different_or_absent(self):
        self.assertFalse(self.score((0,1))["exact"])
        self.assertEqual(self.score()["f1"],0)

    def test_partial(self):
        self.assertAlmostEqual(self.score((2,3))["f1"],2/3)

    def test_extra(self):
        result = self.score((2,5),(6,7))
        self.assertFalse(result["exact"])
        self.assertAlmostEqual(result["iou"],2/3)

    def test_missing_is_not_true(self):
        result = audit([self.case], {"x":dict(verdict="CONFIRMED_TRUE")})
        self.assertIsNone(result["mean_sw_factscore_by_type"]["mixed"])
        self.assertEqual(result["sw_missing"],1)

    def test_latency(self):
        rows = [dict(total_ms=i, route_ms=i, verify_including_retrieval_ms=0) for i in range(1,21)]
        self.assertEqual(stats(rows)["total_ms"],dict(mean=10.5,p50=10.5,p95=19))


if __name__ == "__main__":
    unittest.main()
