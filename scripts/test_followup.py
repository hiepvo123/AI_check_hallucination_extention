import unittest
from evaluate_pipeline import NODE
from nlp_engine.computational_verifier import ComputationalProofEngine
from nlp_engine.formula_equivalence import extract_equation, equations_equivalent
from nlp_engine.vn_hierarchical_decomposer import decompose_and_pinpoint_vietnamese_claim as decompose


class Followup(unittest.TestCase):
    def test_prose(self):
        self.assertEqual(extract_equation("Với mọi x ta có sin(x) = 1"), ("sin(x)", "1"))
        self.assertIsNone(equations_equivalent(("y", "sin(x) có giá trị lớn nhất bằng 2"), ("y", "x")))

    def test_scope(self):
        check = ComputationalProofEngine()._verify_trigonometry
        self.assertIsNone(check("Trên [0, 1], hàm số y = cos(x) có giá trị nhỏ nhất bằng 0."))
        self.assertIsNone(check("Đạo hàm của sin là (cos(x))' = sin(x)."))
        self.assertEqual(check("Trên R, y = sin(x) có giá trị nhỏ nhất bằng -1.")["verdict"], "CONFIRMED_TRUE")
        self.assertEqual(check("(sin(x))' = -cos(x)")["verdict"], "CONFIRMED_FALSE")

    def test_no_support(self):
        out = decompose("", "Hôm nay trời đẹp.")
        self.assertEqual(out["propositions"][0]["evidence_verdict"], "UNKNOWN")
        self.assertEqual(out["unknown_weight_pct"], 100)

    def test_aligned_rates(self):
        text = "Tỷ lệ tăng 4%, trong khi chỉ số tiêu dùng tăng 8%."
        out = decompose(text.replace("8%", "3%"), text)
        edits = out["minimum_edit_repair"]["edits_applied"]
        self.assertEqual([e["wrong_span"] for e in edits], ["8%"])


if __name__ == "__main__":
    unittest.main()
