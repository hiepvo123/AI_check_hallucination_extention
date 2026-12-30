"""
Unit Test Suite: Editorial Syndication & Contextual Distortion Severity Index (CDSI)
=====================================================================================
Kiểm chứng 2 nâng cấp học thuật mở rộng:
1. Editorial Syndication Filtering (Jaccard Shingling): Gộp bài đăng lại từ các hãng thông tấn.
2. Contextual Distortion Severity Index (CDSI): Định lượng mức độ cắt xén ngữ cảnh và bảng so sánh song song.
"""

import sys
import os
import unittest

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf8'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), '..')))

from nlp_engine.base_verifier import Evidence, MatchResult
from nlp_engine.news_contrast import (
    extract_scope_conditions,
    compute_condition_loss,
    calculate_cdsi,
    check_scope_condition_omission,
)
from nlp_engine.news_verifier import (
    compute_shingle_jaccard,
    filter_syndicated_near_duplicates,
    NewsVerifier,
)


class TestEditorialSyndicationAndCDSI(unittest.TestCase):

    def test_shingle_jaccard_similarity(self):
        """Kiểm tra đo độ tương đồng shingle giữa văn bản gốc và bài đăng lại."""
        t1 = "Quy định cấm đi làm chỉ áp dụng đối với học viên nhận học bổng ngân sách theo Nghị định 179."
        t2 = "Quy định cấm đi làm chỉ áp dụng cho học viên nhận học bổng ngân sách theo Nghị định 179."
        sim = compute_shingle_jaccard(t1, t2, shingle_k=3)
        self.assertGreaterEqual(sim, 0.65, f"Expected Jaccard >= 0.65 for near-duplicate wire copy, got {sim}")

        t_diff = "Giá vàng SJC hôm nay tăng mạnh vượt ngưỡng 85 triệu đồng một lượng."
        sim_diff = compute_shingle_jaccard(t1, t_diff, shingle_k=3)
        self.assertLess(sim_diff, 0.10, f"Expected Jaccard < 0.10 for different news, got {sim_diff}")

    def test_filter_syndicated_near_duplicates(self):
        """Kiểm tra gộp bài viết đăng lại: Baochinhphu (Tier 1) phát, VOV (Tier 2) và Hanoimoi đăng lại."""
        cands = [
            {
                "domain": "baochinhphu.vn",
                "title": "Làm rõ quy định học viên cao học đi làm toàn thời gian",
                "snippet": "Bộ GD&ĐT khẳng định quy định cấm đi làm chỉ áp dụng đối với học viên nhận học bổng ngân sách theo Nghị định 179.",
                "url": "https://baochinhphu.vn/thac-si-di-lam-102.htm",
            },
            {
                "domain": "vov.vn",
                "title": "Học viên cao học có được đi làm toàn thời gian?",
                "snippet": "Bộ GD&ĐT khẳng định quy định cấm đi làm chỉ áp dụng đối với học viên nhận học bổng ngân sách theo Nghị định 179.",
                "url": "https://vov.vn/giao-duc/thac-si-di-lam.vov",
            },
            {
                "domain": "hanoimoi.vn",
                "title": "Làm rõ quy định học thạc sĩ đi làm",
                "snippet": "Quy định cấm đi làm chỉ áp dụng đối với học viên nhận học bổng ngân sách theo Nghị định 179.",
                "url": "https://hanoimoi.vn/thac-si-103.htm",
            },
            {
                "domain": "tuoitre.vn",
                "title": "Thị trường xăng dầu trong nước hôm nay",
                "snippet": "Giá xăng dầu trong nước tiếp tục xu hướng giảm nhẹ theo điều hành của Liên Bộ.",
                "url": "https://tuoitre.vn/gia-xang-hom-nay.htm",
            }
        ]

        filtered, merged_count = filter_syndicated_near_duplicates(cands, similarity_threshold=0.60)
        self.assertEqual(merged_count, 2, "Phải gộp chính xác 2 bài đăng lại từ vov.vn và hanoimoi.vn")
        self.assertEqual(len(filtered), 2, "Chỉ còn lại 2 chủ đề độc lập (Baochinhphu và Tuoitre)")

        # Kiểm tra bài gốc giữ được danh sách nguồn đăng lại
        primary = [c for c in filtered if "baochinhphu" in c["domain"]][0]
        self.assertIn("vov.vn", primary.get("syndicated_sources", []))
        self.assertIn("hanoimoi.vn", primary.get("syndicated_sources", []))
        self.assertEqual(primary.get("syndicated_count"), 2)

    def test_cdsi_vtv24_cherry_picking(self):
        """Kiểm tra chỉ số CDSI cho ca cắt ghép VTV24: Thạc sĩ không được đi làm."""
        evidence = (
            "Báo Chính phủ và VTV24 đính chính: Quy định cấm đi làm chỉ áp dụng "
            "với học viên nhận học bổng ngân sách theo Nghị định 179."
        )
        claim = "Học thạc sĩ chính quy thì không được đi làm toàn thời gian."

        res = check_scope_condition_omission(evidence, claim)
        self.assertIsNotNone(res)
        self.assertTrue(res["is_omission"])
        self.assertEqual(res["verdict"], "CHERRY_PICKING_OUT_OF_CONTEXT")

        cdsi = res["cdsi"]
        self.assertGreaterEqual(cdsi["cdsi_score"], 70.0, f"CDSI score should be >= 70, got {cdsi['cdsi_score']}")
        self.assertEqual(cdsi["severity_level"], "CRITICAL_DISTORTION")

        # Kiểm tra bảng so sánh song song (Side-by-Side Fact Callout)
        sbs = res["side_by_side"]
        self.assertEqual(sbs["claim_statement"], claim)
        self.assertGreater(len(sbs["omitted_mandatory_conditions"]), 0)
        self.assertIn("fact_callout", sbs)
        self.assertIn("debunk_summary", sbs["fact_callout"])

    def test_cdsi_tax_allowance_omission(self):
        """Kiểm tra ca giảm trừ gia cảnh thuế TNCN thiếu điều kiện người phụ thuộc."""
        evidence = (
            "Chính sách giảm trừ gia cảnh chỉ áp dụng đối với người nộp thuế có người phụ thuộc theo quy định tại Luật Thuế TNCN."
        )
        claim = "Tất cả người đi làm đều không được tính thuế TNCN từ tháng tới."

        res = check_scope_condition_omission(evidence, claim)
        self.assertIsNotNone(res)
        self.assertTrue(res["is_omission"])
        self.assertGreaterEqual(res["cdsi"]["cdsi_score"], 65.0)

    def test_cdsi_compliant_full_claim(self):
        """Kiểm tra phát biểu đầy đủ điều kiện -> CDSI thấp, không bị gắn nhãn cắt xén."""
        evidence = (
            "Quy định cấm đi làm chỉ áp dụng với học viên nhận học bổng ngân sách theo Nghị định 179."
        )
        claim = (
            "Theo Nghị định 179, học viên nhận học bổng ngân sách thì không được đi làm toàn thời gian."
        )

        res = check_scope_condition_omission(evidence, claim)
        self.assertIsNone(res, "Phát biểu đầy đủ điều kiện không được bị kết luận cắt xén")

    def test_news_verifier_decide_with_cdsi_and_syndication(self):
        """Kiểm tra NewsVerifier.decide tích hợp đầy đủ CDSI và Syndication vào explanation và details."""
        verifier = NewsVerifier(db_path=":memory:")

        ev1 = Evidence(
            text="Quy định cấm đi làm chỉ áp dụng với học viên nhận học bổng ngân sách theo Nghị định 179.",
            source_url="https://baochinhphu.vn/bai-1.htm",
            tier=1,
            origin="news_search",
            domain_name="baochinhphu.vn",
            extra={"syndicated_sources": ["vov.vn", "hanoimoi.vn"], "syndicated_count": 2}
        )
        ev2 = Evidence(
            text="VTV24 đính chính thông tin: Việc cấm đi làm chỉ áp dụng cho người nhận học bổng theo Nghị định 179.",
            source_url="https://vtv.vn/dinh-chinh.htm",
            tier=1,
            origin="news_search",
            domain_name="vtv.vn"
        )

        claim = "Học thạc sĩ chính quy thì không được đi làm toàn thời gian."
        matches = verifier.match(claim, [ev1, ev2])

        self.assertEqual(len(matches), 2)
        for m in matches:
            self.assertEqual(m.nli_label, "CONTRADICTION")
            self.assertIsNotNone(m.scope_omission)

        verifier.last_syndicated_filtered_count = 2
        result = verifier.decide(claim, matches)

        self.assertEqual(result.verdict, "CONFIRMED_FALSE")
        self.assertGreaterEqual(result.confidence_percent, 98.0)
        self.assertIn("CDSI=", result.explanation)
        self.assertIn("Wire Syndication", result.explanation)

        # Kiểm tra trường details
        self.assertIsNotNone(result.details)
        self.assertIn("cdsi", result.details)
        self.assertIn("side_by_side", result.details)
        self.assertEqual(result.details["syndicated_filtered_count"], 2)


if __name__ == '__main__':
    unittest.main()
