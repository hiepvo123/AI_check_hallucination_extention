import tempfile
import unittest
from datetime import datetime, timezone, timedelta
from unittest.mock import patch
from evaluate_pipeline import NODE
from nlp_engine.temporal_validity import vn_time, extract_temporal_anchor, evidence_cutoff
from nlp_engine.news_verifier import NewsVerifier, _extract_published_at
from nlp_engine.base_verifier import MatchResult, Evidence
from nlp_engine.news_feed import parse_feed
from nlp_engine import hybrid_news


class NewsTime(unittest.TestCase):
    ref = datetime(2027, 1, 1, 1, 10)

    def test_rollover(self):
        stamp = datetime(2026, 12, 31, 18, 10, tzinfo=timezone.utc)
        self.assertEqual(vn_time(stamp), self.ref)
        self.assertEqual(_extract_published_at("", "", stamp.isoformat()), self.ref)
        for phrase in ("hôm qua", "ngày 31/12", "ngày 31 tháng 12"):
            self.assertEqual(str(extract_temporal_anchor(phrase, stamp).exact_date), "2026-12-31")

    def test_anchor_priority(self):
        from nlp_engine.temporal_validity import compare_temporal_epochs
        morning = extract_temporal_anchor("lúc 9h ngày 1/1/2027")
        later = extract_temporal_anchor("lúc 16 giờ", self.ref)
        self.assertEqual(compare_temporal_epochs(morning,later)[0], "NEWER_EVIDENCE")
        self.assertIsNone(_extract_published_at("", "Có hiệu lực từ ngày 12/12/2026", None))
        a = extract_temporal_anchor("Đăng ngày 01/12/2026, có hiệu lực từ 15h30 ngày 02/12/2026")
        self.assertEqual(a.resolved_datetime, datetime(2026,12,2,15,30))
        self.assertEqual(extract_temporal_anchor("2026-12-31T18:10:00Z").resolved_datetime, self.ref)
        self.assertIsNone(extract_temporal_anchor("ngày 31/02/2026").exact_date)
        self.assertIsNone(extract_temporal_anchor("Tỷ lệ 1/2").exact_date)

    def test_tuoitre_month_day(self):
        raw = """<rss><channel><item><title>Kiểm tra quy tắc ngày tháng</title>
            <link>https://tuoitre.vn/example</link><description>Thông tin trong nước</description>
            <pubDate>12/11/2026 11:32:00 AM</pubDate></item></channel></rss>"""
        row, = parse_feed(raw.encode(), "https://tuoitre.vn/rss/kinh-doanh.rss", self.ref)
        self.assertEqual(row["published_at"], "2026-12-11T11:32:00")

    def test_future_and_effective_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            v = NewsVerifier(tmp + "/test.db")
            a = extract_temporal_anchor("giá xăng lúc 15h ngày 30/12/2026", self.ref)
            upper = evidence_cutoff(a, self.ref)
            def match(text, stamp):
                return MatchResult(Evidence(text, None, 1, "test", published_at=stamp), "ENTAILMENT", .9)
            relevant = match("giá xăng", upper)
            future = match("giá xăng", upper+timedelta(minutes=1))
            delayed = match("áp dụng từ 16h ngày 30/12/2026", upper-timedelta(hours=1))
            self.assertEqual(v._filter_superseded_evidence([future, relevant, delayed], self.ref, a), [relevant])

    def test_temporal_retrieval(self):
        from collections import Counter
        claim = "giá xăng dầu biến động hôm qua"
        rows = [(dict(domain="tuoitre.vn",url=f"https://tuoitre.vn/{i}",text=claim,
                      published_at=d,fetched_at=d),Counter(hybrid_news.tokens(claim)))
                for i,d in enumerate(("2026-12-31T23:00:00","2027-01-01T00:01:00"))]
        with patch.object(hybrid_news,"index",return_value=rows),patch.object(hybrid_news,"encoder",return_value=None):
            ev, = hybrid_news.retrieve(claim,lambda _:1,48,self.ref)
            self.assertEqual(ev.source_url,"https://tuoitre.vn/0")


if __name__ == "__main__":
    unittest.main()
