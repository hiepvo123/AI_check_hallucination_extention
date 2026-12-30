import tempfile
import unittest
from unittest.mock import Mock

from evaluate_pipeline import NODE
from nlp_engine.local_references import lookup, passages, DECREE
from nlp_engine.law_verifier import LawVerifier
from nlp_engine.search_backends import SearchCandidate


class Retrieval(unittest.TestCase):
    def test_penalty_not_used_as_search_key(self):
        for vehicle, expected in [("xe máy", "4.000.000"), ("ô tô", "18.000.000")]:
            claim = f"Người lái {vehicle} vượt đèn đỏ bị phạt 99 triệu đồng."
            ev, = passages(claim, lookup(claim, lambda _: 1))
            self.assertEqual(ev.source_url, DECREE)
            self.assertIn(expected, ev.text)
            self.assertNotIn("99 triệu", ev.text)
            self.assertEqual(ev.origin, "public_archive")

    def test_no_vote(self):
        for text in ["Xe máy lạng lách bị tịch thu lần đầu",
                     "Xe máy và ô tô vượt đèn đỏ", "Điều 468 quy định lãi suất cho vay"]:
            refs = lookup(text, lambda _: 1)
            self.assertTrue(refs)
            self.assertFalse(passages(text, refs))

    def test_block_and_freshness(self):
        self.assertFalse(lookup("Xe máy vượt đèn đỏ", lambda _: 0))
        self.assertFalse(lookup("Giá vàng hôm nay", lambda _: 1))
        self.assertFalse(lookup("Xe máy vượt đèn đỏ theo nghị định 100", lambda _: 1))

    def test_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            verifier = LawVerifier(tmp + "/test.db")
            backend = Mock()
            verifier._search_backend = backend
            backend.search.return_value = []
            claim = "Xe máy vượt đèn đỏ"
            self.assertEqual(verifier.retrieve_evidence(claim)[0].origin, "public_archive")
            backend.search.return_value = [SearchCandidate(DECREE, "xaydungchinhsach.chinhphu.vn",
                                                          "Document", "Passage")]
            self.assertEqual(verifier.retrieve_evidence(claim)[0].origin, "law_search")
            backend.reset_mock()
            self.assertEqual(verifier.retrieve_evidence(claim)[0].origin, "law_search")
            backend.search.assert_not_called()
            verifier.retrieve_evidence(claim, expand=True)
            self.assertTrue(backend.search.called)


if __name__ == "__main__":
    unittest.main()
