"""
Unit test tích hợp cho kiến trúc CGV ĐA LỚP đầy đủ (2026-10-04):
  1. Lớp 2 (Knowledge Graph -- textbook_kg.py) override trong decide().
  2. Lớp 3 (lexicon đồng/trái nghĩa -- lexicon_contrast.py) override trong decide().
  3. Thứ tự ưu tiên ĐÚNG khi NHIỀU lớp cùng có tín hiệu (symbolic > kg > lexicon > NLI).
  4. Atomic Claim Decomposition (verify() override, _decompose()/_aggregate()).
"""

import os
import sqlite3
import sys
import tempfile
import types

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_EDGE_NODE_DIR = os.path.dirname(_TESTS_DIR)
for _p in (_EDGE_NODE_DIR, os.path.join(_EDGE_NODE_DIR, "nlp_engine"), os.path.dirname(_EDGE_NODE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as _np
import nlp_engine
import nlp_engine.search_backends as _real_search_mod
from nlp_engine.base_verifier import Evidence
from nlp_engine.textbook_verifier import TextbookVerifier
from claim_extractor import RuleBasedClaimExtractor


class _FakeDetector:
    _next_batch = None

    def detect_batch(self, pairs):
        if _FakeDetector._next_batch is not None:
            return _FakeDetector._next_batch
        return [{"label": "ENTAILMENT", "score": 0.9} for _ in pairs]


class _FakeSearchBackend:
    def search(self, *args, **kwargs):
        return []


def _ev(text, tier=1):
    return Evidence(
        text=text,
        source_url=None,
        tier=tier,
        origin="textbook_corpus",
        extra={"textbook_name": "Toán 10", "similarity": 0.9},
    )


def _new_empty_db(temp_files: list) -> str:
    path = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
    temp_files.append(path)
    conn = sqlite3.connect(path)
    conn.execute('''
        CREATE TABLE IF NOT EXISTS textbook_passages (
            passage_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            text          TEXT NOT NULL,
            embedding     BLOB NOT NULL,
            subject       TEXT,
            grade         TEXT,
            textbook_name TEXT,
            publisher     TEXT,
            tier          INTEGER DEFAULT 1,
            source_doc    TEXT,
            created_at    DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()
    return path


def test_textbook_multilayer_integration():
    orig_det_mod = sys.modules.get("nlp_engine.detector")
    orig_ret_mod = sys.modules.get("nlp_engine.retriever")
    orig_pkg_det = getattr(nlp_engine, "detector", None)
    orig_pkg_ret = getattr(nlp_engine, "retriever", None)
    orig_search_fn = _real_search_mod.get_textbook_search_backend
    temp_files = []

    try:
        _fake_mod = types.ModuleType("nlp_engine.detector")
        _fake_mod.HallucinationDetector = _FakeDetector
        sys.modules["nlp_engine.detector"] = _fake_mod
        nlp_engine.detector = _fake_mod

        _fake_retriever_mod = types.ModuleType("nlp_engine.retriever")
        _fake_retriever_mod._get_embedding = lambda text: _np.ones(8, dtype=_np.float32)
        _fake_retriever_mod._load_embed_model = lambda: None
        _fake_retriever_mod.AtomicFactRetriever = None
        sys.modules["nlp_engine.retriever"] = _fake_retriever_mod
        nlp_engine.retriever = _fake_retriever_mod

        _real_search_mod.get_textbook_search_backend = lambda: _FakeSearchBackend()

        def _new_tv(**kwargs):
            p = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
            temp_files.append(p)
            return TextbookVerifier(p, **kwargs)

        # 1. Lớp 2 (KG) override -- claim đổi ký hiệu R -> Q
        tv1 = _new_tv()
        ev_r = _ev("Tập hợp các số thực được ký hiệu là R, bao gồm số hữu tỉ và số vô tỉ.")
        claim_q = "Tập hợp các số thực được ký hiệu là Q, bao gồm số hữu tỉ và số vô tỉ."
        _FakeDetector._next_batch = [{"label": "ENTAILMENT", "score": 0.95}]
        matches1 = tv1.match(claim_q, [ev_r])
        assert matches1[0].kg_contradiction is True
        assert matches1[0].symbolic_contradiction is None
        result1 = tv1.decide(claim_q, matches1)
        assert result1.verdict == "CONFIRMED_FALSE"
        assert "Lớp 2" in result1.explanation

        # 2. Lớp 3 (lexicon) override -- claim đổi "tổng" -> "hiệu"
        tv2 = _new_tv()
        ev_pytago = _ev(
            "Định lý Pytago: trong một tam giác vuông, bình phương độ dài cạnh huyền "
            "bằng tổng bình phương độ dài hai cạnh góc vuông."
        )
        claim_hieu = "Trong tam giác vuông, bình phương cạnh huyền bằng hiệu bình phương hai cạnh góc vuông."
        _FakeDetector._next_batch = [{"label": "ENTAILMENT", "score": 0.9}]
        matches2 = tv2.match(claim_hieu, [ev_pytago])
        assert matches2[0].lexicon_contradiction is True
        assert matches2[0].kg_contradiction is None
        assert matches2[0].symbolic_contradiction is None
        result2 = tv2.decide(claim_hieu, matches2)
        assert result2.verdict == "CONFIRMED_FALSE"
        assert "Lớp 3" in result2.explanation

        # 3. Thứ tự ưu tiên: cả 3 lớp True -> Lớp 1 (symbolic) thắng
        tv3 = _new_tv()
        ev_combo = _ev("Tập hợp được ký hiệu là R. Công thức là x = 1. Phép tính cho tổng.")
        claim_combo = "Tập hợp được ký hiệu là Q. Công thức là x = 2. Phép tính cho hiệu."
        _FakeDetector._next_batch = [{"label": "ENTAILMENT", "score": 0.9}]
        matches3 = tv3.match(claim_combo, [ev_combo])
        assert matches3[0].symbolic_contradiction is True
        assert matches3[0].kg_contradiction is True
        assert matches3[0].lexicon_contradiction is True
        result3 = tv3.decide(claim_combo, matches3)
        assert result3.verdict == "CONFIRMED_FALSE"
        assert "Lớp 1" in result3.explanation

        # 4. cov_backend=None -> Lớp 4 không chạy, giữ INSUFFICIENT_EVIDENCE
        tv4 = _new_tv()
        ev_unrelated = _ev("Một đoạn văn bản bất kỳ, không liên quan gì tới claim.")
        claim_unrelated = "Một claim hoàn toàn khác, không có tín hiệu lớp nào cả."
        _FakeDetector._next_batch = [{"label": "NEUTRAL", "score": 0.5}]
        matches4 = tv4.match(claim_unrelated, [ev_unrelated])
        result4 = tv4.decide(claim_unrelated, matches4)
        assert result4.verdict == "INSUFFICIENT_EVIDENCE"

        # 5. cov_backend được cấu hình -> gọi Lớp 4 khi Lớp 1/2/3 đều None
        class _FakeCoveBackend:
            def generate(self, prompt: str) -> str:
                import json
                if "Chỉ trả về DUY NHẤT 1 JSON array" in prompt or "sinh tối đa" in prompt:
                    return json.dumps(["câu hỏi kiểm chứng giả"])
                return json.dumps({"answer": "REFUTED", "reason": "giả lập Lớp 4 bắt được lỗi"})

        tv5 = _new_tv(cov_backend=_FakeCoveBackend())
        _FakeDetector._next_batch = [{"label": "NEUTRAL", "score": 0.5}]
        matches5 = tv5.match(claim_unrelated, [ev_unrelated])
        result5 = tv5.decide(claim_unrelated, matches5)
        assert result5.verdict == "CONFIRMED_FALSE"

        # 6. claim_decomposer=None -> OUT_OF_SCOPE khi kho rỗng
        tv6 = TextbookVerifier(_new_empty_db(temp_files))
        _FakeDetector._next_batch = [{"label": "NEUTRAL", "score": 0.5}]
        result6 = tv6.verify("Một claim đơn giản không liên quan gì tới kho.")
        assert result6.verdict == "OUT_OF_SCOPE"

        # 7. claim_decomposer=RuleBasedClaimExtractor(), claim phức hợp
        tv7 = TextbookVerifier(_new_empty_db(temp_files), claim_decomposer=RuleBasedClaimExtractor())
        compound_claim = "Đây là mệnh đề một không liên quan gì tới kho sách. Đây là mệnh đề hai cũng không liên quan."
        assert len(tv7._decompose(compound_claim)) >= 2
        result7 = tv7.verify(compound_claim)
        assert result7.verdict == "OUT_OF_SCOPE"
        assert result7.domain == "textbook"

        # 8. claim đơn -> _decompose() trả về đúng 1 câu
        tv8 = TextbookVerifier(_new_empty_db(temp_files), claim_decomposer=RuleBasedClaimExtractor())
        single_claim = "Đây là một claim đơn, chỉ một câu duy nhất."
        assert len(tv8._decompose(single_claim)) == 1
        assert tv8.verify(single_claim).verdict == "OUT_OF_SCOPE"
    finally:
        _FakeDetector._next_batch = None
        _real_search_mod.get_textbook_search_backend = orig_search_fn
        if orig_det_mod is not None:
            sys.modules["nlp_engine.detector"] = orig_det_mod
            nlp_engine.detector = orig_pkg_det or orig_det_mod
        else:
            sys.modules.pop("nlp_engine.detector", None)
        if orig_ret_mod is not None:
            sys.modules["nlp_engine.retriever"] = orig_ret_mod
            nlp_engine.retriever = orig_pkg_ret or orig_ret_mod
        else:
            sys.modules.pop("nlp_engine.retriever", None)
        for p in temp_files:
            try:
                os.unlink(p)
            except OSError:
                pass


if __name__ == "__main__":
    test_textbook_multilayer_integration()
    print("TẤT CẢ UNIT TEST TÍCH HỢP ĐA LỚP (Lớp 1-4 + Atomic Decomposition) PASSED")
