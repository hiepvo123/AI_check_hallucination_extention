import os
import sys

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_EDGE_NODE_DIR = os.path.dirname(_TESTS_DIR)
for _p in (_EDGE_NODE_DIR, os.path.join(_EDGE_NODE_DIR, "nlp_engine"), os.path.dirname(_EDGE_NODE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import configs.config as config
import nlp_engine.detector as detector
import nlp_engine.domain_router as domain_router
import nlp_engine.retriever as retriever


class FakeNLIModel:
    """Gia lap CrossEncoder.predict(pairs) -> logits (N, 3) tho truoc softmax."""

    def __init__(self, logits_by_hypothesis: dict):
        self.logits_by_hypothesis = logits_by_hypothesis

    def predict(self, pairs):
        out = []
        for _premise, hypothesis in pairs:
            out.append(self.logits_by_hypothesis.get(hypothesis, [1.0, -3.0, 1.0]))
        return np.array(out)


def test_domain_router_all_modes():
    orig_get_emb = retriever._get_embedding
    orig_load_emb = retriever._load_embed_model
    orig_det_load = detector._load_model
    orig_det_model = getattr(detector, "_model", None)
    orig_sim_th = config.DOMAIN_ROUTER_SIMILARITY_THRESHOLD
    orig_year_boost = config.DOMAIN_ROUTER_YEAR_BOOST
    orig_nli_th = config.DOMAIN_ROUTER_NLI_THRESHOLD
    orig_mode = config.DOMAIN_ROUTER_MODE

    try:
        # 1. v1 (_classify_keyword)
        assert domain_router._classify_keyword("Giá vàng hôm nay tăng mạnh") == "news"
        assert domain_router._classify_keyword("Định lý Pytago là gì?") == "textbook"
        assert domain_router._classify_keyword("Tôi thích ăn phở") == "other"
        tie_claim = "Hôm nay thầy giảng công thức mới trong sách giáo khoa"
        assert domain_router._classify_keyword(tie_claim) == "textbook"

        # 2. v2 (_classify_embedding)
        news_vec = np.array([1.0, 0.0, 0.0, 0.0])
        book_vec = np.array([0.0, 1.0, 0.0, 0.0])
        law_vec = np.array([0.0, 0.0, 1.0, 0.0])

        fake_map = {}
        for s in domain_router.NEWS_ANCHOR_SENTENCES:
            fake_map[s] = news_vec
        for s in domain_router.TEXTBOOK_ANCHOR_SENTENCES:
            fake_map[s] = book_vec
        for s in getattr(domain_router, "LAW_ANCHOR_SENTENCES", []):
            fake_map[s] = law_vec

        claim_news_strong = "__claim_news_strong__"
        claim_book_strong = "__claim_book_strong__"
        claim_unrelated = "__claim_unrelated__"
        claim_tie = "__claim_tie__"
        claim_borderline_no_year = "__claim_borderline_no_year__"
        claim_borderline_with_year = "sự kiện này diễn ra vào năm 2026"

        fake_map[claim_news_strong] = np.array([0.9, 0.1, 0.0, 0.0])
        fake_map[claim_book_strong] = np.array([0.1, 0.9, 0.0, 0.0])
        fake_map[claim_unrelated] = np.array([0.0, 0.0, 0.0, 1.0])
        fake_map[claim_tie] = np.array([0.5, 0.5, 0.0, 0.0])
        fake_map[claim_borderline_no_year] = np.array([0.30, 0.0, 0.0, 0.95393920])
        fake_map[claim_borderline_with_year] = fake_map[claim_borderline_no_year]

        retriever._get_embedding = lambda text: fake_map[text]
        retriever._load_embed_model = lambda: None
        config.DOMAIN_ROUTER_SIMILARITY_THRESHOLD = 0.35
        config.DOMAIN_ROUTER_YEAR_BOOST = 0.1

        domain_router.reset_anchor_cache()
        assert domain_router._classify_embedding(claim_news_strong) == "news"
        assert domain_router.last_router_debug["mode"] == "embedding"
        assert domain_router.last_router_debug["news_similarity"] > domain_router.last_router_debug["textbook_similarity"]
        assert domain_router._classify_embedding(claim_book_strong) == "textbook"
        assert domain_router._classify_embedding(claim_unrelated) == "other"
        assert domain_router._classify_embedding(claim_tie) == "textbook"

        domain_router.reset_anchor_cache()
        result_no_year = domain_router._classify_embedding(claim_borderline_no_year)
        sim_no_year = domain_router.last_router_debug["news_similarity"]
        year_boost_no = domain_router.last_router_debug["year_boost_applied"]

        domain_router.reset_anchor_cache()
        result_with_year = domain_router._classify_embedding(claim_borderline_with_year, current_year=2026)
        sim_with_year = domain_router.last_router_debug["news_similarity"]
        year_boost_yes = domain_router.last_router_debug["year_boost_applied"]

        assert result_no_year == "other"
        assert year_boost_no is False
        assert abs(sim_with_year - (sim_no_year + config.DOMAIN_ROUTER_YEAR_BOOST)) < 1e-6
        assert result_with_year == "news"
        assert year_boost_yes is True

        # 3. v3 (_classify_nli_entailment)
        detector._load_model = lambda: None
        detector._model = FakeNLIModel({
            domain_router.NLI_HYPOTHESIS_NEWS: [0.5, 6.0, 0.5],
            domain_router.NLI_HYPOTHESIS_TEXTBOOK: [3.0, 0.5, 0.5],
        })
        config.DOMAIN_ROUTER_NLI_THRESHOLD = 0.5
        config.DOMAIN_ROUTER_YEAR_BOOST = 0.1

        assert domain_router._classify_nli_entailment("__claim_news_strong_nli__") == "news"
        assert domain_router.last_router_debug["mode"] == "nli_entailment"
        assert domain_router.last_router_debug["news_entailment"] > domain_router.last_router_debug["textbook_entailment"]

        detector._model = FakeNLIModel({
            domain_router.NLI_HYPOTHESIS_NEWS: [3.0, 0.5, 0.5],
            domain_router.NLI_HYPOTHESIS_TEXTBOOK: [0.5, 6.0, 0.5],
        })
        assert domain_router._classify_nli_entailment("__claim_book_strong_nli__") == "textbook"

        detector._model = FakeNLIModel({
            domain_router.NLI_HYPOTHESIS_NEWS: [1.0, -2.0, 1.0],
            domain_router.NLI_HYPOTHESIS_TEXTBOOK: [1.0, -2.0, 1.0],
        })
        assert domain_router._classify_nli_entailment("__claim_unrelated_nli__") == "other"

        detector._model = FakeNLIModel({
            domain_router.NLI_HYPOTHESIS_NEWS: [0.0, 2.0, 0.0],
            domain_router.NLI_HYPOTHESIS_TEXTBOOK: [0.0, 2.0, 0.0],
        })
        assert domain_router._classify_nli_entailment("__claim_tie_nli__") == "textbook"

        borderline_news_logit = [1.0, 0.05, 1.0]
        borderline_textbook_logit = [1.0, -3.0, 1.0]
        detector._model = FakeNLIModel({
            domain_router.NLI_HYPOTHESIS_NEWS: borderline_news_logit,
            domain_router.NLI_HYPOTHESIS_TEXTBOOK: borderline_textbook_logit,
        })
        domain_router._classify_nli_entailment("__claim_borderline_no_year_nli__")
        entail_no_year = domain_router.last_router_debug["news_entailment"]
        assert domain_router.last_router_debug["year_boost_applied"] is False

        domain_router._classify_nli_entailment("sự kiện này diễn ra vào năm 2026", current_year=2026)
        entail_with_year = domain_router.last_router_debug["news_entailment"]
        assert domain_router.last_router_debug["year_boost_applied"] is True
        assert abs(entail_with_year - (entail_no_year + config.DOMAIN_ROUTER_YEAR_BOOST)) < 1e-6

        detector._model = "fallback"
        assert domain_router._classify_nli_entailment("Định lý Pytago là gì?") == domain_router._classify_keyword("Định lý Pytago là gì?")
        assert domain_router.last_router_debug["fallback"] == "nli_model_unavailable_used_keyword"

        # 4. Dispatcher classify()
        domain_router.reset_anchor_cache()
        config.DOMAIN_ROUTER_MODE = "keyword"
        assert domain_router.classify("Giá vàng hôm nay tăng mạnh") == domain_router._classify_keyword("Giá vàng hôm nay tăng mạnh")

        config.DOMAIN_ROUTER_MODE = "embedding"
        domain_router.reset_anchor_cache()
        assert domain_router.classify(claim_news_strong) == "news"

        config.DOMAIN_ROUTER_MODE = "nli_entailment"
        detector._model = FakeNLIModel({
            domain_router.NLI_HYPOTHESIS_NEWS: [0.5, 6.0, 0.5],
            domain_router.NLI_HYPOTHESIS_TEXTBOOK: [3.0, 0.5, 0.5],
        })
        assert domain_router.classify("__claim_news_strong_nli__") == "news"
    finally:
        retriever._get_embedding = orig_get_emb
        retriever._load_embed_model = orig_load_emb
        detector._load_model = orig_det_load
        detector._model = orig_det_model
        config.DOMAIN_ROUTER_SIMILARITY_THRESHOLD = orig_sim_th
        config.DOMAIN_ROUTER_YEAR_BOOST = orig_year_boost
        config.DOMAIN_ROUTER_NLI_THRESHOLD = orig_nli_th
        config.DOMAIN_ROUTER_MODE = orig_mode
        domain_router.reset_anchor_cache()


if __name__ == "__main__":
    test_domain_router_all_modes()
    print("TAT CA UNIT TEST domain_router v1/v2/v3 PASSED")
