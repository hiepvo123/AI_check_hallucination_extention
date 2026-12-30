import sys, os
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_EDGE_NODE_DIR = os.path.dirname(_TESTS_DIR)
sys.path.insert(0, _EDGE_NODE_DIR)
sys.path.insert(0, os.path.dirname(_EDGE_NODE_DIR))

from datetime import datetime, date
import nlp_engine.temporal_validity as tv

def test_extract_temporal_anchor():
    # Case 1: Cụm từ kỳ điều hành và mốc giờ cụ thể
    text1 = "Theo kỳ điều hành có hiệu lực từ 15:00 ngày 22/10/2026, giá xăng dầu đang áp dụng..."
    a1 = tv.extract_temporal_anchor(text1)
    assert a1.exact_date == date(2026, 10, 22), f"Expected 2026-10-22, got {a1.exact_date}"
    assert a1.exact_time == (15, 0), f"Expected (15, 0), got {a1.exact_time}"
    assert "22/10/2026" in a1.epoch_name

    # Case 2: Ngày tiếng Việt viết chữ
    text2 = "Ngày 15 tháng 10 năm 2026, Liên Bộ Công Thương - Tài chính công bố giá mới"
    a2 = tv.extract_temporal_anchor(text2)
    assert a2.exact_date == date(2026, 10, 15)

    # Case 3: Ngày tương đối "hôm nay"
    fixed_ref = datetime(2026, 10, 23, 10, 0)
    text3 = "Giá xăng hôm nay tại TP.HCM là 25.361 đồng/lít"
    a3 = tv.extract_temporal_anchor(text3, reference_time=fixed_ref)
    assert a3.is_relative is True
    assert a3.exact_date == date(2026, 10, 23)

    print("1. extract_temporal_anchor() passed all test cases: OK")

def test_compare_temporal_epochs():
    a_claim = tv.TemporalAnchor(exact_date=date(2026, 10, 22))
    a_old = tv.TemporalAnchor(exact_date=date(2026, 10, 15))
    a_same = tv.TemporalAnchor(exact_date=date(2026, 10, 22))
    a_future = tv.TemporalAnchor(exact_date=date(2026, 10, 29))

    status_old, delta_days = tv.compare_temporal_epochs(a_claim, a_old)
    assert status_old == "SUPERSEDED_EPOCH"
    assert delta_days == 7.0

    status_same, _ = tv.compare_temporal_epochs(a_claim, a_same)
    assert status_same == "MATCHING_EPOCH"

    status_future, _ = tv.compare_temporal_epochs(a_claim, a_future)
    assert status_future == "NEWER_EVIDENCE"

    print("2. compare_temporal_epochs() passed all comparisons: OK")

def test_temporal_decay_kernel():
    # Delta t = 0 -> weight = 1.0
    w0 = tv.calculate_temporal_decay(0.0, half_life_hours=12.0)
    assert w0 == 1.0, f"Expected 1.0, got {w0}"

    # Delta t = 12h (1 half-life) -> weight ~ 0.5
    w12 = tv.calculate_temporal_decay(12.0, half_life_hours=12.0)
    assert abs(w12 - 0.5) < 0.01, f"Expected ~0.5, got {w12}"

    # Delta t = 24h (2 half-lives) -> weight ~ 0.25
    w24 = tv.calculate_temporal_decay(24.0, half_life_hours=12.0)
    assert abs(w24 - 0.25) < 0.01, f"Expected ~0.25, got {w24}"

    # Delta t = 48h (4 half-lives) -> weight ~ 0.0625
    w48 = tv.calculate_temporal_decay(48.0, half_life_hours=12.0)
    assert w48 < 0.07, f"Expected <0.07, got {w48}"

    print("3. calculate_temporal_decay() continuous exponential kernel: OK")

if __name__ == "__main__":
    test_extract_temporal_anchor()
    test_compare_temporal_epochs()
    test_temporal_decay_kernel()
    print("\n✅ ALL TESTS FOR TEMPORAL ANCHOR & DECAY PASSED!")

