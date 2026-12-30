"""Unit tests for the quantity / formula consistency guard (no neural models needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nlp_engine.consistency_guard import check_consistency  # noqa: E402


def test_quantity_mismatch_and_match():
    ev = ["Người lao động được nghỉ hằng năm 12 ngày làm việc."]
    assert check_consistency("Người lao động được nghỉ 15 ngày làm việc.", ev)["conflict"]
    assert not check_consistency("Người lao động được nghỉ 12 ngày làm việc.", ev)["conflict"]


def test_unrelated_unit_is_not_conflict():
    ev = ["Thử việc tối đa 60 ngày."]
    assert not check_consistency("Hợp đồng kéo dài 36 tháng.", ev)["conflict"]


def test_equation_rhs_mismatch_and_equivalence():
    ev = ["Trong SGK: S_n = n*(u_1 + u_n)/2."]
    assert check_consistency("Tổng là S_n = n*(u_1 * u_n)/2.", ev)["conflict"]
    assert not check_consistency("Tổng là S_n = (u_1 + u_n)*n/2.", ev)["conflict"]


def test_chain_equation_accepts_any_listed_form():
    ev = ["cos 2a = cos^2 a - sin^2 a = 2*cos^2 a - 1 = 1 - 2*sin^2 a."]
    assert not check_consistency("cos 2a = 2*cos^2 a - 1.", ev)["conflict"]
    assert check_consistency("cos 2a = 2*sin a*cos a.", ev)["conflict"]


def test_comparator_polarity():
    ev = ["Nếu delta > 0 thì phương trình có hai nghiệm phân biệt."]
    assert check_consistency("Có hai nghiệm khi delta nhỏ hơn 0.", ev)["conflict"]
    assert not check_consistency("Có hai nghiệm khi delta lớn hơn 0.", ev)["conflict"]
