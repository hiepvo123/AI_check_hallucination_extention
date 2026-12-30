"""
Pairwise Evidence Verification & Evidence Graph Consistency (Check Cặp Evidence)
================================================================================
Cơ sở khoa học (từ bộ tài liệu nghiên cứu trong thư mục Thesis):
1. KGAT — "Fine-grained Fact Verification with Kernel Graph Attention Network"
   (Zhenghao Liu, Chenyan Xiong, Maosong Sun, Zhiyuan Liu — ACL 2020, 2020.acl-main.655.pdf):
   - Xây dựng Đồ thị Chứng cứ (Evidence Graph G = (V, E)), trong đó mỗi nút e_i là một đoạn
     bằng chứng và mỗi cạnh (e_i, e_j) kiểm tra tương tác TỪNG CẶP BẰNG CHỨNG (Edge Kernel)
     kết hợp với trọng số độ tin cậy của từng nút (Node Kernel).
2. "Implicit Temporal Reasoning for Evidence-Based Fact-Checking"
   (Liesbeth Allein et al., KU Leuven — 2302.12569v1.pdf) &
   "TSVer: A Benchmark for Fact Verification Against Time-Series Evidence"
   (Marek Strong & Andreas Vlachos — EMNLP 2025, 2025.emnlp-main.1519.pdf):
   - Đặt các cặp bằng chứng (e_i, e_j) lên trục thời gian chung (Shared Timeline) dựa trên
     published_at để phát hiện quan hệ kế thừa/cập nhật theo thời gian giữa các nguồn.
3. "Đánh giá thực nghiệm trọng số nguồn theo tầng trong hệ thống TSCV" (Mục 2.4 & Mục 3.5):
   - Phát hiện độ lệch làm tròn hệ thống (< 0.1%, ví dụ giá xăng dầu E5 RON92 trên báo Tier 2
     là 26.390 đ/lít so với giá trần Tier 1 là 26.397 đ/lít — lệch 7 đ/lít ~ 0.0265%).
   - Kiểm tra độc lập biên tập thực sự (Editorial Independence): phát hiện cặp bằng chứng
     từ 2 tên miền khác nhau nhưng thuộc cùng một tòa soạn (vd: plo.vn / nld.com.vn và tuoitre.vn,
     hoặc cand.vn và cand.com.vn) để không đếm trùng đồng thuận độc lập.
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any

from configs.news_sources import canonical_editorial_domain, continuous_weight_info


# Ngưỡng dung sai làm tròn số liệu hệ thống (< 0.1% = 0.001) theo Mục 3.5 & Mục 5 Khuyến nghị 4
# của báo cáo "Đánh giá thực nghiệm trọng số nguồn theo tầng trong hệ thống TSCV.pdf"
ROUNDING_TOLERANCE_RATIO = 0.0015  # 0.15% (bao phủ mức lệch làm tròn 5-9 đồng/lít trên 25.000-30.000đ)

_CLEAN_NON_METRIC_RE = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|\d{1,2}h\d{0,2}|0[.,]05s|0[.,]001s|e5\s*ron\s*92|ron\s*95(?:-iii|-v)?|ron\s*92|a95|a92|b52|g20|q[1-4]|kv[1-3]|vneid)\b",
    re.IGNORECASE,
)
_NUM_RE = re.compile(
    r"\b(\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?)\s*(%|tỷ|triệu|nghìn|ngàn|đồng|đ/lít|đồng/lít|usd|điểm|tuổi|năm|tháng|ngày)?\b",
    re.IGNORECASE,
)


def _extract_comparable_numbers(text: str) -> List[float]:
    """Trích xuất các con số định lượng có nghĩa (bỏ qua ngày tháng, giờ, mã xăng E5RON92/RON95, năm 2015-2035) để so khớp cặp evidence."""
    if not text:
        return []
    cleaned = _CLEAN_NON_METRIC_RE.sub(" ", text.lower())
    nums: List[float] = []
    for m in _NUM_RE.finditer(cleaned):
        raw = m.group(1)
        unit = (m.group(2) or "").strip()
        # Chuẩn hóa dấu chấm phân cách hàng nghìn tiếng Việt (vd 26.397 -> 26397, 7,83 -> 7.83)
        if re.match(r"^\d{1,3}(?:\.\d{3})+$", raw):
            val_str = raw.replace(".", "")
        elif "," in raw and "." not in raw:
            val_str = raw.replace(",", ".")
        else:
            val_str = raw.replace(",", "")
        try:
            val = float(val_str)
        except ValueError:
            continue
        # Bỏ qua số năm dương lịch (2015..2035) nếu không đi kèm đơn vị % hay tiền tệ
        if 2015 <= val <= 2035 and unit not in ("%", "tỷ", "triệu", "đồng", "usd"):
            continue
        if val > 0:
            nums.append(val)
    return nums


def compare_number_sets_with_rounding_tolerance(
    nums_a: List[float],
    nums_b: List[float],
    tolerance_ratio: float = ROUNDING_TOLERANCE_RATIO,
) -> str:
    """
    So sánh 2 tập số liệu từ cặp bằng chứng (e_i, e_j):
    - "EXACT_MATCH": Có ít nhất 1 con số khớp tuyệt đối (và không bị lệch làm tròn ở chỉ số chính).
    - "ROUNDING_TOLERANCE_MATCH": Có cặp số lệch > 0 nhưng <= tolerance_ratio (< 0.15%,
      ví dụ 26390 vs 26397 lệch 0.0265% do làm tròn giá bán lẻ).
    - "NUMERIC_CONFLICT": Cả hai đều có số liệu cùng bậc độ lớn nhưng lệch nhau > 0.5%.
    - "NO_SHARED_NUMBERS": Không có số liệu tương ứng để so sánh.
    """
    if not nums_a or not nums_b:
        return "NO_SHARED_NUMBERS"

    has_exact_match = False
    has_rounding_match = False
    has_same_magnitude_conflict = False

    for a in nums_a:
        for b in nums_b:
            if abs(a - b) < 1e-6:
                has_exact_match = True
                continue
            denom = max(abs(a), abs(b), 1e-9)
            rel_diff = abs(a - b) / denom
            if rel_diff <= tolerance_ratio:
                has_rounding_match = True
            elif 0.5 <= (a / b if b else 0.0) <= 2.0 and rel_diff >= 0.005:
                has_same_magnitude_conflict = True

    if has_rounding_match and not has_exact_match:
        return "ROUNDING_TOLERANCE_MATCH"
    if has_exact_match:
        return "EXACT_MATCH"
    if has_same_magnitude_conflict:
        return "NUMERIC_CONFLICT"
    return "NO_SHARED_NUMBERS"


@dataclass
class EvidencePairCheck:
    domain_i: str
    domain_j: str
    canonical_i: str
    canonical_j: str
    tier_i: int
    tier_j: int
    weight_i: float
    weight_j: float
    stance_i: str
    stance_j: str
    relation: str  # CORROBORATING_EXACT | CORROBORATING_ROUNDING_TOLERANCE | CORROBORATING_STANCE | CONFLICTING_STANCE | SAME_NEWSROOM_SYNDICATION
    numeric_comparison: str
    time_delta_hours: Optional[float] = None


@dataclass
class PairwiseEvidenceSummary:
    num_pairs_checked: int = 0
    corroborating_exact_pairs: int = 0
    corroborating_rounding_pairs: int = 0
    corroborating_stance_pairs: int = 0
    conflicting_pairs: int = 0
    same_newsroom_pairs: int = 0
    pair_details: List[Dict[str, Any]] = field(default_factory=list)
    # --- HƯỚNG 2: Truyền Tin Niềm Tin Trên Đồ Thị Tương Tác Cặp Bằng Chứng (KGAT ACL 2020 & GEAR ACL 2019) ---
    adjacency_matrix: List[List[float]] = field(default_factory=list)
    node_domains: List[str] = field(default_factory=list)
    initial_node_weights: List[float] = field(default_factory=list)
    propagated_node_weights: List[float] = field(default_factory=list)
    kgat_boosted_nodes_count: int = 0
    kgat_attenuated_nodes_count: int = 0
    node_propagation_details: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        # Ưu tiên hiển thị các cặp khác tòa soạn (Cross-Domain) trước, gộp các cặp trùng lặp cùng domain+relation
        priority_order = {
            "CORROBORATING_EXACT": 0,
            "CORROBORATING_ROUNDING_TOLERANCE": 1,
            "CONFLICTING_STANCE": 2,
            "CORROBORATING_STANCE": 3,
            "SAME_NEWSROOM_SYNDICATION": 4,
        }
        grouped: Dict[tuple, Dict[str, Any]] = {}
        for item in self.pair_details:
            pair_sorted = tuple(sorted(item["pair"].split(" <-> ")))
            key = (pair_sorted, item["relation"])
            if key not in grouped:
                cloned = dict(item)
                cloned["pair_count"] = 1
                grouped[key] = cloned
            else:
                grouped[key]["pair_count"] = grouped[key].get("pair_count", 1) + 1
                old_dt = grouped[key].get("time_delta_hours")
                new_dt = item.get("time_delta_hours")
                if new_dt is not None and (old_dt is None or new_dt < old_dt):
                    grouped[key]["time_delta_hours"] = new_dt

        deduped_list = sorted(
            grouped.values(),
            key=lambda x: (priority_order.get(x["relation"], 9), -x.get("pair_count", 1)),
        )
        return {
            "num_pairs_checked": self.num_pairs_checked,
            "corroborating_exact_pairs": self.corroborating_exact_pairs,
            "corroborating_rounding_pairs": self.corroborating_rounding_pairs,
            "corroborating_stance_pairs": self.corroborating_stance_pairs,
            "conflicting_pairs": self.conflicting_pairs,
            "same_newsroom_pairs": self.same_newsroom_pairs,
            "pair_details": deduped_list[:12],
            "all_pair_details": self.pair_details,
            "adjacency_matrix": self.adjacency_matrix,
            "node_domains": self.node_domains,
            "initial_node_weights": self.initial_node_weights,
            "propagated_node_weights": self.propagated_node_weights,
            "kgat_boosted_nodes_count": self.kgat_boosted_nodes_count,
            "kgat_attenuated_nodes_count": self.kgat_attenuated_nodes_count,
            "node_propagation_details": self.node_propagation_details,
        }

    def format_explanation_note(self) -> str:
        if self.num_pairs_checked == 0:
            return ""
        parts = [f"Đã kiểm tra {self.num_pairs_checked} cặp bằng chứng chéo"]
        if self.corroborating_exact_pairs > 0:
            parts.append(f"{self.corroborating_exact_pairs} cặp khớp số liệu tuyệt đối")
        if self.corroborating_rounding_pairs > 0:
            parts.append(
                f"{self.corroborating_rounding_pairs} cặp khớp trong ngưỡng dung sai làm tròn (<0.15%)"
            )
        if self.corroborating_stance_pairs > 0 and self.corroborating_exact_pairs == 0:
            parts.append(f"{self.corroborating_stance_pairs} cặp đồng thuận nhãn ngữ nghĩa")
        if self.conflicting_pairs > 0:
            parts.append(f"{self.conflicting_pairs} cặp mâu thuẫn chiều hướng/số liệu")
        if self.same_newsroom_pairs > 0:
            parts.append(
                f"phát hiện {self.same_newsroom_pairs} cặp cùng tòa soạn chủ quản (đã gộp độc lập biên tập)"
            )
        if self.kgat_boosted_nodes_count > 0 or self.kgat_attenuated_nodes_count > 0:
            parts.append(
                f"Lan truyền niềm tin KGAT (Hướng 2): củng cố {self.kgat_boosted_nodes_count} nút, "
                f"suy giảm {self.kgat_attenuated_nodes_count} nút mâu thuẫn"
            )
        return f"[Đối chiếu Cặp Bằng chứng — Pairwise Evidence Graph (KGAT, Liu et al. 2020): {', '.join(parts)}]."


def analyze_evidence_pairs(
    matches: list,
    weight_fn=None,
    alpha_tier1: float = 0.25,
    gamma_rounding: float = 0.08,
    beta_conflict: float = 0.25,
) -> PairwiseEvidenceSummary:
    """
    Thực hiện kiểm chứng từng cặp bằng chứng (e_i, e_j) VÀ lan truyền trọng số niềm tin trên đồ thị
    (Pairwise Evidence Graph Kernel Belief Propagation — Hướng 2):
      - KGAT (Liu et al., ACL 2020): Node Kernel w_i^(0) kết hợp Edge Kernel A_ij in [-1, +1]
      - GEAR (Zhou et al., ACL 2019): Graph-based Evidence Aggregating and Reasoning
      - Công thức lan truyền 1 bước bảo toàn Tiên đề A1, A2, A3 (Sybil Immunity):
        tilde_w_i = clip(
            w_i^(0) * (1 + alpha * sum_{j != i, tier(j)=1, A_ij>0} A_ij * w_j^(0)
                         + gamma * sum_{j != i, tier(j)=2, A_ij=0.85} A_ij * w_j^(0)
                         - beta  * sum_{j != i, tier(j)=1, A_ij<0} |A_ij| * w_j^(0)),
            0.05 * w_i^(0),
            min(1.0, 1.30 * w_i^(0))
        )
        trong đó các nút Tier 3 (trang tổng hợp, w_3=0.20) KHÔNG tự bơm điểm cho nhau (Delta_i^+ = 0 khi tier(i)=3),
        và các bài thuộc cùng tòa soạn chủ quản (can(i) == can(j)) có A_ij = 0.
    """
    from configs.news_sources import TIER_WEIGHTS

    summary = PairwiseEvidenceSummary()
    relevant = [m for m in matches if m.nli_label in ("ENTAILMENT", "CONTRADICTION")]
    n = len(relevant)
    if n == 0:
        return summary

    # Tính trọng số ban đầu w_i^(0) cho từng nút
    init_weights: List[float] = []
    for m in relevant:
        if callable(weight_fn):
            w0 = float(weight_fn(m))
        else:
            w0 = float(TIER_WEIGHTS.get(m.evidence.tier, 0.2))
        m.kgat_base_weight = round(w0, 4)
        m.kgat_propagated_weight = round(w0, 4)
        init_weights.append(w0)

    summary.node_domains = [(m.evidence.domain_name or "").lower().replace("www.", "") for m in relevant]
    summary.initial_node_weights = [round(w, 4) for w in init_weights]
    summary.propagated_node_weights = [round(w, 4) for w in init_weights]

    if n < 2:
        summary.adjacency_matrix = [[0.0]]
        return summary

    extracted_nums = [_extract_comparable_numbers(m.evidence.text) for m in relevant]
    cw_infos = [continuous_weight_info(m.evidence.domain_name or "") for m in relevant]
    adj_matrix: List[List[float]] = [[0.0 for _ in range(n)] for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            mi, mj = relevant[i], relevant[j]
            dom_i = (mi.evidence.domain_name or "").lower().replace("www.", "")
            dom_j = (mj.evidence.domain_name or "").lower().replace("www.", "")
            can_i = canonical_editorial_domain(dom_i)
            can_j = canonical_editorial_domain(dom_j)

            num_cmp = compare_number_sets_with_rounding_tolerance(
                extracted_nums[i], extracted_nums[j]
            )

            dt_hours: Optional[float] = None
            if mi.evidence.published_at and mj.evidence.published_at:
                dt_hours = round(
                    abs((mi.evidence.published_at - mj.evidence.published_at).total_seconds()) / 3600.0,
                    1,
                )

            edge_kernel_val = 0.0
            if can_i and can_j and can_i == can_j:
                relation = "SAME_NEWSROOM_SYNDICATION"
                summary.same_newsroom_pairs += 1
                edge_kernel_val = 0.0  # Cùng tòa soạn chủ quản: A_ij = 0 (không tự bơm điểm)
            elif mi.nli_label == mj.nli_label:
                if num_cmp == "EXACT_MATCH":
                    relation = "CORROBORATING_EXACT"
                    summary.corroborating_exact_pairs += 1
                    edge_kernel_val = 1.00
                elif num_cmp == "ROUNDING_TOLERANCE_MATCH":
                    relation = "CORROBORATING_ROUNDING_TOLERANCE"
                    summary.corroborating_rounding_pairs += 1
                    edge_kernel_val = 0.85
                else:
                    relation = "CORROBORATING_STANCE"
                    summary.corroborating_stance_pairs += 1
                    edge_kernel_val = 0.0
            else:
                relation = "CONFLICTING_STANCE"
                summary.conflicting_pairs += 1
                if num_cmp == "NUMERIC_CONFLICT":
                    edge_kernel_val = -1.00

            adj_matrix[i][j] = edge_kernel_val
            adj_matrix[j][i] = edge_kernel_val

            summary.num_pairs_checked += 1
            summary.pair_details.append({
                "pair": f"{dom_i} <-> {dom_j}",
                "canonical_pair": f"{can_i} <-> {can_j}",
                "tiers": [mi.evidence.tier, mj.evidence.tier],
                "continuous_weights": [cw_infos[i]["Weight_final"], cw_infos[j]["Weight_final"]],
                "stances": [mi.nli_label, mj.nli_label],
                "relation": relation,
                "numeric_comparison": num_cmp,
                "edge_kernel": edge_kernel_val,
                "time_delta_hours": dt_hours,
            })

    summary.adjacency_matrix = adj_matrix

    # --- Bước 2 (HƯỚNG 2): Lan truyền Niềm tin 1 Bước trên Đồ thị Cặp Bằng chứng (KGAT Belief Propagation) ---
    prop_weights: List[float] = []
    node_details: List[Dict[str, Any]] = []
    boosted_cnt = 0
    attenuated_cnt = 0

    for i in range(n):
        mi = relevant[i]
        w0 = init_weights[i]
        tier_i = mi.evidence.tier

        pos_gain = 0.0
        neg_penalty = 0.0
        corroborated_by: List[str] = []
        conflicted_by: List[str] = []

        # Chỉ cho phép nút Tier 1 & Tier 2 nhận củng cố dương để bảo toàn Tiên đề A3 (Anti-Aggregator Sybil Immunity)
        if tier_i in (1, 2):
            for j in range(n):
                if i == j:
                    continue
                a_ij = adj_matrix[i][j]
                if a_ij > 0:
                    mj = relevant[j]
                    w_j = init_weights[j]
                    tier_j = mj.evidence.tier
                    dom_j = summary.node_domains[j]
                    if tier_j == 1:
                        pos_gain += alpha_tier1 * a_ij * w_j
                        corroborated_by.append(f"{dom_j} (Tier 1, A={a_ij:.2f})")
                    elif tier_j == 2 and abs(a_ij - 0.85) < 1e-6:
                        pos_gain += gamma_rounding * a_ij * w_j
                        corroborated_by.append(f"{dom_j} (Tier 2 rounding, A={a_ij:.2f})")

        # Suy giảm trọng số khi mâu thuẫn số liệu trực tiếp (A_ij < 0) với nguồn gốc Tier 1
        for j in range(n):
            if i == j:
                continue
            a_ij = adj_matrix[i][j]
            if a_ij < 0 and relevant[j].evidence.tier == 1:
                w_j = init_weights[j]
                neg_penalty += beta_conflict * abs(a_ij) * w_j
                conflicted_by.append(f"{summary.node_domains[j]} (Tier 1, A={a_ij:.2f})")

        multiplier = 1.0 + pos_gain - neg_penalty
        raw_tilde_w = w0 * multiplier
        upper_cap = min(1.0, 1.30 * w0)
        lower_cap = 0.05 * w0
        tilde_w = max(lower_cap, min(upper_cap, raw_tilde_w))
        tilde_w_round = round(tilde_w, 4)

        mi.kgat_base_weight = round(w0, 4)
        mi.kgat_propagated_weight = tilde_w_round
        prop_weights.append(tilde_w_round)

        delta_w = round(tilde_w_round - round(w0, 4), 4)
        if delta_w > 1e-4:
            boosted_cnt += 1
        elif delta_w < -1e-4:
            attenuated_cnt += 1

        node_details.append({
            "node_index": i,
            "domain": summary.node_domains[i],
            "tier": tier_i,
            "stance": mi.nli_label,
            "initial_weight": round(w0, 4),
            "propagated_weight": tilde_w_round,
            "delta_weight": delta_w,
            "corroborated_by": corroborated_by,
            "conflicted_by": conflicted_by,
        })

    summary.propagated_node_weights = prop_weights
    summary.kgat_boosted_nodes_count = boosted_cnt
    summary.kgat_attenuated_nodes_count = attenuated_cnt
    summary.node_propagation_details = node_details
    return summary
