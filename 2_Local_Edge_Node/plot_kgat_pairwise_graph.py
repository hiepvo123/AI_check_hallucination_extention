# -*- coding: utf-8 -*-
"""
Trực quan hóa Đồ thị Đối chiếu Cặp Bằng chứng Đa nguồn (KGAT Pairwise Evidence Graph Visualizer)
=================================================================================================
Cơ sở khoa học:
  - Liu et al. (ACL 2020) — "Fine-grained Fact Verification with Kernel Graph Attention Network (KGAT)"
  - Allein et al. (EACL 2023) & Strong & Vlachos (EMNLP 2025) — Temporal Evidence Graph
  - Broder (1997) — Editorial Syndication & Same-Newsroom Deduplication

Cách chạy độc lập để xuất file ảnh PNG chất lượng in ấn (300 DPI):
  python 2_Local_Edge_Node/plot_kgat_pairwise_graph.py
  python 2_Local_Edge_Node/plot_kgat_pairwise_graph.py --log-id 9c2f7f00-a8b8-458a-b466-56da89140f39
"""

from __future__ import annotations
import argparse
import io
import math
import os
import sys
from typing import Dict, Any, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, Circle

# Cài đặt font chữ hỗ trợ tiếng Việt đầy đủ trên Windows
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "Tahoma", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


RELATION_STYLE = {
    "CORROBORATING_EXACT": {
        "label_vn": "Khớp số liệu tuyệt đối (Exact Match)",
        "short_vn": "Khớp số tuyệt đối",
        "color": "#16a34a",       # Xanh lá đậm
        "linestyle": "solid",
        "linewidth": 2.6,
        "rad": 0.12,
    },
    "CORROBORATING_ROUNDING_TOLERANCE": {
        "label_vn": "Khớp dung sai làm tròn (<0.15%)",
        "short_vn": "Khớp làm tròn (<0.15%)",
        "color": "#0d9488",       # Xanh ngọc
        "linestyle": "dashed",
        "linewidth": 2.2,
        "rad": 0.18,
    },
    "CORROBORATING_STANCE": {
        "label_vn": "Đồng thuận chiều hướng (Same Stance)",
        "short_vn": "Đồng thuận chiều hướng",
        "color": "#2563eb",       # Xanh dương
        "linestyle": "solid",
        "linewidth": 2.0,
        "rad": -0.14,
    },
    "CONFLICTING_STANCE": {
        "label_vn": "Mâu thuẫn chéo (Conflicting Stance/Number)",
        "short_vn": "Mâu thuẫn chéo",
        "color": "#dc2626",       # Đỏ
        "linestyle": "dashed",
        "linewidth": 2.4,
        "rad": -0.22,
    },
    "SAME_NEWSROOM_SYNDICATION": {
        "label_vn": "Gộp bài cùng tòa soạn (Same Newsroom)",
        "short_vn": "Cùng tòa soạn",
        "color": "#d97706",       # Cam vàng
        "linestyle": "dotted",
        "linewidth": 2.0,
        "rad": 0.28,
    },
}

TIER_NODE_COLORS = {
    1: ("#dcfce7", "#15803d", "Tier 1 (Chính phủ/Gốc, w=1.0)"),
    2: ("#dbeafe", "#1d4ed8", "Tier 2 (Báo chính thống, w=0.6)"),
    3: ("#fef3c7", "#b45309", "Tier 3 (Trang tổng hợp, w=0.2)"),
}


def _aggregate_graph_data(pairwise_summary: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Gom các cặp bằng chứng trùng lặp giữa cùng 2 tên miền thành các nút (nodes) và cạnh có trọng số/số lượng (edges),
    giúp biểu đồ sạch, không bị rối mắt bởi hàng chục dòng lặp lại.
    """
    raw_pairs = pairwise_summary.get("all_pair_details") or pairwise_summary.get("pair_details") or []
    nodes: Dict[str, Dict[str, Any]] = {}
    edge_groups: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    for item in raw_pairs:
        pair_str = item.get("pair", "")
        parts = [p.strip() for p in pair_str.split("<->")]
        if len(parts) != 2:
            continue
        d1, d2 = parts[0], parts[1]
        tiers = item.get("tiers") or [2, 2]
        weights = item.get("continuous_weights") or [0.6, 0.6]
        stances = item.get("stances") or ["ENTAILMENT", "ENTAILMENT"]
        rel = item.get("relation", "CORROBORATING_STANCE")
        dt = item.get("time_delta_hours")
        p_count = int(item.get("pair_count", 1))

        for dom, t, w, st in ((d1, tiers[0], weights[0], stances[0]), (d2, tiers[-1], weights[-1], stances[-1])):
            if dom not in nodes:
                nodes[dom] = {
                    "domain": dom,
                    "tier": int(t) if t in (1, 2, 3) else 2,
                    "weight": float(w),
                    "stance": st,
                    "self_syndication_count": 0,
                    "self_min_dt": None,
                }

        if d1 == d2 and rel == "SAME_NEWSROOM_SYNDICATION":
            nodes[d1]["self_syndication_count"] += p_count
            if dt is not None:
                cur_dt = nodes[d1]["self_min_dt"]
                nodes[d1]["self_min_dt"] = dt if cur_dt is None else min(cur_dt, dt)
            continue

        u, v = (d1, d2) if d1 <= d2 else (d2, d1)
        key = (u, v, rel)
        if key not in edge_groups:
            edge_groups[key] = {
                "u": u,
                "v": v,
                "relation": rel,
                "count": p_count,
                "min_dt": dt,
                "max_dt": dt,
            }
        else:
            edge_groups[key]["count"] += p_count
            if dt is not None:
                if edge_groups[key]["min_dt"] is None or dt < edge_groups[key]["min_dt"]:
                    edge_groups[key]["min_dt"] = dt
                if edge_groups[key]["max_dt"] is None or dt > edge_groups[key]["max_dt"]:
                    edge_groups[key]["max_dt"] = dt

    # Cập nhật thông tin trọng số lan truyền KGAT (Hướng 2: initial_weight -> propagated_weight) nếu có
    for np_info in (pairwise_summary.get("node_propagation_details") or []):
        dom_k = np_info.get("domain", "")
        if dom_k in nodes:
            nodes[dom_k]["initial_weight"] = float(np_info.get("initial_weight", nodes[dom_k]["weight"]))
            nodes[dom_k]["propagated_weight"] = float(np_info.get("propagated_weight", nodes[dom_k]["weight"]))

    return nodes, list(edge_groups.values())


def render_pairwise_graph_figure(
    pairwise_summary: Dict[str, Any],
    claim_text: str = "",
    verdict: str = "",
    confidence_percent: Optional[float] = None,
) -> plt.Figure:
    """
    Vẽ biểu đồ 2 khung (2-Panel Publication Figure):
      - Khung Trái: Đồ thị Mạng lưới Tương tác Bằng chứng KGAT (Nodes = Tòa soạn/Nguồn, Edges = Quan hệ đối chiếu)
      - Khung Phải: Biểu đồ Thanh Phân bố Quan hệ Cặp Bằng chứng & Tóm tắt Độc lập Biên tập
    """
    nodes, edges = _aggregate_graph_data(pairwise_summary)

    fig = plt.figure(figsize=(15.5, 7.6), dpi=220, facecolor="#ffffff")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.18, left=0.04, right=0.97, top=0.84, bottom=0.10)

    ax_net = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[0, 1])

    # Tiêu đề chính trên đầu biểu đồ
    short_claim = (claim_text or "").strip().replace("\n", " ")
    if len(short_claim) > 95:
        short_claim = short_claim[:92] + "..."
    verdict_str = f" | Phán quyết: {verdict} ({confidence_percent:.1f}%)" if (verdict and confidence_percent is not None) else (f" | Phán quyết: {verdict}" if verdict else "")
    fig.suptitle(
        "ĐỒ THỊ ĐỐI CHIẾU CẶP BẰNG CHỨNG ĐA NGUỒN (KGAT PAIRWISE EVIDENCE GRAPH)",
        fontsize=14.5,
        fontweight="bold",
        color="#0f172a",
        y=0.96,
    )
    if short_claim:
        fig.text(
            0.5, 0.91,
            f"Phát biểu kiểm chứng: \"{short_claim}\"{verdict_str}",
            ha="center", va="center", fontsize=10.5, color="#334155", style="italic"
        )

    # =========================================================================
    # PANEL A (TRÁI): ĐỒ THỊ MẠNG LƯỚI TƯƠNG TÁC CẶP BẰNG CHỨNG (KGAT NETWORK)
    # =========================================================================
    ax_net.set_facecolor("#f8fafc")
    ax_net.set_title(
        "(A) Mạng lưới Tương tác Giữa Các Tòa Soạn (Node & Edge Kernel)",
        fontsize=12, fontweight="bold", color="#1e293b", pad=12
    )
    ax_net.set_xlim(-1.45, 1.45)
    ax_net.set_ylim(-1.35, 1.35)
    ax_net.set_aspect("equal")
    ax_net.axis("off")

    node_list = sorted(nodes.values(), key=lambda x: (x["tier"], -x["weight"], x["domain"]))
    n_nodes = len(node_list)
    positions: Dict[str, Tuple[float, float]] = {}

    if n_nodes == 0:
        ax_net.text(0, 0, "Chưa có cặp bằng chứng để hiển thị đồ thị", ha="center", va="center", fontsize=12, color="#64748b")
    elif n_nodes == 1:
        positions[node_list[0]["domain"]] = (0.0, 0.0)
    elif n_nodes == 2:
        positions[node_list[0]["domain"]] = (-0.72, 0.0)
        positions[node_list[1]["domain"]] = (0.72, 0.0)
    else:
        for idx, nd in enumerate(node_list):
            angle = math.pi / 2.0 - (2.0 * math.pi * idx / n_nodes)
            positions[nd["domain"]] = (0.88 * math.cos(angle), 0.82 * math.sin(angle))

    # Vẽ các cạnh nối giữa 2 nguồn (Edges)
    for ed in edges:
        u, v, rel = ed["u"], ed["v"], ed["relation"]
        if u not in positions or v not in positions:
            continue
        x1, y1 = positions[u]
        x2, y2 = positions[v]
        style = RELATION_STYLE.get(rel, RELATION_STYLE["CORROBORATING_STANCE"])
        rad = style["rad"]

        arrow = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="<->,head_length=7,head_width=5",
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"] + min(1.8, 0.35 * (ed["count"] - 1)),
            alpha=0.88,
            zorder=2,
        )
        ax_net.add_patch(arrow)

        # Nhãn đặt đúng trên đỉnh cung cong Bezier (arc3,rad bends toward (dy, -dx))
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        dx, dy = x2 - x1, y2 - y1
        nx, ny = dy, -dx
        norm = math.hypot(nx, ny) or 1.0
        offset = rad * 0.55
        lx = mx + (nx / norm) * offset
        ly = my + (ny / norm) * offset

        dt_str = ""
        if ed["min_dt"] is not None:
            if ed["min_dt"] < 48:
                dt_str = f", Δt={ed['min_dt']:.0f}h"
            else:
                dt_str = f", Δt={ed['min_dt']/24.0:.0f} ngày"
        edge_label = f"{style['short_vn']}\n({ed['count']} cặp{dt_str})"
        ax_net.text(
            lx, ly, edge_label,
            ha="center", va="center", fontsize=8.3, fontweight="bold",
            color=style["color"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor=style["color"], alpha=0.95, lw=1.2),
            zorder=8,
        )

    # Vẽ từng nút nguồn tin (Nodes) + nhãn gộp bài cùng tòa soạn (Self-loop badge)
    for nd in node_list:
        dom = nd["domain"]
        x, y = positions[dom]
        tier = nd["tier"]
        fill_c, border_c, _ = TIER_NODE_COLORS.get(tier, TIER_NODE_COLORS[2])

        radius = 0.22 + 0.04 * nd["weight"]
        circle = Circle((x, y), radius=radius, facecolor=fill_c, edgecolor=border_c, linewidth=2.6, zorder=5)
        ax_net.add_patch(circle)

        # Tên miền tự xuống dòng nếu quá dài (> 15 ký tự) để nằm gọn trong hình tròn
        if len(dom) > 15:
            mid = len(dom) // 2
            disp_dom = dom[:mid] + "\n" + dom[mid:]
            dom_y = y + 0.045
            tier_y = y - 0.095
        else:
            disp_dom = dom
            dom_y = y + 0.035
            tier_y = y - 0.065

        ax_net.text(
            x, dom_y, disp_dom,
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0f172a", zorder=6
        )
        w_init = nd.get("initial_weight", nd["weight"])
        w_prop = nd.get("propagated_weight", nd["weight"])
        if abs(w_prop - w_init) > 1e-3:
            w_label = f"T{tier} | {w_init:.2f}->w̃={w_prop:.2f}"
        else:
            w_label = f"Tier {tier} | w={nd['weight']:.2f}"
        ax_net.text(
            x, tier_y, w_label,
            ha="center", va="center", fontsize=7.8, color=border_c, fontweight="bold", zorder=6
        )

        # Nếu có các cặp bài cùng tòa soạn (SAME_NEWSROOM_SYNDICATION), hiển thị hộp vòng khuyên rõ ràng ngay trên đỉnh nút
        if nd["self_syndication_count"] > 0:
            badge_y = y + radius + 0.15 if y >= 0 else y - radius - 0.16
            ax_net.text(
                x, badge_y,
                f"[Gộp bài cùng tòa soạn: {nd['self_syndication_count']} cặp]\n(Độc lập biên tập Broder 1997)",
                ha="center", va="center", fontsize=8.0, fontweight="bold", color="#b45309",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#fef3c7", edgecolor="#d97706", lw=1.2),
                zorder=7,
            )

    # Chú giải (Legend) cho Panel A
    legend_patches = [
        mpatches.Patch(facecolor=TIER_NODE_COLORS[1][0], edgecolor=TIER_NODE_COLORS[1][1], label=TIER_NODE_COLORS[1][2], lw=1.8),
        mpatches.Patch(facecolor=TIER_NODE_COLORS[2][0], edgecolor=TIER_NODE_COLORS[2][1], label=TIER_NODE_COLORS[2][2], lw=1.8),
        mpatches.Patch(facecolor=TIER_NODE_COLORS[3][0], edgecolor=TIER_NODE_COLORS[3][1], label=TIER_NODE_COLORS[3][2], lw=1.8),
    ]
    ax_net.legend(
        handles=legend_patches, loc="lower center", bbox_to_anchor=(0.5, -0.08),
        ncol=1, fontsize=8.5, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1"
    )

    # =========================================================================
    # PANEL B (PHẢI): BIỂU ĐỒ THANH THỐNG KÊ QUAN HỆ CẶP BẰNG CHỨNG
    # =========================================================================
    ax_bar.set_facecolor("#f8fafc")
    ax_bar.set_title(
        "(B) Thống Kê Phân Bố Các Cặp Bằng Chứng Đã Đối Chiếu",
        fontsize=12, fontweight="bold", color="#1e293b", pad=12
    )

    categories = [
        ("Khớp số tuyệt đối\n(Exact Match)", int(pairwise_summary.get("corroborating_exact_pairs", 0)), "#16a34a"),
        ("Khớp làm tròn <0.15%\n(Rounding Tolerance)", int(pairwise_summary.get("corroborating_rounding_pairs", 0)), "#0d9488"),
        ("Đồng thuận chiều hướng\n(Corroborating Stance)", int(pairwise_summary.get("corroborating_stance_pairs", 0)), "#2563eb"),
        ("Gộp cùng tòa soạn\n(Same Newsroom)", int(pairwise_summary.get("same_newsroom_pairs", 0)), "#d97706"),
        ("Mâu thuẫn chéo\n(Conflicting Stance)", int(pairwise_summary.get("conflicting_pairs", 0)), "#dc2626"),
    ]

    labels = [c[0] for c in reversed(categories)]
    values = [c[1] for c in reversed(categories)]
    colors = [c[2] for c in reversed(categories)]

    y_pos = list(range(len(labels)))
    bars = ax_bar.barh(y_pos, values, color=colors, height=0.56, edgecolor="#1e293b", linewidth=0.8, alpha=0.9)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels, fontsize=9.5, fontweight="bold", color="#1e293b")
    max_val = max(values + [1])
    ax_bar.set_xlim(0, max_val * 1.25)
    ax_bar.set_xlabel("Số lượng cặp bằng chứng (Pairs)", fontsize=10, fontweight="bold", color="#334155")
    ax_bar.grid(axis="x", linestyle="--", alpha=0.5, color="#cbd5e1")

    for bar, v in zip(bars, values):
        ax_bar.text(
            bar.get_width() + max_val * 0.03,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v} cặp",
            va="center", ha="left", fontsize=10, fontweight="bold", color="#0f172a"
        )

    total_checked = int(pairwise_summary.get("num_pairs_checked", sum(values)))
    base_cs = pairwise_summary.get("base_CS")
    prop_cs = pairwise_summary.get("propagated_CS")
    kgat_line = ""
    if base_cs is not None and prop_cs is not None:
        kgat_line = f"\n• Lan truyền niềm tin KGAT (Hướng 2): CS gốc = {base_cs:.3f} -> CS̃ = {prop_cs:.3f}"
    summary_box_text = (
        f"TỔNG HỢP ĐỒ THỊ CHỨNG CỨ (KGAT):\n"
        f"• Tổng số cặp đã đối chiếu chéo: {total_checked} cặp\n"
        f"• Cặp đồng thuận số liệu & ngữ nghĩa: "
        f"{int(pairwise_summary.get('corroborating_exact_pairs', 0)) + int(pairwise_summary.get('corroborating_rounding_pairs', 0)) + int(pairwise_summary.get('corroborating_stance_pairs', 0))} cặp\n"
        f"• Cặp mâu thuẫn chéo (khác thời điểm/số liệu): {int(pairwise_summary.get('conflicting_pairs', 0))} cặp\n"
        f"• Cặp bài trùng tòa soạn (đã gộp Broder 1997): {int(pairwise_summary.get('same_newsroom_pairs', 0))} cặp"
        f"{kgat_line}"
    )
    ax_bar.text(
        0.02, -0.24, summary_box_text,
        transform=ax_bar.transAxes,
        fontsize=9.0, color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f1f5f9", edgecolor="#94a3b8", lw=1.2),
        verticalalignment="top",
    )

    return fig


def render_pairwise_graph_png_bytes(
    pairwise_summary: Dict[str, Any],
    claim_text: str = "",
    verdict: str = "",
    confidence_percent: Optional[float] = None,
) -> bytes:
    """Xuất trực tiếp biểu đồ KGAT Pairwise Graph ra mảng byte PNG để trả qua API hoặc nhúng vào Dashboard."""
    fig = render_pairwise_graph_figure(
        pairwise_summary=pairwise_summary,
        claim_text=claim_text,
        verdict=verdict,
        confidence_percent=confidence_percent,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def build_gold_screenshot_sample() -> Dict[str, Any]:
    """Dựng lại đúng dữ liệu ca kiểm thử Giá vàng thế giới (3.885 USD/ounce ~ 121,4 triệu đồng/lượng) trong ảnh của bạn."""
    return {
        "claim_text": "Giá vàng thế giới: Khoảng 3.885 USD/ounce, quy đổi tương đương khoảng 121,4 triệu đồng/lượng.",
        "verdict": "CONFIRMED_TRUE",
        "confidence_percent": 92.5,
        "pairwise_summary": {
            "num_pairs_checked": 37,
            "corroborating_exact_pairs": 9,
            "corroborating_rounding_pairs": 0,
            "corroborating_stance_pairs": 0,
            "conflicting_pairs": 22,
            "same_newsroom_pairs": 6,
            "pair_details": [
                {
                    "pair": "thoibaotaichinhvietnam.vn <-> cafef.vn",
                    "tiers": [2, 3],
                    "continuous_weights": [0.68, 0.20],
                    "stances": ["ENTAILMENT", "ENTAILMENT"],
                    "relation": "CORROBORATING_EXACT",
                    "time_delta_hours": 24.0,
                    "pair_count": 9,
                },
                {
                    "pair": "thoibaotaichinhvietnam.vn <-> cafef.vn",
                    "tiers": [2, 3],
                    "continuous_weights": [0.68, 0.20],
                    "stances": ["ENTAILMENT", "CONTRADICTION"],
                    "relation": "CONFLICTING_STANCE",
                    "time_delta_hours": 5640.0,
                    "pair_count": 22,
                },
                {
                    "pair": "thoibaotaichinhvietnam.vn <-> thoibaotaichinhvietnam.vn",
                    "tiers": [2, 2],
                    "continuous_weights": [0.68, 0.68],
                    "stances": ["ENTAILMENT", "ENTAILMENT"],
                    "relation": "SAME_NEWSROOM_SYNDICATION",
                    "time_delta_hours": 24.0,
                    "pair_count": 6,
                },
            ],
        },
    }


def build_multi_tier_thesis_sample() -> Dict[str, Any]:
    """Dựng biểu đồ mẫu chuẩn 3 tầng (Tier 1 + Tier 2 + Tier 3) đầy đủ 5 loại cạnh để đưa vào báo cáo Luận văn."""
    return {
        "claim_text": "Tại kỳ điều hành ngày 15/10/2026, giá xăng RON 95-III điều chỉnh lên mức 20.960 đồng/lít.",
        "verdict": "CONFIRMED_TRUE",
        "confidence_percent": 100.0,
        "pairwise_summary": {
            "num_pairs_checked": 15,
            "corroborating_exact_pairs": 6,
            "corroborating_rounding_pairs": 3,
            "corroborating_stance_pairs": 2,
            "conflicting_pairs": 2,
            "same_newsroom_pairs": 2,
            "pair_details": [
                {
                    "pair": "chinhphu.vn <-> vnanet.vn",
                    "tiers": [1, 1],
                    "continuous_weights": [1.00, 1.00],
                    "stances": ["ENTAILMENT", "ENTAILMENT"],
                    "relation": "CORROBORATING_EXACT",
                    "time_delta_hours": 1.5,
                    "pair_count": 3,
                },
                {
                    "pair": "chinhphu.vn <-> vnexpress.net",
                    "tiers": [1, 2],
                    "continuous_weights": [1.00, 0.68],
                    "stances": ["ENTAILMENT", "ENTAILMENT"],
                    "relation": "CORROBORATING_EXACT",
                    "time_delta_hours": 2.0,
                    "pair_count": 3,
                },
                {
                    "pair": "vnexpress.net <-> tuoitre.vn",
                    "tiers": [2, 2],
                    "continuous_weights": [0.68, 0.72],
                    "stances": ["ENTAILMENT", "ENTAILMENT"],
                    "relation": "CORROBORATING_ROUNDING_TOLERANCE",
                    "time_delta_hours": 3.0,
                    "pair_count": 3,
                },
                {
                    "pair": "tuoitre.vn <-> tuoitre.vn",
                    "tiers": [2, 2],
                    "continuous_weights": [0.72, 0.72],
                    "stances": ["ENTAILMENT", "ENTAILMENT"],
                    "relation": "SAME_NEWSROOM_SYNDICATION",
                    "time_delta_hours": 4.0,
                    "pair_count": 2,
                },
                {
                    "pair": "vnexpress.net <-> cafef.vn",
                    "tiers": [2, 3],
                    "continuous_weights": [0.68, 0.20],
                    "stances": ["ENTAILMENT", "CONTRADICTION"],
                    "relation": "CONFLICTING_STANCE",
                    "time_delta_hours": 720.0,
                    "pair_count": 2,
                },
            ],
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Xuất ảnh PNG cho Đồ thị Đối chiếu Cặp Bằng chứng (KGAT Pairwise Graph)")
    parser.add_argument("--log-id", type=str, default="", help="Mã log_id từ server đang chạy (nếu có)")
    parser.add_argument("--api", type=str, default="http://127.0.0.1:8000", help="Địa chỉ Local Edge Node API")
    parser.add_argument("--out-dir", type=str, default="", help="Thư mục lưu ảnh PNG")
    args = parser.parse_args()

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    out_dir = args.out_dir or os.path.join(repo_root, "thesis_output")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Nếu người dùng truyền --log-id hoặc server đang chạy có log mới nhất, thử lấy từ API
    fetched_live = False
    if args.log_id:
        try:
            import requests
            url = f"{args.api}/verification-details?log_id={args.log_id}"
            resp = requests.get(url, timeout=5)
            if resp.ok:
                data = resp.json()
                pw = data.get("pairwise_summary")
                if pw and pw.get("num_pairs_checked", 0) > 0:
                    png_bytes = render_pairwise_graph_png_bytes(
                        pw,
                        claim_text=data.get("response_text") or data.get("claim") or "",
                        verdict=data.get("verdict") or "",
                        confidence_percent=data.get("confidence_percent"),
                    )
                    live_path = os.path.join(out_dir, f"kgat_pairwise_{args.log_id[:8]}.png")
                    with open(live_path, "wb") as f:
                        f.write(png_bytes)
                    print(f"[OK] Đã xuất ảnh đồ thị từ log_id={args.log_id} tại: {live_path}")
                    fetched_live = True
        except Exception as exc:
            print(f"[Info] Không lấy trực tiếp từ API ({exc}), chuyển sang xuất bộ ảnh chuẩn...")

    # 2. Luôn xuất ảnh PNG cho ca Giá vàng trong screenshot của bạn + ảnh mẫu 3 tầng cho Luận văn
    gold_sample = build_gold_screenshot_sample()
    gold_path = os.path.join(out_dir, "kgat_pairwise_graph_gold_case.png")
    with open(gold_path, "wb") as f:
        f.write(render_pairwise_graph_png_bytes(
            gold_sample["pairwise_summary"],
            claim_text=gold_sample["claim_text"],
            verdict=gold_sample["verdict"],
            confidence_percent=gold_sample["confidence_percent"],
        ))
    print(f"[OK] Đã xuất ảnh Đồ thị KGAT (Ca Giá Vàng của bạn): {gold_path}")

    multi_sample = build_multi_tier_thesis_sample()
    multi_path = os.path.join(out_dir, "kgat_pairwise_graph_thesis_demo.png")
    with open(multi_path, "wb") as f:
        f.write(render_pairwise_graph_png_bytes(
            multi_sample["pairwise_summary"],
            claim_text=multi_sample["claim_text"],
            verdict=multi_sample["verdict"],
            confidence_percent=multi_sample["confidence_percent"],
        ))
    print(f"[OK] Đã xuất ảnh Đồ thị KGAT 3 Tầng (Minh họa Luận văn): {multi_path}")


if __name__ == "__main__":
    main()
