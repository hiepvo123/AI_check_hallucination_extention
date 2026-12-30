# -*- coding: utf-8 -*-
"""
Generates 6 Publication-Grade 300-DPI Figures for Chapter 4
===========================================================
Reads live experimental outputs from `report/chapter4_experiment_results.json`
and renders IEEE-styled figures into both `report/figures/` and `report/latex/figures/`:
  - fig4_1_comparative_baselines.png
  - fig4_2_hallucination_type_breakdown.png
  - fig4_3_ablation_study.png
  - fig4_4_conformal_calibration.png
  - fig4_5_latency_breakdown.png
  - fig4_6_confusion_matrices.png
"""

from __future__ import annotations
import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JSON_PATH = os.path.join(ROOT_DIR, "report", "chapter4_experiment_results.json")
FIG_DIR = os.path.join(ROOT_DIR, "report", "figures")
LATEX_FIG_DIR = os.path.join(ROOT_DIR, "report", "latex", "figures")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})

# Colorblind-safe academic palette (Navy, Steel, Amber, Crimson, Slate)
C_B1 = "#8c96c6"     # Muted lavender-slate (B1: NLI Top-1)
C_B2 = "#6baed6"     # Steel blue (B2: Unweighted RAG+NLI)
C_B3 = "#fd8d3c"     # Warm amber (B3: TSCV-NLI)
C_DD = "#18408e"     # HCM-IU Deep Navy (Proposed DD-MSV)
C_RED = "#c0392b"
C_TEAL = "#1b7837"


def save_both(fig: plt.Figure, filename: str) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(LATEX_FIG_DIR, exist_ok=True)
    p1 = os.path.join(FIG_DIR, filename)
    p2 = os.path.join(LATEX_FIG_DIR, filename)
    fig.savefig(p1, dpi=300, bbox_inches="tight", facecolor="white")
    shutil.copy2(p1, p2)
    plt.close(fig)
    print(f"[Saved 300-DPI] {filename}")


def plot_fig4_1(data: dict) -> None:
    c180 = data["combined_180_comparative_and_ablation"]
    s150 = data["suite_a_hallubench_150"]
    mc30 = data["suite_c_mixed_compound_30"]["comparative_metrics"]

    methods = ["B1_NLI_TOP1", "B2_RAG_NLI_MAJ", "B3_TSCV_NLI", "DD_MSV_FULL"]
    m_labels = ["B1: Neural NLI\n(Top-1)", "B2: Multi-Source\nRAG + NLI", "B3: Tiered-Source\nTSCV + NLI", "DD-MSV\n(Proposed)"]
    colors = [C_B1, C_B2, C_B3, C_DD]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # Panel (a): Global Metrics on Combined N=180
    metric_keys = ["overall_accuracy_pct", "macro_f1_pct", "e2e_hallucination_detection_rate_pct", "selective_accuracy_pct"]
    metric_names = ["Overall\nAccuracy", "Macro-F1\n(Covered)", "Hallucination\nDetection Rate", "Selective\nAccuracy"]
    x = np.arange(len(metric_names))
    w = 0.19

    for idx, (m, lbl, col) in enumerate(zip(methods, m_labels, colors)):
        vals = [c180[m][k] for k in metric_keys]
        bars = ax1.bar(x + (idx - 1.5) * w, vals, width=w, label=lbl.replace("\n", " "), color=col, edgecolor="#222222", linewidth=0.6)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.1, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if m == "DD_MSV_FULL" else "normal")

    ax1.set_xticks(x)
    ax1.set_xticklabels(metric_names)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) Comparative Performance on Combined Suite (N = 180)")
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92)

    # Panel (b): Per-Domain Breakdown (Law N=50, News N=50, Math N=50, Mixed-Compound N=30)
    dom_names = ["Statutory Law\n(N = 50)", "News & Policy\n(N = 50)", "GDPT Math\n(N = 50)", "Mixed-Compound\n(N = 30)"]
    x2 = np.arange(len(dom_names))
    for idx, (m, lbl, col) in enumerate(zip(methods, m_labels, colors)):
        vals2 = [
            s150[m]["per_domain_accuracy_pct"]["law"],
            s150[m]["per_domain_accuracy_pct"]["parent_news"],
            s150[m]["per_domain_accuracy_pct"]["math_textbook"],
            mc30[m]["overall_accuracy_pct"],
        ]
        bars2 = ax2.bar(x2 + (idx - 1.5) * w, vals2, width=w, label=lbl.replace("\n", " "), color=col, edgecolor="#222222", linewidth=0.6)
        for b in bars2:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.1, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if m == "DD_MSV_FULL" else "normal")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(dom_names)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("End-to-End Verdict Accuracy (%)")
    ax2.set_title("(b) Domain-Stratified Accuracy Across Benchmark Suites")

    fig.tight_layout(pad=1.6)
    save_both(fig, "fig4_1_comparative_baselines.png")


def plot_fig4_2(data: dict) -> None:
    s150 = data["suite_a_hallubench_150"]
    sb = data["suite_b_gdpt_curriculum_50"]

    ht_order = [
        ("Factual_Gold", "Factual Ground Truth (n=49)"),
        ("Numeric_Distortion", "Numeric Distortion (n=29)"),
        ("Polarity_Reversal", "Polarity Reversal (n=14)"),
        ("Symbolic_Formula_Error", "Symbolic Formula Error (n=10)"),
        ("Retail_Rounding_Tolerance", "Retail Rounding Tolerance (n=8)"),
        ("Temporal_Supersession", "Temporal Supersession (n=8)"),
        ("Multimodal_Graph_Hallucination", "Analytic Function/Graph (n=8)"),
        ("Lex_Posterior_Outdated", "Superseded Legal Provision (n=7)"),
        ("Lexical_Math_Contrast", "Math Lexical Minimal Pair (n=7)"),
        ("Editorial_Syndication", "Editorial Syndication (n=6)"),
        ("KG_Constant_Error", "Mathematical Constant/KG (n=4)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    y = np.arange(len(ht_order))
    h_bar = 0.26
    b1_vals = [s150["B1_NLI_TOP1"]["per_hallucination_type"][k]["accuracy_pct"] for k, _ in ht_order]
    b3_vals = [s150["B3_TSCV_NLI"]["per_hallucination_type"][k]["accuracy_pct"] for k, _ in ht_order]
    dd_vals = [s150["DD_MSV_FULL"]["per_hallucination_type"][k]["accuracy_pct"] for k, _ in ht_order]

    ax1.barh(y + h_bar, b1_vals, height=h_bar, label="B1: Neural NLI Top-1", color=C_B1, edgecolor="#222", linewidth=0.5)
    ax1.barh(y, b3_vals, height=h_bar, label="B3: TSCV + NLI", color=C_B3, edgecolor="#222", linewidth=0.5)
    bars_dd = ax1.barh(y - h_bar, dd_vals, height=h_bar, label="DD-MSV (Proposed)", color=C_DD, edgecolor="#222", linewidth=0.5)

    for b in bars_dd:
        w_val = b.get_width()
        ax1.text(w_val + 1.2, b.get_y() + b.get_height() / 2, f"{w_val:.0f}%", va="center", ha="left", fontsize=7.8, fontweight="bold", color=C_DD)

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in ht_order], fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 115)
    ax1.set_xlabel("Detection / Verification Accuracy (%)")
    ax1.set_title("(a) Accuracy by Perturbation Category (VN-HalluBench-150)", pad=26)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, facecolor="white", fontsize=8.0)

    # Panel (b): Difficulty Tiers + GDPT-Curriculum-50 Live Retrieval & Out-of-Scope Abstention
    cats = [
        "Easy\n(n=47)",
        "Medium\n(n=51)",
        "Hard\n(n=52)",
        "GDPT Math\nSQLite\n(n=40)",
        "OOS STEM\nSafe Abstain\n(n=10)",
    ]
    b1_p2 = [
        s150["B1_NLI_TOP1"]["per_difficulty_accuracy_pct"]["Easy"],
        s150["B1_NLI_TOP1"]["per_difficulty_accuracy_pct"]["Medium"],
        s150["B1_NLI_TOP1"]["per_difficulty_accuracy_pct"]["Hard"],
        sb["in_scope_nli_top1"]["overall_accuracy_pct"],
        round(100.0 - sb["out_of_scope_nli_false_alarm_rate_pct"], 1),
    ]
    dd_p2 = [
        s150["DD_MSV_FULL"]["per_difficulty_accuracy_pct"]["Easy"],
        s150["DD_MSV_FULL"]["per_difficulty_accuracy_pct"]["Medium"],
        s150["DD_MSV_FULL"]["per_difficulty_accuracy_pct"]["Hard"],
        sb["in_scope_dd_msv_cgv"]["overall_accuracy_pct"],
        round(100.0 - sb["out_of_scope_cgv_false_alarm_rate_pct"], 1),
    ]
    x2 = np.arange(len(cats))
    w2 = 0.34
    r1 = ax2.bar(x2 - w2 / 2, b1_p2, width=w2, label="B1: Neural NLI Top-1", color=C_B1, edgecolor="#222", linewidth=0.6)
    r2 = ax2.bar(x2 + w2 / 2, dd_p2, width=w2, label="DD-MSV / CGV (Proposed)", color=C_DD, edgecolor="#222", linewidth=0.6)
    for bars in (r1, r2):
        for b in bars:
            hv = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, hv + 1.2, f"{hv:.1f}%", ha="center", va="bottom", fontsize=8.0)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=8.3)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Accuracy / Safe Handling Rate (%)")
    ax2.set_title("(b) Difficulty Tiers & Live SQLite Curriculum Eval", pad=26)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, facecolor="white", fontsize=8.0)

    fig.tight_layout(pad=1.6)
    save_both(fig, "fig4_2_hallucination_type_breakdown.png")


def plot_fig4_3(data: dict) -> None:
    c180 = data["combined_180_comparative_and_ablation"]
    full_acc = c180["DD_MSV_FULL"]["overall_accuracy_pct"]

    abl_Order = [
        ("DD_MSV_FULL", "Full DD-MSV Framework (Proposed)"),
        ("ABL_NO_CONFORMAL", "w/o Split Conformal Calibration"),
        ("ABL_NO_CONSENSUS_DEDUP", "w/o Tiered Consensus & Shingle Dedup"),
        ("ABL_NO_TEMPORAL_SCOPE", "w/o Temporal Decay & CDSI Scope Guard"),
        ("ABL_NO_VN_DECOMPOSER", "w/o 4-Level Vietnamese Micro-Slot Decomposer"),
        ("ABL_NO_SYMBOLIC_CAS", "w/o Symbolic Math SymPy CAS & Graph Check"),
        ("ABL_NO_LEGAL_GUARDS", "w/o Statutory Legal Penalty/Interval Matrix"),
    ]

    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    y = np.arange(len(abl_Order))
    accs = [c180[k]["overall_accuracy_pct"] for k, _ in abl_Order]
    ci_lows = [accs[i] - c180[abl_Order[i][0]]["wilson_95_ci"][0] for i in range(len(abl_Order))]
    ci_highs = [c180[abl_Order[i][0]]["wilson_95_ci"][1] - accs[i] for i in range(len(abl_Order))]
    bar_colors = [C_DD if i == 0 else "#4a6fa5" for i in range(len(abl_Order))]

    bars = ax.barh(
        y, accs, height=0.58, color=bar_colors, edgecolor="#1b263b", linewidth=0.7,
        xerr=[ci_lows, ci_highs], capsize=3.5, error_kw={"elinewidth": 1.0, "ecolor": "#333333"}
    )

    for idx, b in enumerate(bars):
        wv = b.get_width()
        hi = ci_highs[idx]
        delta = wv - full_acc
        delta_str = " (Reference)" if idx == 0 else f" ({delta:+.2f} pp)"
        ax.text(
            wv + hi + 0.9, b.get_y() + b.get_height() / 2,
            f"{wv:.2f}%{delta_str}",
            va="center", ha="left", fontsize=8.8,
            fontweight="bold" if idx == 0 else "normal",
            color=C_DD if idx == 0 else "#222222",
        )

    ax.axvline(full_acc, color=C_RED, linestyle=":", linewidth=1.2, alpha=0.75)
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in abl_Order], fontsize=9.2)
    ax.invert_yaxis()
    ax.set_xlim(55, 110)
    ax.set_xlabel("Overall Verdict Accuracy on Combined Benchmark N = 180 (%) with 95% Wilson CI")
    ax.set_title("Component-Wise Ablation Study of the Proposed DD-MSV Architecture (N = 180)")

    fig.tight_layout()
    save_both(fig, "fig4_3_conformal_or_ablation_tmp.png")
    # Rename properly to fig4_3_ablation_study.png
    for d in (FIG_DIR, LATEX_FIG_DIR):
        src = os.path.join(d, "fig4_3_conformal_or_ablation_tmp.png")
        dst = os.path.join(d, "fig4_3_ablation_study.png")
        if os.path.exists(src):
            shutil.move(src, dst)
    print("[Renamed] fig4_3_ablation_study.png")


def plot_fig4_4(data: dict) -> None:
    sweep = data["conformal_calibration_sweep"]
    c3_sim = data["online_c3_bayesian_convergence"]["trajectories"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))

    # Panel (a): Split Conformal Coverage vs Target 1 - alpha & Selective FDR
    targets = [r["target_coverage_pct"] for r in sweep]
    emp_covs = [r["empirical_coverage_pct"] for r in sweep]
    fdrs = [r["selective_fdr_risk_pct"] if r["selective_fdr_risk_pct"] is not None else float("nan") for r in sweep]
    defined_fdrs = [r["selective_fdr_risk_pct"] for r in sweep if r["selective_fdr_risk_pct"] is not None]

    ax1.plot([78, 100], [78, 100], linestyle="--", color="#666666", linewidth=1.2, label="Target coverage")
    ax1.plot(targets, emp_covs, marker="o", linewidth=2.2, color=C_DD, markersize=6.5, label="Measured label coverage")

    ax1_twin = ax1.twinx()
    ax1_twin.spines["top"].set_visible(False)
    ax1_twin.plot(targets, fdrs, marker="s", linestyle="-.", linewidth=1.8, color=C_RED, markersize=5.5, label="Error among definite answers")
    ax1_twin.set_ylabel("Error among definite answers (%)", color=C_RED)
    ax1_twin.tick_params(axis="y", labelcolor=C_RED)
    ax1_twin.set_ylim(-0.5, max(12.0, max(defined_fdrs, default=0.0) + 3.0))

    ax1.set_xlim(78, 100.5)
    ax1.set_ylim(max(0, min(78, min(emp_covs) - 4)), 102)
    ax1.set_xlabel("Target Coverage Level 1 - α (%)")
    ax1.set_ylabel("Empirical Coverage P(Y ∈ C_α(X)) (%)")
    ax1.set_title("(a) Label coverage and decision error")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right", frameon=True, facecolor="white", fontsize=8.2)

    # Panel (b): Multi-Round Online Bayesian C3 Source Weight Convergence (T = 30 rounds, k_sh = 10)
    t_d1 = c3_sim["D1_New_Trustworthy_Community_Source"]
    t_d2 = c3_sim["D2_Degrading_Clickbait_Tier2_Source"]
    t_d3 = c3_sim["D3_Stable_Official_Tier1_Portal"]

    rounds = [pt["round"] for pt in t_d1]
    ax2.plot(rounds, [pt["w_final"] for pt in t_d3], marker="^", linewidth=2.0, color=C_DD, label="D3: Official Tier-1 Portal (Prior=1.00, Acc=100%)")
    ax2.plot(rounds, [pt["w_final"] for pt in t_d1], marker="o", linewidth=2.0, color=C_TEAL, label="D1: Accurate Tier-3 Source (Prior=0.32 → 0.83)")
    ax2.plot(rounds, [pt["w_final"] for pt in t_d2], marker="v", linewidth=2.0, color=C_RED, label="D2: Degrading Tier-2 Outlet (Prior=0.66 → 0.16)")
    ax2.axhline(0.60, color="#888888", linestyle=":", linewidth=1.0, label="Default Tier-2 Baseline Weight (0.60)")

    ax2.set_xlabel("Cumulative Verified HITL Feedback Rounds (T)")
    ax2.set_ylabel("Posterior Source Weight w_final(d)")
    ax2.set_ylim(0.0, 1.12)
    ax2.set_title("(b) Empirical Bayes C3 Source Weight Adaptation (k = 10)")
    ax2.legend(loc="center right", frameon=True, facecolor="white", fontsize=8.0)

    fig.tight_layout(pad=1.6)
    save_both(fig, "fig4_4_conformal_calibration.png")


def plot_fig4_5(data: dict) -> None:
    prof = data["latency_and_memory_profile"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6))

    # Panel (a): Stage-wise DD-MSV CPU Latency
    stages = [
        "Stage 1:\nVN Decomposer\n& Routing",
        "Stage 2:\nSQLite Retrieval\n& Shingle Dedup",
        "Stage 3:\nDomain Guards\n& SymPy CAS",
        "Stage 4:\nConformal Set\n& Span Repair",
    ]
    keys = [
        "stage1_decomposition_routing",
        "stage2_local_retrieval_dedup",
        "stage3_domain_verification_cas",
        "stage4_conformal_span_repair",
    ]
    means = [prof[k]["mean_ms"] for k in keys]
    p95s = [prof[k]["p95_ms"] for k in keys]

    x = np.arange(len(stages))
    w = 0.34
    b_mean = ax1.bar(x - w / 2, means, width=w, label="Mean Latency (ms)", color=C_DD, edgecolor="#222", linewidth=0.6)
    b_p95 = ax1.bar(x + w / 2, p95s, width=w, label="P95 Tail Latency (ms)", color=C_B2, edgecolor="#222", linewidth=0.6)

    for bars in (b_mean, b_p95):
        for b in bars:
            hv = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, hv + 0.3, f"{hv:.2f}", ha="center", va="bottom", fontsize=8.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=8.5)
    ax1.set_ylim(0, max(p95s) * 1.28 + 2.0)
    ax1.set_ylabel("Execution Time on Intel Core i7-1260P (ms)")
    ax1.set_title("(a) Stage-Wise Local CPU Latency of DD-MSV")
    ax1.legend(loc="upper right", frameon=True, facecolor="white")

    # Panel (b): End-to-End CPU Latency Comparison vs Neural Cross-Encoder NLI
    comp_labels = [
        "DD-MSV Local\nPipeline (Full)",
        "B1: Neural NLI\n(Single Snippet)",
        "B2: Neural NLI\n(Multi-Snippet RAG)",
    ]
    c_means = [
        prof["total_dd_msv_local_cpu"]["mean_ms"],
        prof["baseline_nli_top1_cpu"]["mean_ms"],
        prof["baseline_nli_multisource_cpu"]["mean_ms"],
    ]
    c_p95s = [
        prof["total_dd_msv_local_cpu"]["p95_ms"],
        prof["baseline_nli_top1_cpu"]["p95_ms"],
        prof["baseline_nli_multisource_cpu"]["p95_ms"],
    ]
    x2 = np.arange(len(comp_labels))
    r1 = ax2.bar(x2 - w / 2, c_means, width=w, label="Mean Latency (ms)", color=[C_DD, C_B1, C_B3], edgecolor="#222", linewidth=0.6)
    r2 = ax2.bar(x2 + w / 2, c_p95s, width=w, label="P95 Tail Latency (ms)", color="#a6bddb", edgecolor="#222", linewidth=0.6)
    for bars in (r1, r2):
        for b in bars:
            hv = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, hv + 1.5, f"{hv:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(comp_labels, fontsize=8.8)
    ax2.set_ylim(0, max(c_p95s) * 1.25)
    ax2.set_ylabel("Wall-Clock Latency per Claim (ms)")
    ax2.set_title("(b) End-to-End Sub-Second CPU Latency Profile")
    ax2.legend(loc="upper right", frameon=True, facecolor="white")

    fig.tight_layout(pad=1.6)
    save_both(fig, "fig4_5_latency_breakdown.png")


def plot_fig4_6(data: dict) -> None:
    c180 = data["combined_180_comparative_and_ablation"]
    labels = ["CONFIRMED_TRUE", "CONFIRMED_FALSE", "CONTESTED", "INSUFFICIENT_EVIDENCE"]
    short_lbls = ["CONF.\nTRUE", "CONF.\nFALSE", "CON-\nTESTED", "INSUFF.\nEVID."]

    cm_b1 = np.array([[c180["B1_NLI_TOP1"]["confusion_matrix_4x4"][g][p] for p in labels] for g in labels])
    cm_dd = np.array([[c180["DD_MSV_FULL"]["confusion_matrix_4x4"][g][p] for p in labels] for g in labels])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9))

    for ax, cm, title, cmap_name in [
        (ax1, cm_b1, f"(a) B1: Neural NLI Top-1 (Acc = {c180['B1_NLI_TOP1']['overall_accuracy_pct']}%)", "Oranges"),
        (ax2, cm_dd, f"(b) Proposed DD-MSV (Acc = {c180['DD_MSV_FULL']['overall_accuracy_pct']}%)", "Blues"),
    ]:
        ax.grid(False)
        im = ax.imshow(cm, cmap=cmap_name, aspect="equal")
        vmax = cm.max() if cm.max() > 0 else 1
        for i in range(4):
            for j in range(4):
                val = cm[i, j]
                txt_col = "white" if val > 0.55 * vmax else "#111111"
                ax.text(j, i, str(val), ha="center", va="center", color=txt_col, fontsize=10.5, fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(short_lbls, fontsize=8.5)
        ax.set_yticklabels(short_lbls, fontsize=8.5)
        ax.set_xlabel("Predicted Verdict")
        ax.set_ylabel("Ground-Truth Label")
        ax.set_title(title, fontsize=10.5, pad=10)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#444444")

    fig.tight_layout(pad=1.6)
    save_both(fig, "fig4_6_confusion_matrices.png")


def plot_fig4_7(data: dict) -> None:
    sens = data["hyperparameter_sensitivity"]
    tau_sw = sens["tau_sweep"]
    k_sw = sens["k_shrinkage_sweep"]
    eps_sw = sens["rounding_tolerance_sweep"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.3))

    # Panel (a): Consensus Threshold tau
    taus = [r["tau"] for r in tau_sw]
    n_accs = [r["news_acc_pct"] for r in tau_sw]
    s_safe = [r["syndication_safety_rate_pct"] for r in tau_sw]
    ax1.plot(taus, n_accs, marker="o", linewidth=2.1, color=C_DD, label="News Accuracy (%)")
    ax1.plot(taus, s_safe, marker="s", linestyle="--", linewidth=1.9, color=C_TEAL, label="Syndication Safety (%)")
    ax1.axvline(1.585, color=C_RED, linestyle=":", linewidth=1.3, label="Default τ = log₂(3)")
    ax1.axvspan(1.0, 1.62, color=C_DD, alpha=0.09)
    ax1.set_ylim(-5, 110)
    ax1.set_xlabel("Consensus Threshold τ")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) Threshold τ Phase Transition")
    ax1.legend(loc="lower left", frameon=True, facecolor="white", fontsize=7.8)

    # Panel (b): Bayesian Shrinkage Prior k_sh
    ks = [r["k"] for r in k_sw]
    shocks = [r["single_outlier_weight_shock"] for r in k_sw]
    ax2.plot(ks, shocks, marker="D", linewidth=2.1, color=C_B3, label="1-Outlier Weight Shock |Δw|")
    ax2.axvline(10, color=C_DD, linestyle=":", linewidth=1.4, label="Default k_sh = 10")
    ax2.scatter([10], [0.0505], color=C_DD, s=55, zorder=5)
    ax2.annotate("k=10 (Δw=0.051)", xy=(10, 0.0505), xytext=(15, 0.11),
                 arrowprops=dict(arrowstyle="->", color=C_DD, lw=1.0), fontsize=8.2, fontweight="bold", color=C_DD)
    ax2.set_xlabel("Bayesian Shrinkage Strength k_sh")
    ax2.set_ylabel("Single-Outlier Posterior Drift |Δw|")
    ax2.set_ylim(0, 0.31)
    ax2.set_title("(b) Shrinkage k_sh Stability")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.8)

    # Panel (c): Retail Rounding Tolerance eps_round
    eps = [r["epsilon_pct"] for r in eps_sw]
    rec = [r["fuel_rounding_recall_pct"] for r in eps_sw]
    bprec = [r["boundary_precision_pct"] for r in eps_sw]
    ax3.plot(eps, rec, marker="o", linewidth=2.1, color=C_DD, label="Fuel Rounding Recall (%)")
    ax3.plot(eps, bprec, marker="^", linestyle="-.", linewidth=1.9, color=C_RED, label="Boundary Precision (%)")
    ax3.axvline(0.15, color=C_TEAL, linestyle=":", linewidth=1.4, label="Default ε = 0.15%")
    ax3.set_ylim(-5, 112)
    ax3.set_xlabel("Relative Rounding Tolerance ε (%)")
    ax3.set_ylabel("Percentage (%)")
    ax3.set_title("(c) Rounding Tolerance ε Trade-off")
    ax3.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.8)

    fig.tight_layout(pad=1.5)
    save_both(fig, "fig4_7_sensitivity_surfaces.png")


def plot_fig4_8(data: dict) -> None:
    with open(os.path.join(ROOT_DIR, "report", "week1_oracle.json"), encoding="utf8") as f:
        audit = json.load(f)["compound"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    sw = audit["mean_sw_factscore_by_type"]
    tokens = audit["macro_token_pct"]
    panels = [
        ("Mean predicted SW-FActScore", ["True (10)", "Mixed (13)", "False (7)"],
         [sw[k] for k in ("FULL_TRUTH", "HALF_TRUTH_PARTIAL_HALLUCINATION", "FULL_HALLUCINATION")]),
        ("Localization across 16 annotated claims", ["Exact", "Precision", "Recall", "F1", "IoU"],
         [audit["span_repair_localization_rate_pct"]] + [tokens[k] for k in ("precision", "recall", "f1", "iou")])]
    for ax, (title, labels, values) in zip(axes, panels):
        bars = ax.bar(labels, values, color=[C_TEAL, C_B3, C_RED, C_TEAL, C_B3][:len(labels)], width=.65)
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set_ylim(0, 106)
        ax.set_ylabel("Percent")
        ax.set_title(title)
    fig.tight_layout(pad=1.6)
    save_both(fig, "week1_compound.png")


def main():
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    plot_fig4_1(data)
    plot_fig4_2(data)
    plot_fig4_3(data)
    plot_fig4_4(data)
    plot_fig4_5(data)
    plot_fig4_6(data)
    plot_fig4_7(data)
    plot_fig4_8(data)
    print("All 8 Chapter 4 figures generated successfully.")


if __name__ == "__main__":
    main()
