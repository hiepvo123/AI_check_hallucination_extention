"""
Generate 300-DPI Academic UML & System Architecture Figures for Chapter 3
=========================================================================
Outputs all 10 publication-grade figures into BOTH report/figures/ and report/latex/figures/:
  1. fig3_1_use_case.png            - UML Use Case Diagram (UC1a/b «include», UC1c/d «extend»)
  2. fig3_2_act_master_verify.png   - Activity Diagram 1: End-to-End Verification & 4-Way Conformal Outcomes
  3. fig3_3_act_news_law.png        - Activity Diagram 2: Multi-Source News & Statutory Law (30d API + 24h/w_temp)
  4. fig3_4_act_math_cgv.png        - Activity Diagram 3: Curriculum-Grounded Symbolic Math (Priority Cascade + NLI Gate)
  5. fig3_5_act_trust_hub.png       - Activity Diagram 4: Trust Profile, HITL (k_sh*w_prior + c_d) & Domain Pack Sync
  6. fig3_6_seq_verify_news_law.png - Sequence Diagram 1: News/Law + 3-Way Conformal (|C|=1, |C|=2 Contested, |C|=0)
  7. fig3_7_seq_math_cgv.png        - Sequence Diagram 2: Math CGV + Out-of-Scope Abstention + Conformal Return
  8. fig3_8_seq_trust_hub.png       - Sequence Diagram 3: Trust Customization, HITL Bayesian & Domain Hub Sync
  9. fig3_9_architecture.png        - 5-Layer Client-Edge System Architecture (Offline Models + Clear SQLite Scope)
  10. fig3_10_overall_pipeline.png  - 7-Stage Pipeline Overview (Other Domain + Stage 5 News/Law Bypass)
"""

import os
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, Polygon, Circle, Rectangle

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT_DIR, "report", "figures")
LATEX_FIG_DIR = os.path.join(ROOT_DIR, "report", "latex", "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LATEX_FIG_DIR, exist_ok=True)

# Pure Black-and-White / Print-Ready Monochrome UML Palette
NAVY = "#000000"
SLATE = "#1F1F1F"
LIGHT_BLUE = "#FFFFFF"
LIGHT_GREEN = "#F3F3F3"
GREEN_BORDER = "#000000"
LIGHT_AMBER = "#FFFFFF"
AMBER_BORDER = "#262626"
LIGHT_PURPLE = "#EBEBEB"
PURPLE_BORDER = "#000000"
LIGHT_GRAY = "#F7F7F7"
GRAY_BORDER = "#404040"
LIGHT_RED = "#EFEFEF"
RED_BORDER = "#000000"


def save_both(fig, filename):
    p1 = os.path.join(OUT_DIR, filename)
    p2 = os.path.join(LATEX_FIG_DIR, filename)
    fig.savefig(p1, dpi=300, bbox_inches="tight", pad_inches=0.08)
    shutil.copy2(p1, p2)
    plt.close(fig)


def draw_stick_actor(ax, x, y, label, scale=1.0):
    head = Circle((x, y + 0.45 * scale), 0.16 * scale, facecolor="white", edgecolor=NAVY, lw=1.8, zorder=4)
    ax.add_patch(head)
    ax.plot([x, x], [y + 0.29 * scale, y - 0.15 * scale], color=NAVY, lw=1.8, zorder=4)
    ax.plot([x - 0.28 * scale, x + 0.28 * scale], [y + 0.14 * scale, y + 0.14 * scale], color=NAVY, lw=1.8, zorder=4)
    ax.plot([x, x - 0.22 * scale], [y - 0.15 * scale, y - 0.50 * scale], color=NAVY, lw=1.8, zorder=4)
    ax.plot([x, x + 0.22 * scale], [y - 0.15 * scale, y - 0.50 * scale], color=NAVY, lw=1.8, zorder=4)
    ax.text(x, y - 0.68 * scale, label, ha="center", va="top", fontsize=9.2, fontweight="bold", color=SLATE)


def draw_box(ax, x, y, w, h, text, fc=LIGHT_BLUE, ec=NAVY, fontsize=8.8, bold=False, rounded=True, align="center"):
    style = "round,pad=0.05,rounding_size=0.11" if rounded else "square,pad=0.04"
    patch = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=style, facecolor=fc, edgecolor=ec, lw=1.4, zorder=3)
    ax.add_patch(patch)
    weight = "bold" if bold else "normal"
    tx = x if align == "center" else (x - w / 2 + 0.16)
    ax.text(tx, y, text, ha=align, va="center", fontsize=fontsize, fontweight=weight, color="#000000", zorder=4)


def draw_diamond(ax, x, y, w, h, text, fc="#F5F5F5", ec="#000000", fontsize=8.3):
    pts = [(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)]
    poly = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=1.4, zorder=3)
    ax.add_patch(poly)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, fontweight="bold", color="#000000", zorder=4)


def arrow(ax, x1, y1, x2, y2, label="", dashed=False, color=SLATE, lx=0.0, ly=0.0, fontsize=7.8, rad=0.0):
    ls = "--" if dashed else "-"
    conn = f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0.0"
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.24,head_length=0.38", lw=1.3, ls=ls, color=color, connectionstyle=conn),
        zorder=2
    )
    if label:
        mx, my = (x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly
        ax.text(mx, my, label, ha="center", va="center", fontsize=fontsize, color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.94), zorder=5)


def draw_system_actor(ax, cx, cy, w, h, title, subtitle, ec=NAVY, fc="#F5F5F5"):
    rect = Rectangle((cx - w / 2, cy - h / 2), w, h, facecolor=fc, edgecolor=ec, lw=1.5, zorder=3)
    ax.add_patch(rect)
    ax.plot([cx - w / 2, cx + w / 2], [cy + h / 2 - 0.30, cy + h / 2 - 0.30], color=ec, lw=0.8, alpha=0.65, zorder=4)
    ax.text(cx, cy + h / 2 - 0.15, "«secondary system»", ha="center", va="center",
            fontsize=7.6, fontstyle="italic", fontweight="bold", color=ec, zorder=4)
    ax.text(cx, cy - 0.02, title, ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="#000000", zorder=4)
    ax.text(cx, cy - h / 2 + 0.19, subtitle, ha="center", va="center",
            fontsize=7.2, color="#262626", zorder=4)


def uml_dep_arrow(ax, x1, y1, x2, y2, label, color, lx=0.0, ly=0.0):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.36,head_length=0.52",
            lw=1.65,
            linestyle=(0, (4.5, 2.6)),
            color=color,
        ),
        zorder=4,
    )
    mx, my = (x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly
    ax.text(
        mx, my, label, ha="center", va="center",
        fontsize=8.6, fontstyle="italic", fontweight="bold", color=color,
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.96),
        zorder=5,
    )


# =========================================================================
# FIGURE 3.1: UML USE CASE DIAGRAM (UC1c fixed to conditional «extend»)
# =========================================================================
def make_fig3_1_use_case():
    fig, ax = plt.subplots(figsize=(13.2, 8.1), dpi=300)
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0.15, 7.95)
    ax.axis("off")

    boundary = Rectangle((2.35, 0.95), 7.80, 6.80, facecolor="#FAFAFA", edgecolor=NAVY, lw=1.8, zorder=1)
    ax.add_patch(boundary)
    ax.text(6.25, 7.46, "DD-MSV Client–Edge Verification System", ha="center", va="center",
            fontsize=11.2, fontweight="bold", color=NAVY)

    draw_stick_actor(ax, 0.95, 5.45, "End User\n(Student / Parent /\nLegal Practitioner)", scale=0.95)
    draw_stick_actor(ax, 0.95, 2.05, "Domain Curator\n(Educator / Workspace\nAdministrator)", scale=0.95)

    draw_system_actor(
        ax, 11.68, 5.15, 2.30, 1.22,
        "External Evidence\nProviders",
        "(State Portals, Press & Web)",
        ec=NAVY, fc="#F5F5F5",
    )
    draw_system_actor(
        ax, 11.68, 1.65, 2.30, 1.18,
        "Knowledge Package\nRepository",
        "(Shared Git / Cloud Storage)",
        ec=PURPLE_BORDER, fc="#EBEBEB",
    )

    # B&W UML Use Cases differentiated cleanly by fill shade + line style / border weight
    ucs = [
        (3.98, 5.98, 2.88, 0.86, "UC1: Verify\nHighlighted Claim", "#FFFFFF", "#000000", "-", 1.5),
        (3.98, 4.42, 2.88, 0.80, "UC2: Customize Source\nTrust Preferences", "#FFFFFF", "#000000", "-", 1.5),
        (3.98, 3.02, 2.88, 0.78, "UC3: Submit Verdict\nFeedback", "#FFFFFF", "#000000", "-", 1.5),
        (3.98, 1.65, 2.98, 0.84, "UC4: Manage Domain\nKnowledge Package", "#E5E5E5", "#000000", "-", 2.1),
        (8.66, 6.72, 2.84, 0.78, "UC1a: Interpret\nVietnamese Claim", "#F0F0F0", "#000000", "-", 1.4),
        (8.66, 5.62, 2.84, 0.78, "UC1b: Assess Verification\nConfidence", "#F0F0F0", "#000000", "-", 1.4),
        (8.66, 4.42, 2.86, 0.80, "UC1c: Detect & Suggest\nMinimal Repair", "#FFFFFF", "#1F1F1F", "--", 1.5),
        (8.66, 3.18, 2.86, 0.80, "UC1d: Request Additional\nEvidence", "#FFFFFF", "#1F1F1F", "--", 1.5),
    ]
    for cx, cy, w, h, label, fc, ec, ls, lw in ucs:
        el = Ellipse((cx, cy), w, h, facecolor=fc, edgecolor=ec, linestyle=ls, lw=lw, zorder=3)
        ax.add_patch(el)
        ax.text(cx, cy, label, ha="center", va="center", fontsize=8.1, fontweight="bold", color="#000000", zorder=4)

    # Primary Actor -> Use Case associations
    for target_y in [5.98, 4.42, 3.02]:
        ax.plot([1.45, 2.54], [5.55, target_y], color=SLATE, lw=1.3, zorder=2)
    ax.plot([1.45, 2.08, 2.52], [5.55, 3.75, 1.80], color=SLATE, lw=1.15, ls=":", zorder=2)
    ax.plot([1.45, 2.50], [2.10, 1.65], color=SLATE, lw=1.3, zorder=2)
    ax.plot([1.45, 2.54], [2.10, 4.42], color=SLATE, lw=1.15, zorder=2)

    # Secondary System associations
    ax.plot([4.65, 5.45, 10.05, 10.53], [6.39, 7.22, 7.22, 5.50], color=SLATE, lw=1.25, zorder=2)
    ax.plot([10.09, 10.53], [3.22, 4.80], color=SLATE, lw=1.25, zorder=2)
    ax.plot([5.47, 10.53], [1.65, 1.65], color=PURPLE_BORDER, lw=1.3, zorder=2)

    # UML Dependency Arrows:
    # Base UC1 ---> Mandatory Included UC1a & UC1b
    uml_dep_arrow(ax, 5.36, 6.18, 7.24, 6.66, "«include»", GREEN_BORDER, lx=-0.08, ly=0.22)
    uml_dep_arrow(ax, 5.42, 5.92, 7.24, 5.66, "«include»", GREEN_BORDER, lx=0.04, ly=0.20)
    # Extending UC1c [if FALSE] & UC1d [if Abstain] ---> Base UC1
    uml_dep_arrow(ax, 7.30, 4.66, 5.26, 5.68, "«extend» [if FALSE]", AMBER_BORDER, lx=0.14, ly=0.16)
    uml_dep_arrow(ax, 7.42, 3.48, 4.98, 5.58, "«extend» [if Abstain]", AMBER_BORDER, lx=0.08, ly=-0.34)

    # Legend Bar (B&W Line/Fill Semantics)
    leg_box = FancyBboxPatch((2.35, 0.25), 7.80, 0.46, boxstyle="round,pad=0.04",
                             facecolor="white", edgecolor="#808080", lw=1.1, zorder=2)
    ax.add_patch(leg_box)
    legend_items = [
        (2.55, "Core Verification", "#FFFFFF", "#000000", "-", 1.4),
        (4.32, "Mandatory «include»", "#F0F0F0", "#000000", "-", 1.4),
        (6.42, "Conditional «extend»", "#FFFFFF", "#1F1F1F", "--", 1.4),
        (8.48, "Administration", "#E5E5E5", "#000000", "-", 2.0),
    ]
    for lx, ltxt, lfc, lec, lls, llw in legend_items:
        sw = FancyBboxPatch((lx, 0.37), 0.26, 0.22, boxstyle="round,pad=0.02",
                            facecolor=lfc, edgecolor=lec, linestyle=lls, lw=llw, zorder=3)
        ax.add_patch(sw)
        ax.text(lx + 0.35, 0.48, ltxt, ha="left", va="center", fontsize=7.8, fontweight="bold", color="#000000", zorder=4)

    save_both(fig, "fig3_1_use_case.png")


# =========================================================================
# FIGURE 3.2: MASTER ACTIVITY DIAGRAM (4 distinct Conformal outcomes + loop)
# =========================================================================
def make_fig3_2_act_master():
    fig, ax = plt.subplots(figsize=(12.2, 8.6), dpi=300)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(-0.05, 9.05)
    ax.axis("off")

    cx = 6.1
    ax.add_patch(Circle((cx, 8.82), 0.13, facecolor="#0F172A", edgecolor="#0F172A", zorder=4))
    draw_box(ax, cx, 8.12, 5.6, 0.52, "1. User highlights LLM text; Extension extracts plain text & math DOM", fc=LIGHT_GRAY, ec=GRAY_BORDER)
    arrow(ax, cx, 8.69, cx, 8.38)

    draw_box(ax, cx, 7.26, 6.2, 0.58, "2. Vietnamese Syntactic Decomposer:\nSegment into propositions A(Y) = {a₁..aₘ}, resolve anaphora & units", fc=LIGHT_BLUE, ec=NAVY)
    arrow(ax, cx, 7.86, cx, 7.55)

    # Loop container for per-proposition verification (Steps 3-5)
    loop_rect = Rectangle((0.32, 1.22), 11.56, 5.52, facecolor="#FAFAFA", edgecolor="#737373", lw=1.25, ls="--", zorder=1)
    ax.add_patch(loop_rect)
    ax.text(0.48, 6.56, "loop  [For each atomic proposition aⱼ ∈ A(Y)]", ha="left", va="center",
            fontsize=8.2, fontweight="bold", fontstyle="italic", color="#000000",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="#8C8C8C", lw=0.8), zorder=4)

    draw_diamond(ax, cx, 5.95, 3.1, 0.78, "3. Domain Router\nd(aⱼ) Classification?")
    arrow(ax, cx, 6.97, cx, 6.34)

    draw_box(ax, 2.2, 4.72, 3.2, 0.70, "News & Statutory Law\n(TSCV + Consensus Graph)", fc=LIGHT_BLUE, ec=NAVY, bold=True)
    draw_box(ax, cx, 4.72, 3.2, 0.70, "Upper-Secondary Math\n(CGV + SymPy CAS Proof)", fc=LIGHT_GREEN, ec=GREEN_BORDER, bold=True)
    draw_box(ax, 10.0, 4.72, 3.0, 0.70, "Out-of-Domain\nConservative Fallback", fc=LIGHT_GRAY, ec=GRAY_BORDER)

    arrow(ax, 4.55, 5.95, 2.2, 5.07, "[News / Law]", lx=-0.42, ly=0.12)
    arrow(ax, cx, 5.56, cx, 5.07, "[Math]", lx=0.38)
    arrow(ax, 7.65, 5.95, 10.0, 5.07, "[Other]", lx=0.42, ly=0.12)

    draw_box(ax, cx, 3.58, 6.4, 0.58, "4. Compute Non-Conformity Score s(aⱼ, y) &\nEvaluate Split Conformal Set C_α(aⱼ) (α = 0.05, Exchangeable)", fc=LIGHT_PURPLE, ec=PURPLE_BORDER, bold=True)
    arrow(ax, 2.2, 4.37, 4.5, 3.87)
    arrow(ax, cx, 4.37, cx, 3.87)
    arrow(ax, 10.0, 4.37, 7.7, 3.87)

    draw_diamond(ax, cx, 2.58, 3.2, 0.76, "5. Conformal Set\nC_α(aⱼ) Outcome?")
    arrow(ax, cx, 3.29, cx, 2.96)

    # 4 Distinct Semantically Pure Outcome Boxes
    draw_box(ax, 1.65, 1.62, 2.40, 0.64, "Abstain: INSUFFICIENT\n(Offer /check-more)", fc=LIGHT_AMBER, ec=AMBER_BORDER, fontsize=8.0)
    draw_box(ax, 4.55, 1.62, 2.45, 0.64, "Emit CONTESTED\n(Conflicting Sources)", fc="#F5F5F5", ec="#1F1F1F", fontsize=8.0)
    draw_box(ax, 7.55, 1.62, 2.45, 0.64, "Emit CONFIRMED_TRUE\n(Verified Citation)", fc=LIGHT_GREEN, ec=GREEN_BORDER, fontsize=8.0)
    draw_box(ax, 10.48, 1.62, 2.52, 0.64, "Emit CONFIRMED_FALSE\n+ Minimal Span Repair", fc=LIGHT_RED, ec=RED_BORDER, fontsize=8.0)

    arrow(ax, 4.50, 2.58, 1.65, 1.94, "[|C_α| = 0]", lx=-0.38, ly=0.14, fontsize=7.5)
    arrow(ax, 5.35, 2.32, 4.55, 1.94, "[|C_α| = 2]", lx=-0.38, ly=0.05, fontsize=7.5)
    arrow(ax, 6.85, 2.32, 7.55, 1.94, "[C_α = {TRUE}]", lx=0.46, ly=0.05, fontsize=7.5)
    arrow(ax, 7.70, 2.58, 10.48, 1.94, "[C_α = {FALSE}]", lx=0.42, ly=0.14, fontsize=7.5)

    draw_box(ax, cx, 0.68, 8.6, 0.48, "6. Aggregate Proposition Verdicts, Compute SW-FActScore(Y) & Render Provenance", fc=LIGHT_GREEN, ec=GREEN_BORDER, bold=True, fontsize=8.4)
    for bx in [1.65, 4.55, 7.55, 10.48]:
        ax.plot([bx, bx], [1.30, 1.06], color=SLATE, lw=1.2, zorder=2)
    ax.plot([1.65, 10.48], [1.06, 1.06], color=SLATE, lw=1.2, zorder=2)
    arrow(ax, cx, 1.06, cx, 0.92)

    ax.add_patch(Circle((cx, 0.14), 0.13, facecolor="white", edgecolor="#0F172A", lw=1.6, zorder=4))
    ax.add_patch(Circle((cx, 0.14), 0.07, facecolor="#0F172A", edgecolor="#0F172A", zorder=5))
    arrow(ax, cx, 0.44, cx, 0.27)

    save_both(fig, "fig3_2_act_master_verify.png")


# =========================================================================
# FIGURE 3.3: NEWS & LAW ACTIVITY DIAGRAM (30d API + 24h/w_temp + E_i loop)
# =========================================================================
def make_fig3_3_act_news_law():
    fig, ax = plt.subplots(figsize=(11.0, 8.0), dpi=300)
    ax.set_xlim(0, 11.0)
    ax.set_ylim(0, 8.45)
    ax.axis("off")

    cx = 5.5
    ax.add_patch(Circle((cx, 8.22), 0.13, facecolor="#0F172A", edgecolor="#0F172A", zorder=4))
    draw_diamond(ax, cx, 7.36, 3.2, 0.78, "1. Query Volatility\nClassification?")
    arrow(ax, cx, 8.09, cx, 7.75)

    draw_box(ax, 2.55, 6.28, 3.8, 0.64, "Volatile Query: 30-day API Pre-Filter\n& Topic-Tag URL Exclusion", fc=LIGHT_AMBER, ec=AMBER_BORDER, fontsize=8.4)
    draw_box(ax, 8.45, 6.28, 3.8, 0.64, "Stable / Statutory Query: Retrieve\nPrioritized Tier 1–3 Portals", fc=LIGHT_BLUE, ec=NAVY, fontsize=8.4)
    arrow(ax, 3.9, 7.36, 2.55, 6.60, "[VOLATILE]", lx=-0.45, ly=0.10)
    arrow(ax, 7.1, 7.36, 8.45, 6.60, "[STABLE]", lx=0.45, ly=0.10)

    draw_box(ax, cx, 5.16, 7.4, 0.66, "2. Temporal Sanitization, 24h Staleness Prune & Syndication Dedup:\nStrip header clocks, prune Δt > 24h (volatile), compute w_temporal(Δt) & merge reprints", fc=LIGHT_BLUE, ec=NAVY, fontsize=8.3)
    arrow(ax, 2.55, 5.96, 4.3, 5.49)
    arrow(ax, 8.45, 5.96, 6.7, 5.49)

    # Per-snippet loop box around Steps 3-4
    snip_loop = Rectangle((0.45, 1.38), 10.10, 3.25, facecolor="#FAFAFA", edgecolor="#737373", lw=1.15, ls="--", zorder=1)
    ax.add_patch(snip_loop)
    ax.text(0.62, 4.46, "loop  [For each deduplicated snippet Eᵢ ∈ D']", ha="left", va="center",
            fontsize=7.9, fontweight="bold", fontstyle="italic", color="#000000",
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="#8C8C8C", lw=0.8), zorder=4)

    draw_box(ax, cx, 3.96, 6.6, 0.62, "3. Deterministic Structural & Normative Guards (on pair Eᵢ, aⱼ):\nCheck 10 Vietnamese micro-slots, scope loss L_cond (CDSI) & legal intervals", fc=LIGHT_PURPLE, ec=PURPLE_BORDER, bold=True, fontsize=8.3)
    arrow(ax, cx, 4.83, cx, 4.27)

    draw_diamond(ax, cx, 2.88, 3.2, 0.74, "4. Structural Guard\nTriggered on Eᵢ?")
    arrow(ax, cx, 3.65, cx, 3.25)

    draw_box(ax, 2.45, 1.82, 3.6, 0.62, "Add (Eᵢ, wᵢ⁽⁰⁾) to G⁻ (CONTRADICTION)\n& Record Violated Slot / Interval", fc=LIGHT_RED, ec=RED_BORDER, fontsize=8.2)
    draw_box(ax, 8.55, 1.82, 3.6, 0.62, "Add (Eᵢ, wᵢ⁽⁰⁾) to G⁺ (ENTAILMENT)\nwhen Entity–Quantity Aligns", fc=LIGHT_GREEN, ec=GREEN_BORDER, fontsize=8.2)
    arrow(ax, 3.9, 2.88, 2.45, 2.13, "[Conflict]", lx=-0.40, ly=0.10)
    arrow(ax, 7.1, 2.88, 8.55, 2.13, "[Consistent]", lx=0.45, ly=0.10)

    draw_box(ax, cx, 0.78, 7.4, 0.56, "5. Pairwise Graph Propagation & w_temporal-Weighted Log-Consensus (CS, IS)", fc=LIGHT_BLUE, ec=NAVY, bold=True, fontsize=8.4)
    arrow(ax, 2.45, 1.51, 4.4, 1.06)
    arrow(ax, 8.55, 1.51, 6.6, 1.06)

    ax.add_patch(Circle((cx, 0.16), 0.13, facecolor="white", edgecolor="#0F172A", lw=1.6, zorder=4))
    ax.add_patch(Circle((cx, 0.16), 0.07, facecolor="#0F172A", edgecolor="#0F172A", zorder=5))
    arrow(ax, cx, 0.50, cx, 0.29)

    save_both(fig, "fig3_3_act_news_law.png")


# =========================================================================
# FIGURE 3.4: MATH CGV ACTIVITY DIAGRAM (Priority Cascade + Layer 4 NLI + Conformal)
# =========================================================================
def make_fig3_4_act_math():
    fig, ax = plt.subplots(figsize=(12.0, 8.5), dpi=300)
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0.05, 8.85)
    ax.axis("off")

    ax.add_patch(Circle((5.4, 8.62), 0.13, facecolor="#0F172A", edgecolor="#0F172A", zorder=4))
    draw_diamond(ax, 5.4, 7.78, 3.6, 0.78, "1. Computable Calculus /\nAlgebraic Claim?")
    arrow(ax, 5.4, 8.49, 5.4, 8.17)

    # Left: Layer 0 Live CAS
    draw_box(ax, 2.15, 6.45, 3.88, 0.74, "Layer 0: SymPy CAS Live Solver\n(Derivative, Integral, Limit, Poles & Extrema)", fc=LIGHT_GREEN, ec=GREEN_BORDER, bold=True, fontsize=8.0)
    # Right: SQLite Retrieval
    draw_box(ax, 8.05, 6.45, 4.2, 0.74, "Retrieve Top-k Passages from\nGDPT 2018 SQLite Corpus (cos ≥ θ_tb = 0.50)", fc=LIGHT_BLUE, ec=NAVY, fontsize=8.2)
    arrow(ax, 3.60, 7.78, 2.15, 6.82, "[Yes: Computable]", lx=-0.52, ly=0.12)
    arrow(ax, 7.20, 7.78, 8.05, 6.82, "[Definitional / Theorem]", lx=0.68, ly=0.12)

    draw_diamond(ax, 8.05, 5.32, 2.9, 0.72, "Corpus Match\ncos ≥ 0.50?")
    arrow(ax, 8.05, 6.08, 8.05, 5.68)

    # Far Right: Out-of-Scope Abstention
    draw_box(ax, 10.75, 4.20, 2.22, 0.72, "Abstain: OUT_OF_SCOPE\n(CS = 0, IS = 0)", fc=LIGHT_AMBER, ec=AMBER_BORDER, fontsize=7.9, bold=True)
    arrow(ax, 9.50, 5.32, 10.75, 4.56, "[No]", lx=0.22, ly=0.08)

    # Priority Cascade (Layers 1 -> 2 -> 3 -> 4) with short-circuit [Resolved] bus on x = 2.15
    ax.plot([2.15, 2.15, 3.65, 3.65], [6.08, 0.86, 0.86, 0.68], color=GREEN_BORDER, lw=1.35, zorder=2)

    # Layer 1
    draw_box(ax, 6.85, 4.22, 4.9, 0.64, "Layer 1: Symbolic Equation Equivalence (SymPy)\nρ(E, C) = simplify((A_L − A_R) / (B_L − B_R)) = c ≠ 0", fc=LIGHT_PURPLE, ec=PURPLE_BORDER, fontsize=8.1, bold=True)
    arrow(ax, 7.45, 4.96, 6.85, 4.54, "[Yes]", lx=-0.28)
    arrow(ax, 4.40, 4.22, 2.15, 4.22, "[Resolved]", color=GREEN_BORDER, ly=0.15, fontsize=7.4)

    # Layer 2
    draw_box(ax, 6.85, 3.20, 4.9, 0.60, "Layer 2: Curriculum Knowledge Graph\nCompare (Concept, Relation, Value) Triples", fc=LIGHT_BLUE, ec=NAVY, fontsize=8.1)
    arrow(ax, 6.85, 3.90, 6.85, 3.50, "[No explicit eq.]", lx=0.68, fontsize=7.3)
    arrow(ax, 4.40, 3.20, 2.15, 3.20, "[Resolved]", color=GREEN_BORDER, ly=0.15, fontsize=7.4)

    # Layer 3
    draw_box(ax, 6.85, 2.20, 4.9, 0.60, "Layer 3: Contrastive Pedagogical Lexicon\nHán-Việt Pairs, F(a) − F(b), 1/3 Scalar & Oxyz L2", fc=LIGHT_BLUE, ec=NAVY, fontsize=8.1)
    arrow(ax, 6.85, 2.90, 6.85, 2.50, "[Unmatched]", lx=0.62, fontsize=7.3)
    arrow(ax, 4.40, 2.20, 2.15, 2.20, "[Triggered]", color=GREEN_BORDER, ly=0.15, fontsize=7.4)

    # Layer 4: Asymmetric NLI Fallback Safety Gate
    draw_box(ax, 6.85, 1.22, 4.9, 0.58, "Layer 4: Asymmetric NLI Safety Gate (nli-MiniLM2)\np_contra ≥ θ_fact = 0.85 or Tier-1 Entailment; else Abstain", fc=LIGHT_GRAY, ec=GRAY_BORDER, fontsize=7.9)
    arrow(ax, 6.85, 1.90, 6.85, 1.51, "[Fallback]", lx=0.55, fontsize=7.3)

    # Bottom Output Box feeding Stage 6 Split Conformal
    draw_box(ax, 5.85, 0.40, 7.8, 0.50, "Return Math Scores (CS, IS) & Step-by-Step Symbolic Proof to Split Conformal (Stage 6)", fc=LIGHT_GREEN, ec=GREEN_BORDER, bold=True, fontsize=8.3)
    arrow(ax, 3.65, 0.86, 3.65, 0.65, color=GREEN_BORDER)
    arrow(ax, 6.85, 0.93, 6.85, 0.65)
    ax.plot([10.75, 10.75], [3.84, 0.40], color=AMBER_BORDER, lw=1.3, zorder=2)
    arrow(ax, 10.75, 0.40, 9.75, 0.40, color=AMBER_BORDER)

    save_both(fig, "fig3_4_act_math_cgv.png")


# =========================================================================
# FIGURE 3.5: TRUST & DOMAIN PACK ACTIVITY (Exact Eq. 3.4 + Tier 0 Blocked)
# =========================================================================
def make_fig3_5_act_trust_hub():
    fig, ax = plt.subplots(figsize=(11.4, 6.6), dpi=300)
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0.25, 6.85)
    ax.axis("off")

    ax.add_patch(Rectangle((0.20, 0.40), 5.42, 6.25, facecolor="#FAFAFA", edgecolor=NAVY, lw=1.3, ls="--", zorder=1))
    ax.text(2.91, 6.42, "Track A: Trust Customization & HITL Feedback (UC2 / UC3)",
            ha="center", va="center", fontsize=8.7, fontweight="bold", color=NAVY)

    draw_box(ax, 2.90, 5.68, 4.5, 0.58, "User selects Trust Preset / Custom Tier\nOR submits Verdict Feedback on Log", fc=LIGHT_BLUE, ec=NAVY)
    draw_diamond(ax, 2.90, 4.56, 2.8, 0.72, "Action Type?")
    arrow(ax, 2.90, 5.39, 2.90, 4.92)

    draw_box(ax, 1.58, 3.30, 2.32, 0.70, "Update User Tier Registry\n(Tier 1–3 or 0 = Blocked)", fc=LIGHT_BLUE, ec=NAVY, fontsize=8.0)
    draw_box(ax, 4.24, 3.30, 2.22, 0.70, "Increment Domain\nCounters (n_d, c_d)", fc=LIGHT_GREEN, ec=GREEN_BORDER, fontsize=8.1)
    arrow(ax, 2.15, 4.20, 1.58, 3.65, "[Config]", lx=-0.30)
    arrow(ax, 3.65, 4.20, 4.24, 3.65, "[HITL]", lx=0.30)

    draw_box(ax, 2.90, 2.04, 4.65, 0.66, "Recompute Empirical Bayes Weight (Eq. 3.4):\nW_final(d) = (k_sh · w_prior(d) + c_d) / (k_sh + n_d)", fc=LIGHT_PURPLE, ec=PURPLE_BORDER, fontsize=8.3, bold=True)
    arrow(ax, 1.58, 2.95, 2.38, 2.37)
    arrow(ax, 4.24, 2.95, 3.42, 2.37)

    draw_box(ax, 2.90, 0.95, 4.2, 0.54, "Persist Updated Trust Profile in Local SQLite", fc=LIGHT_GREEN, ec=GREEN_BORDER)
    arrow(ax, 2.90, 1.71, 2.90, 1.22)

    ax.add_patch(Rectangle((5.88, 0.40), 5.24, 6.25, facecolor="#FAFAFA", edgecolor=PURPLE_BORDER, lw=1.3, ls="--", zorder=1))
    ax.text(8.50, 6.42, "Track B: Declarative Domain Package Sync (UC4)",
            ha="center", va="center", fontsize=9.1, fontweight="bold", color=PURPLE_BORDER)

    draw_box(ax, 8.50, 5.68, 4.5, 0.58, "Curator exports Rules / Passages / Triples\nwith SHA-256 Digest", fc=LIGHT_PURPLE, ec=PURPLE_BORDER)
    draw_box(ax, 8.50, 4.66, 4.5, 0.56, "Member Edge Node loads Package &\nRecomputes SHA-256 Hash + RBAC Role", fc=LIGHT_BLUE, ec=NAVY)
    arrow(ax, 8.50, 5.39, 8.50, 4.94)

    draw_diamond(ax, 8.50, 3.55, 2.9, 0.74, "Hash & Role\nValid?")
    arrow(ax, 8.50, 4.38, 8.50, 3.92)

    draw_box(ax, 7.08, 2.25, 2.08, 0.64, "Reject Package &\nLog Security Alert", fc=LIGHT_RED, ec=RED_BORDER, fontsize=8.2)
    draw_box(ax, 9.82, 2.25, 2.32, 0.64, "Atomically Sync Rules\n& Triples to SQLite", fc=LIGHT_GREEN, ec=GREEN_BORDER, fontsize=8.2, bold=True)
    arrow(ax, 7.65, 3.25, 7.08, 2.57, "[Invalid]", lx=-0.35)
    arrow(ax, 9.35, 3.25, 9.82, 2.57, "[Valid]", lx=0.30)

    draw_box(ax, 8.50, 0.95, 4.4, 0.54, "Training-Free Activation on Local Edge Node", fc=LIGHT_GREEN, ec=GREEN_BORDER)
    arrow(ax, 9.82, 1.93, 9.00, 1.22)

    save_both(fig, "fig3_5_act_trust_hub.png")


# =========================================================================
# SEQUENCE DIAGRAM ENGINE (Supports multi-divider alt blocks + clean spacing)
# =========================================================================
def draw_seq_diagram(filename, figsize, participants, y_top, y_bot, activations, fragments, messages, x_max_extra=0.0):
    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    ax.set_xlim(0, figsize[0] + x_max_extra)
    ax.set_ylim(y_bot - 0.35, y_top + 0.65)
    ax.axis("off")

    for frag in fragments:
        x1, x2, yf_top, yf_bot, tag, guard, dividers, ec = frag
        rect = Rectangle((x1, yf_bot), x2 - x1, yf_top - yf_bot,
                         facecolor="#FAFAFA", edgecolor=ec, lw=1.25, alpha=0.80, zorder=1)
        ax.add_patch(rect)
        tag_w = 0.58 if len(tag) <= 3 else 0.75
        tag_h = 0.26
        pts = [
            (x1, yf_top),
            (x1 + tag_w, yf_top),
            (x1 + tag_w, yf_top - tag_h * 0.62),
            (x1 + tag_w - 0.12, yf_top - tag_h),
            (x1, yf_top - tag_h),
        ]
        ax.add_patch(Polygon(pts, closed=True, facecolor=ec, edgecolor=ec, lw=1.0, zorder=5))
        ax.text(x1 + tag_w * 0.46, yf_top - tag_h * 0.5, tag, ha="center", va="center",
                fontsize=7.6, fontweight="bold", color="white", zorder=6)
        if guard:
            ax.text(x1 + tag_w + 0.14, yf_top - tag_h * 0.52, guard, ha="left", va="center",
                    fontsize=7.6, fontweight="bold", color=ec,
                    bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.94), zorder=6)
        for div_y, div_guard in dividers:
            ax.plot([x1, x2], [div_y, div_y], color=ec, lw=1.1, ls="--", zorder=2)
            if div_guard:
                ax.text(x1 + 0.14, div_y - 0.18, div_guard, ha="left", va="center",
                        fontsize=7.5, fontweight="bold", color=ec,
                        bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.94), zorder=6)

    box_w = 1.72
    box_h = 0.58
    for x, label, fc, ec in participants:
        patch = FancyBboxPatch((x - box_w / 2, y_top - box_h / 2), box_w, box_h,
                               boxstyle="round,pad=0.04", facecolor=fc, edgecolor=ec, lw=1.45, zorder=4)
        ax.add_patch(patch)
        ax.text(x, y_top, label, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#000000", zorder=5)
        ax.plot([x, x], [y_top - box_h / 2, y_bot], color="#595959", lw=1.15, ls="--", zorder=2)

    act_w = 0.16
    for p_idx, ys, ye, fc, ec in activations:
        px = participants[p_idx][0]
        act_rect = Rectangle((px - act_w / 2, ye), act_w, ys - ye,
                             facecolor=fc, edgecolor=ec, lw=1.1, zorder=3)
        ax.add_patch(act_rect)

    for src, dst, y, label, is_ret, col in messages:
        x1 = participants[src][0]
        x2 = participants[dst][0]
        ls = "--" if is_ret else "-"
        astyle = "->,head_width=0.22,head_length=0.34" if is_ret else "-|>,head_width=0.24,head_length=0.38"
        if src == dst:
            xs = x1 + act_w / 2
            loop_w = 0.52
            loop_h = 0.24
            ax.plot([xs, xs + loop_w, xs + loop_w], [y, y, y - loop_h], color=col, lw=1.2, ls=ls, zorder=4)
            ax.annotate("", xy=(xs, y - loop_h), xytext=(xs + loop_w, y - loop_h),
                        arrowprops=dict(arrowstyle=astyle, lw=1.2, ls=ls, color=col), zorder=4)
            ax.text(xs + loop_w + 0.08, y - loop_h * 0.45, label, ha="left", va="center",
                    fontsize=7.4, color="#0F172A",
                    bbox=dict(boxstyle="round,pad=0.09", fc="white", ec="none", alpha=0.94), zorder=5)
        else:
            offset = act_w / 2 if x2 > x1 else -act_w / 2
            sx = x1 + offset
            dx = x2 - offset
            ax.annotate("", xy=(dx, y), xytext=(sx, y),
                        arrowprops=dict(arrowstyle=astyle, lw=1.25, ls=ls, color=col), zorder=4)
            mx = (sx + dx) / 2
            ax.text(mx, y + 0.14, label, ha="center", va="center", fontsize=7.4, color="#0F172A",
                    bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.94), zorder=5)

    save_both(fig, filename)


# =========================================================================
# FIGURE 3.6: SEQUENCE NEWS/LAW (3-way Conformal alt + [if FALSE] + no overlap)
# =========================================================================
def make_fig3_6_seq_verify():
    participants = [
        (1.05, "End User\n(Browser)", LIGHT_GRAY, GRAY_BORDER),
        (3.08, "Extension UI &\nService Worker", LIGHT_BLUE, NAVY),
        (5.15, "FastAPI Gateway &\nVN Decomposer", LIGHT_BLUE, NAVY),
        (7.25, "News & Law\nVerifier (TSCV)", LIGHT_GREEN, GREEN_BORDER),
        (9.35, "External Portals\n(.gov.vn / Press)", LIGHT_AMBER, AMBER_BORDER),
        (11.40, "Conformal &\nSpan Repair", LIGHT_PURPLE, PURPLE_BORDER),
    ]
    y_top, y_bot = 10.55, 0.25
    activations = [
        (0, 9.95, 0.45, "#E5E5E5", GRAY_BORDER),
        (1, 9.90, 0.50, "#EBEBEB", NAVY),
        (2, 8.70, 0.60, "#EBEBEB", NAVY),
        (3, 7.70, 5.60, "#E5E5E5", GREEN_BORDER),
        (4, 7.30, 6.75, "#F0F0F0", AMBER_BORDER),
        (5, 5.40, 1.85, "#E5E5E5", PURPLE_BORDER),
        (3, 1.18, 0.62, "#E5E5E5", GREEN_BORDER),
    ]
    fragments = [
        (2.05, 6.05, 9.68, 8.95, "opt", "[CSP restricts direct localhost fetch]", [], SLATE),
        (
            0.25, 13.75, 4.98, 0.35, "alt",
            "[|C_α(aⱼ)| = 1: Definitive Verdict (CONFIRMED_TRUE / CONFIRMED_FALSE)]",
            [
                (3.42, "[else if |C_α(aⱼ)| = 2: Conflicting Evidence (CONTESTED)]"),
                (2.58, "[else: |C_α(aⱼ)| = 0 — Selective Abstention (INSUFFICIENT_EVIDENCE)]"),
            ],
            PURPLE_BORDER,
        ),
        (0.42, 10.05, 1.66, 0.46, "opt", "[User triggers Request Additional Evidence (UC1d)]", [], AMBER_BORDER),
    ]
    messages = [
        (0, 1, 9.88, "1: Highlight LLM claim & click Verify", False, SLATE),
        (1, 1, 9.32, "1.1: Relay via background Service Worker", False, SLATE),
        (1, 2, 8.56, "2: POST /check-text-v2 (text, math_dom, trust_tiers)", False, NAVY),
        (2, 2, 8.16, "3: Segment clauses A(Y), resolve anaphora & route", False, NAVY),
        (2, 3, 7.62, "4: verify_proposition(aⱼ, volatility)", False, GREEN_BORDER),
        (3, 4, 7.24, "5: Query prioritized Tier 1–3 portals (30d API gate)", False, AMBER_BORDER),
        (4, 3, 6.80, "6: Ranked snippets & URL timestamps", True, AMBER_BORDER),
        (3, 3, 6.35, "7: 24h prune, dedup reprints, check 10 slots & intervals", False, GREEN_BORDER),
        (3, 2, 5.66, "8: Consensus scores (CS, IS) & violated spans", True, GREEN_BORDER),
        (2, 5, 5.26, "9: calibrate_conformal(CS, IS, α = 0.05)", False, PURPLE_BORDER),
        (5, 5, 4.50, "10a [if FALSE]: Minimum-edit span diff & SQLite log", False, PURPLE_BORDER),
        (5, 2, 4.00, "11a: Singleton label + [if FALSE] inline diff + Tier-1 quote", True, PURPLE_BORDER),
        (2, 0, 3.62, "12a: Render verdict badge & inline provenance", True, NAVY),
        (5, 0, 2.86, "10b: Emit CONTESTED alert + opposing Tier-1/2 citations", True, "#1F1F1F"),
        (5, 1, 1.98, "10c: Emit Insufficient Evidence + Deep Check prompt", True, PURPLE_BORDER),
        (1, 2, 1.18, "11c: POST /check-more (broadened query depth)", False, AMBER_BORDER),
        (2, 3, 0.88, "12c: Expanded multi-tier retrieval & re-scoring", False, GREEN_BORDER),
        (3, 1, 0.58, "13c: Recalibrated verdict & updated provenance", True, NAVY),
    ]
    draw_seq_diagram("fig3_6_seq_verify_news_law.png", (12.9, 9.8), participants, y_top, y_bot, activations, fragments, messages, x_max_extra=1.15)


# =========================================================================
# FIGURE 3.7: SEQUENCE MATH CGV (OOS Abstain branch + Layer 4 + Conformal)
# =========================================================================
def make_fig3_7_seq_math():
    participants = [
        (1.05, "End User\n(Student)", LIGHT_GRAY, GRAY_BORDER),
        (3.00, "Extension DOM &\nMath Extractor", LIGHT_BLUE, NAVY),
        (5.05, "FastAPI Router &\nConformal Stage", LIGHT_BLUE, NAVY),
        (7.15, "Math Verifier\n(CGV Engine)", LIGHT_GREEN, GREEN_BORDER),
        (9.30, "SymPy CAS\nProof Engine", LIGHT_PURPLE, PURPLE_BORDER),
        (11.35, "GDPT 2018\nSQLite Corpus", LIGHT_AMBER, AMBER_BORDER),
    ]
    y_top, y_bot = 9.05, 0.35
    activations = [
        (0, 8.50, 0.55, "#E5E5E5", GRAY_BORDER),
        (1, 8.45, 0.60, "#EBEBEB", NAVY),
        (2, 7.95, 0.70, "#EBEBEB", NAVY),
        (3, 7.45, 1.35, "#E5E5E5", GREEN_BORDER),
        (4, 6.72, 6.12, "#E5E5E5", PURPLE_BORDER),
        (5, 5.38, 4.86, "#F0F0F0", AMBER_BORDER),
        (4, 3.85, 3.32, "#E5E5E5", PURPLE_BORDER),
    ]
    fragments = [
        (
            5.95, 12.25, 7.18, 1.65, "alt",
            "[Layer 0: Computable Calculus / Algebraic Claim]",
            [(5.82, "[else: Definitional / Theorem Statement]")],
            GREEN_BORDER,
        ),
        (
            6.12, 12.10, 4.65, 1.78, "alt",
            "[Corpus Match Found: cos ≥ θ_tb = 0.50]",
            [(2.32, "[else: cos < 0.50 — Out-of-Scope Abstention]")],
            AMBER_BORDER,
        ),
        (
            6.28, 10.95, 4.28, 3.18, "opt",
            "[Layer 1: Explicit equations A_L = A_R and B_L = B_R]",
            [],
            PURPLE_BORDER,
        ),
    ]
    messages = [
        (0, 1, 8.42, "1: Highlight math claim / KaTeX formula", False, SLATE),
        (1, 2, 7.92, "2: POST /check-text-v2 (normalized LaTeX / Unicode)", False, NAVY),
        (2, 3, 7.42, "3: verify_math_claim(aⱼ) [domain = MATH]", False, GREEN_BORDER),
        (3, 4, 6.68, "4a: solve_symbolic(diff / integrate / limit / poles)", False, PURPLE_BORDER),
        (4, 3, 6.16, "5a: Exact CAS result + derivation trace", True, PURPLE_BORDER),
        (3, 5, 5.34, "4b: SELECT top-k textbook passages (384-d cosine)", False, AMBER_BORDER),
        (5, 3, 4.90, "5b: Candidate GDPT 2018 passages E₁..Eₖ", True, AMBER_BORDER),
        (3, 4, 3.80, "6b: simplify((A_L − A_R) / (B_L − B_R))", False, PURPLE_BORDER),
        (4, 3, 3.36, "7b: Invariant constant c ≠ 0 or mismatch", True, PURPLE_BORDER),
        (3, 3, 2.82, "8b: Cascade Layer 2–3 (KG, Lexicon) & Layer 4 (θ_fact=0.85)", False, GREEN_BORDER),
        (3, 3, 2.02, "6c: Set (CS, IS) = (0, 0) [OUT_OF_SCOPE]", False, AMBER_BORDER),
        (3, 2, 1.40, "9: Math scores (CS, IS) + proof / violated span", True, GREEN_BORDER),
        (2, 2, 1.08, "10: Evaluate Split Conformal C_α(aⱼ) (bypass Stage 5)", False, PURPLE_BORDER),
        (2, 0, 0.68, "11: Render calibrated verdict, formula diff & SGK citation", True, NAVY),
    ]
    draw_seq_diagram("fig3_7_seq_math_cgv.png", (12.4, 8.8), participants, y_top, y_bot, activations, fragments, messages, x_max_extra=0.6)


# =========================================================================
# FIGURE 3.8: SEQUENCE TRUST HUB (Updated to multi-divider API + Eq. 3.4)
# =========================================================================
def make_fig3_8_seq_trust_hub():
    participants = [
        (1.15, "End User /\nDomain Curator", LIGHT_GRAY, GRAY_BORDER),
        (3.40, "Popup & Local\nHub Dashboard", LIGHT_BLUE, NAVY),
        (5.75, "FastAPI Edge\nEndpoints", LIGHT_BLUE, NAVY),
        (8.15, "Bayesian & SHA-256\nDomain Hub", LIGHT_PURPLE, PURPLE_BORDER),
        (10.55, "Local SQLite\nRegistry & Store", LIGHT_AMBER, AMBER_BORDER),
    ]
    y_top, y_bot = 8.95, 0.30
    activations = [
        (0, 8.35, 0.50, "#E5E5E5", GRAY_BORDER),
        (1, 8.30, 0.55, "#EBEBEB", NAVY),
        (2, 7.62, 6.62, "#EBEBEB", NAVY),
        (4, 7.22, 6.75, "#F0F0F0", AMBER_BORDER),
        (2, 5.76, 4.38, "#EBEBEB", NAVY),
        (3, 5.42, 4.62, "#E5E5E5", PURPLE_BORDER),
        (4, 5.06, 4.68, "#F0F0F0", AMBER_BORDER),
        (2, 3.52, 0.62, "#EBEBEB", NAVY),
        (3, 3.18, 0.72, "#E5E5E5", PURPLE_BORDER),
        (4, 1.98, 1.52, "#F0F0F0", AMBER_BORDER),
    ]
    fragments = [
        (0.30, 11.45, 8.48, 6.45, "opt", "[UC2: Customize Source Trust Preferences (Tier 1–3 or 0 = Blocked)]", [], NAVY),
        (0.30, 11.45, 6.28, 4.26, "opt", "[UC3: Submit Verdict Feedback (Empirical Bayes Shrinkage)]", [], GREEN_BORDER),
        (0.30, 11.45, 4.08, 0.42, "opt", "[UC4: Manage Domain Knowledge Package (.domainpack)]", [], PURPLE_BORDER),
        (
            4.80, 11.30, 2.54, 0.54, "alt",
            "[SHA-256 Digest Valid & RBAC Role Authorized]",
            [(1.42, "[else: Digest Mismatch or Unauthorized Role]")],
            AMBER_BORDER,
        ),
    ]
    messages = [
        (0, 1, 7.96, "1: Select Trust Preset / custom tier (1–3 or 0 = Blocked)", False, SLATE),
        (1, 2, 7.56, "2: POST /trust-sources (domain, tier_override)", False, NAVY),
        (2, 4, 7.18, "3: Upsert local user_tier_registry", False, AMBER_BORDER),
        (2, 1, 6.72, "4: Confirmed active trust profile", True, NAVY),
        (0, 2, 5.72, "5: POST /trust-sources/feedback (domain, verdict)", False, GREEN_BORDER),
        (2, 3, 5.34, "6: Compute W_final = (k_sh·w_prior + c_d) / (k_sh + n_d)", False, PURPLE_BORDER),
        (3, 4, 4.98, "7: Update (n_d, c_d) & posterior weight", False, AMBER_BORDER),
        (2, 1, 4.48, "8: Updated domain reliability counters", True, GREEN_BORDER),
        (0, 2, 3.48, "9: Export/Import .domainpack JSON payload P", False, PURPLE_BORDER),
        (2, 3, 3.08, "10: Recompute SHA-256(canonical(P)) & check RBAC", False, PURPLE_BORDER),
        (3, 4, 1.94, "11a: Atomic SQLite transaction (passages, rules, triples)", False, AMBER_BORDER),
        (2, 1, 1.58, "12a: Training-free domain package active", True, GREEN_BORDER),
        (3, 1, 0.80, "11b: Reject package & return security error", True, RED_BORDER),
    ]
    draw_seq_diagram("fig3_8_seq_trust_hub.png", (11.8, 8.4), participants, y_top, y_bot, activations, fragments, messages)


# =========================================================================
# FIGURE 3.9: 5-LAYER ARCHITECTURE (Clean columns, offline models, SQLite)
# =========================================================================
def make_fig3_9_architecture():
    fig, ax = plt.subplots(figsize=(12.6, 8.0), dpi=300)
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0.20, 8.35)
    ax.axis("off")

    # Layer 1
    ax.add_patch(FancyBboxPatch((0.35, 7.05), 11.9, 1.02, boxstyle="round,pad=0.06", fc="#F5F5F5", ec=NAVY, lw=1.6, zorder=1))
    ax.text(0.52, 7.88, "1. Client Presentation Layer", fontsize=9.3, fontweight="bold", color=NAVY)
    draw_box(ax, 3.45, 7.42, 4.6, 0.54, "Manifest V3 Browser Extension\n(Highlight Capture, CSP Relay, Inline Diff & Trust Popup)", fc="white", ec=NAVY, fontsize=8.2)
    draw_box(ax, 9.25, 7.42, 4.8, 0.54, "Local Web Dashboard & Team Workspace\n(Audit Logs, Evidence Graph View & Package Manager)", fc="white", ec=NAVY, fontsize=8.2)

    # Layer 2 (Explicitly includes offline all-MiniLM-L6-v2; routed around title text)
    ax.add_patch(FancyBboxPatch((0.35, 5.40), 11.9, 1.28, boxstyle="round,pad=0.06", fc="#FAFAFA", ec=SLATE, lw=1.5, zorder=1))
    ax.text(0.52, 6.48, "2. Local Edge Gateway & Linguistic Decomposition Layer (FastAPI)", fontsize=9.1, fontweight="bold", color=SLATE)
    draw_box(ax, 3.32, 5.84, 4.55, 0.62, "4-Level Vietnamese Syntactic Decomposer\n(Clause Split, Anaphora, Unit & Negation Norm.)", fc="white", ec=NAVY, fontsize=8.1, bold=True)
    draw_box(ax, 9.15, 5.84, 5.25, 0.62, "Domain Router & Dense Vector Retriever\n(Offline all-MiniLM-L6-v2 [384-d]: News / Law / Math / Other)", fc="white", ec=NAVY, fontsize=7.8, bold=True)
    # Route Layer 1 -> Layer 2 cleanly via right corridor (x=7.25 & x=9.25) so zero lines cross Layer 2 title
    ax.plot([3.45, 3.45, 7.25, 7.25], [7.15, 6.86, 6.86, 6.26], color=SLATE, lw=1.25, zorder=2)
    ax.plot([7.25, 3.32], [6.26, 6.26], color=SLATE, lw=1.25, zorder=2)
    arrow(ax, 3.32, 6.26, 3.32, 6.15)
    arrow(ax, 9.25, 7.15, 9.25, 6.15)
    arrow(ax, 5.60, 5.84, 6.52, 5.84)

    # Layer 3 (Distinct Pillar headers + Offline nli-MiniLM2 fallback)
    ax.add_patch(FancyBboxPatch((0.35, 3.05), 11.9, 1.98, boxstyle="round,pad=0.06", fc="#F5F5F5", ec=GREEN_BORDER, lw=1.5, zorder=1))
    ax.text(0.52, 4.83, "3. Domain-Specialized Deterministic Verification Layer", fontsize=9.3, fontweight="bold", color=GREEN_BORDER)

    draw_box(ax, 2.42, 3.76, 3.48, 1.14,
             "Pillar 1A: News Verifier (TSCV)\n– JTI Tiered Weights (1.0 / 0.6 / 0.2)\n– Broder 3-Shingle Syndication Dedup\n– Scope Loss L_cond & Gated CDSI\n– 30d API + 24h / 12h Temporal Decay",
             fc="white", ec=NAVY, fontsize=7.8)
    draw_box(ax, 6.30, 3.76, 3.48, 1.14,
             "Pillar 1B: Statutory Law Verifier\n– Lex Superior / Lex Posterior Maps\n– 4-Phase Legislative Lifecycle Check\n– Subject-Aligned Fine & Prison Intervals\n– 10 Vietnamese Isolating Micro-Slots",
             fc="white", ec=NAVY, fontsize=7.8)
    draw_box(ax, 10.18, 3.76, 3.56, 1.14,
             "Pillar 2: Math Verifier (CGV) & Fallback\n– Layer 0–1: Live SymPy CAS & Ratio ρ(E,C)\n– Layer 2–3: Textbook KG & Oxyz L2 Rules\n– Layer 4 / OOS: Offline nli-MiniLM2\n   Safety Gate (θ_fact = 0.85)",
             fc="white", ec=GREEN_BORDER, fontsize=7.7)

    # Routing bus into Layer 3
    ax.plot([9.25, 9.25], [5.54, 4.56], color=SLATE, lw=1.3, zorder=2)
    ax.plot([2.42, 10.18], [4.56, 4.56], color=SLATE, lw=1.3, zorder=2)
    arrow(ax, 2.42, 4.56, 2.42, 4.33)
    arrow(ax, 6.30, 4.56, 6.30, 4.33)
    arrow(ax, 10.18, 4.56, 10.18, 4.33)

    # Layer 4
    ax.add_patch(FancyBboxPatch((0.35, 1.68), 11.9, 1.00, boxstyle="round,pad=0.06", fc=LIGHT_PURPLE, ec=PURPLE_BORDER, lw=1.5, zorder=1))
    ax.text(0.52, 2.49, "4. Statistical Risk Calibration & Actionable Attribution Layer", fontsize=9.3, fontweight="bold", color=PURPLE_BORDER)
    draw_box(ax, 3.68, 2.04, 5.35, 0.52, "Pairwise Graph (News/Law) & Split Conformal Calibrator\n(Marginal Coverage ≥ 95% at α = 0.05 & Selective Abstention)", fc="white", ec=PURPLE_BORDER, fontsize=8.0, bold=True)
    draw_box(ax, 9.38, 2.04, 4.85, 0.52, "Minimum-Edit Contrastive Span Repair [if FALSE]\n(Inline Diff + Verbatim Tier-1 / Textbook Provenance)", fc="white", ec=PURPLE_BORDER, fontsize=8.0, bold=True)

    # Bus between Layer 3 and Layer 4 routed at x=6.60 (right of Layer 4 title) so zero lines cross text
    ax.plot([2.42, 10.18], [2.85, 2.85], color=SLATE, lw=1.25, zorder=2)
    ax.plot([2.42, 2.42], [3.19, 2.85], color=SLATE, lw=1.25, zorder=2)
    ax.plot([6.30, 6.30], [3.19, 2.85], color=SLATE, lw=1.25, zorder=2)
    ax.plot([10.18, 10.18], [3.19, 2.85], color=SLATE, lw=1.25, zorder=2)
    ax.plot([6.60, 6.60, 5.20], [2.85, 2.38, 2.38], color=SLATE, lw=1.25, zorder=2)
    arrow(ax, 5.20, 2.38, 5.20, 2.30)
    arrow(ax, 6.36, 2.04, 6.95, 2.04)

    # Layer 5 (Clarified SQLite Store contents)
    ax.add_patch(FancyBboxPatch((0.35, 0.28), 11.9, 1.04, boxstyle="round,pad=0.06", fc=LIGHT_AMBER, ec=AMBER_BORDER, lw=1.5, zorder=1))
    ax.text(0.52, 1.13, "5. Local Storage, Collaborative Knowledge Hub & External Search Grounding", fontsize=9.3, fontweight="bold", color=AMBER_BORDER)
    draw_box(ax, 2.52, 0.68, 3.68, 0.54, "Local SQLite Store\n(2,829 Passages, 684 Facts, Logs & C1–C3 Tiers)", fc="white", ec=AMBER_BORDER, fontsize=7.8)
    draw_box(ax, 6.45, 0.68, 3.45, 0.54, "Collaborative Domain Hub\n(SHA-256 .domainpack & RBAC)", fc="white", ec=AMBER_BORDER, fontsize=8.0)
    draw_box(ax, 10.22, 0.68, 3.45, 0.54, "External Search APIs\n(66 Audited Portals: .gov.vn & Press)", fc="white", ec=AMBER_BORDER, fontsize=7.9)

    save_both(fig, "fig3_9_architecture.png")


# =========================================================================
# FIGURE 3.10: 7-STAGE PIPELINE (Other domain + Stage 5 News/Law bypass)
# =========================================================================
def make_fig3_10_overall_pipeline():
    fig, ax = plt.subplots(figsize=(11.5, 8.8), dpi=300)
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0.15, 9.20)
    ax.axis("off")

    stages = [
        (8.68, "Input: User-Highlighted Vietnamese Claim Y", "(Plain Text + Rendered KaTeX / MathJax Notation)", LIGHT_GRAY, GRAY_BORDER, "Browser DOM Capture"),
        (7.72, "1. Vietnamese Claim Decomposition", "Clause Segmentation, Anaphora & Unit/Negation Norm.", LIGHT_BLUE, NAVY, "Sec. 3.6  |  A(Y) = {a₁, …, aₘ}"),
        (6.76, "2. Epistemic Domain Classification", "Semantic & Lexical Routing Across Atomic Propositions", LIGHT_BLUE, NAVY, "Sec. 3.4  |  d(aⱼ) ∈ {News, Law, Math, Other}"),
        (5.80, "3. Grounded Evidence Retrieval", "Prioritized Tier 1–3 Portals (Web)  /  GDPT 2018 SQLite", LIGHT_AMBER, AMBER_BORDER, "Sec. 3.5  |  Top-k Evidence Eⱼ"),
        (4.68, "4. Domain-Specialized Deterministic Verification", "[News: TSCV & CDSI]  –  [Law: Lifecycle & Intervals]  –  [Math: SymPy CAS & KG]", LIGHT_GREEN, GREEN_BORDER, "Sec. 3.7–3.8  |  Slot & Symbolic Guards"),
        (3.56, "5. Sybil-Bounded Consensus Aggregation (News & Law Only)", "Broder Shingle Dedup, Pairwise Graph & w_temporal Log-Quorum", LIGHT_BLUE, NAVY, "Sec. 3.7  |  Web Consensus (CS, IS)"),
        (2.58, "6. Split Conformal Risk Calibration", "Prediction Set C_α(aⱼ) (α = 0.05, Exchangeable) & Selective Abstention", LIGHT_PURPLE, PURPLE_BORDER, "Sec. 3.9.1  |  P(Y ∈ C_α) ≥ 95% (Exch.)"),
        (1.62, "7. Minimum-Edit Span Repair Suggestion [if Verdict = FALSE]", "Localized Replacement Grounded in Verbatim Tier-1 / Textbook Quotes", LIGHT_PURPLE, PURPLE_BORDER, "Sec. 3.9.2  |  min d_Lev(Y, Y*)"),
        (0.66, "Output: Calibrated Verdict, SW-FActScore & Inline Provenance", "(Confirmed True / False / Contested / Abstain + Repaired Span Y*)", "#EFEFEF", GREEN_BORDER, "Client Overlay & Audit Log"),
    ]

    cx = 4.30
    bw = 6.55
    for i, (y, title, sub, fc, ec, note) in enumerate(stages):
        bh = 0.74 if i == 4 else 0.64
        patch = FancyBboxPatch((cx - bw / 2, y - bh / 2), bw, bh,
                               boxstyle="round,pad=0.04", facecolor=fc, edgecolor=ec, lw=1.5, zorder=3)
        ax.add_patch(patch)
        ax.text(cx, y + 0.11, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#000000", zorder=4)
        ax.text(cx, y - 0.14, sub, ha="center", va="center", fontsize=7.5, color="#262626", zorder=4)

        note_box = FancyBboxPatch((7.82, y - 0.21), 3.42, 0.42,
                                  boxstyle="round,pad=0.03", facecolor="#F7F7F7", edgecolor="#808080", lw=1.0, zorder=2)
        ax.add_patch(note_box)
        ax.plot([cx + bw / 2, 7.82], [y, y], color="#666666", lw=1.0, ls=":", zorder=2)
        ax.text(9.53, y, note, ha="center", va="center", fontsize=7.0, fontweight="bold", color="#000000", zorder=4)

        if i < len(stages) - 1:
            next_y = stages[i + 1][0]
            next_bh = 0.74 if (i + 1) == 4 else 0.64
            lbl = "[News / Law]" if i == 4 else ""
            arrow(ax, cx, y - bh / 2, cx, next_y + next_bh / 2, label=lbl, lx=0.58, fontsize=7.3, color=NAVY)

    # Explicit bypass arrow on left around Stage 5 for [Math / Other] -> Stage 6
    x_left_edge = cx - bw / 2
    ax.plot([x_left_edge, 0.52, 0.52], [4.52, 4.52, 2.58], color="#000000", lw=1.45, ls="--", zorder=3)
    arrow(ax, 0.52, 2.58, x_left_edge, 2.58, color="#000000", dashed=True)
    ax.text(0.54, 3.56, "[Math / Other\nbypass Stage 5]", ha="center", va="center", rotation=90,
            fontsize=7.5, fontweight="bold", color="#000000",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="#808080", lw=0.9), zorder=5)

    save_both(fig, "fig3_10_overall_pipeline.png")


if __name__ == "__main__":
    make_fig3_1_use_case()
    make_fig3_2_act_master()
    make_fig3_3_act_news_law()
    make_fig3_4_act_math()
    make_fig3_5_act_trust_hub()
    make_fig3_6_seq_verify()
    make_fig3_7_seq_math()
    make_fig3_8_seq_trust_hub()
    make_fig3_9_architecture()
    make_fig3_10_overall_pipeline()
    print("Generated and synced all 10 Chapter 3 figures at 300 DPI successfully.")
