"""
Academic Visualization for Thesis Defense: NLI Baseline vs. Proposed Architecture (DD-MSV)
===========================================================================================
Tạo 2 biểu đồ so sánh đạt chuẩn ấn phẩm học thuật:
1. benchmark_accuracy_comparison.png: So sánh độ chính xác qua 5 nhóm thách thức học thuật + tổng thể.
2. benchmark_latency_comparison.png: So sánh độ trễ tính toán trung bình (ms) trên Edge Node.
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(ROOT_DIR, "thesis_output")
JSON_PATH = os.path.join(OUTPUT_DIR, "benchmark_nli_vs_proposed_results.json")


def plot_accuracy_comparison(data: dict):
    summary = data["summary"]
    cat_breakdown = summary["category_breakdown"]

    labels = [
        "Tổng thể\n(Overall)",
        "Cắt ghép ngữ cảnh\n(Cherry-picking)",
        "Lệch thời gian\n(Temporal Shift)",
        "Thứ bậc luật\n(Legal Hierarchy)",
        "Toán ký hiệu\n(Symbolic Math)",
        "Sự thật kiểm chứng\n(Factual Truth)",
    ]

    nli_scores = [
        summary["overall_accuracy_nli"],
        cat_breakdown["cherry_picking"]["nli_acc"],
        cat_breakdown["temporal_shift"]["nli_acc"],
        cat_breakdown["legal_hierarchy"]["nli_acc"],
        cat_breakdown["math_symbolic"]["nli_acc"],
        cat_breakdown["factual_truth"]["nli_acc"],
    ]

    prop_scores = [
        summary["overall_accuracy_proposed"],
        cat_breakdown["cherry_picking"]["prop_acc"],
        cat_breakdown["temporal_shift"]["prop_acc"],
        cat_breakdown["legal_hierarchy"]["prop_acc"],
        cat_breakdown["math_symbolic"]["prop_acc"],
        cat_breakdown["factual_truth"]["prop_acc"],
    ]

    x = np.arange(len(labels))
    width = 0.36

    plt.figure(figsize=(12, 6.5), dpi=300)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    rects1 = plt.bar(x - width/2, nli_scores, width, label="Baseline NLI (MiniLM2-L6)", color="#e06666", edgecolor="#990000", linewidth=1.2, alpha=0.9)
    rects2 = plt.bar(x + width/2, prop_scores, width, label="Proposed Architecture (DD-MSV)", color="#2b5c8f", edgecolor="#1a365d", linewidth=1.2, alpha=0.95)

    plt.ylabel("Độ chính xác / Accuracy (%)", fontsize=12, fontweight="bold", labelpad=10)
    plt.title("SO SÁNH ĐỘ CHÍNH XÁC: BASELINE NLI VS. KIẾN TRÚC ĐỀ XUẤT (DD-MSV)\n(Tập kiểm thử mở rộng đa miền N = 30 ca)", fontsize=14, fontweight="bold", pad=18)
    plt.xticks(x, labels, fontsize=10.5, fontweight="medium")
    plt.ylim(0, 115)
    plt.yticks(np.arange(0, 101, 20), fontsize=10)
    plt.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=11, shadow=True)
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    # Thêm nhãn số trên đầu mỗi cột
    for rect in rects1:
        h = rect.get_height()
        plt.annotate(f"{h:.1f}%",
                     xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 4), textcoords="offset points",
                     ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#78281f")

    for rect in rects2:
        h = rect.get_height()
        plt.annotate(f"{h:.1f}%",
                     xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 4), textcoords="offset points",
                     ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1a365d")

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "benchmark_accuracy_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"📊 Đã tạo biểu đồ Độ chính xác: {out_path}")


def plot_latency_comparison(data: dict):
    summary = data["summary"]
    avg_lat_nli = summary["avg_latency_ms_nli"]
    avg_lat_prop = summary["avg_latency_ms_proposed"]

    methods = ["Baseline NLI\n(Cross-Encoder)", "Proposed DD-MSV\n(Deterministic Multi-Source)"]
    latencies = [avg_lat_nli, avg_lat_prop]
    colors = ["#e06666", "#2b5c8f"]

    plt.figure(figsize=(7.5, 6), dpi=300)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    bars = plt.bar(methods, latencies, color=colors, width=0.45, edgecolor=["#990000", "#1a365d"], linewidth=1.2, alpha=0.92)

    plt.ylabel("Thời gian xử lý trung bình / Latency (ms)", fontsize=11, fontweight="bold", labelpad=10)
    plt.title("SO SÁNH ĐỘ TRỄ TÍNH TOÁN TRÊN EDGE NODE\n(Average Latency per Claim in ms)", fontsize=13, fontweight="bold", pad=15)
    plt.ylim(0, max(latencies) * 1.25)
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    speedup = avg_lat_nli / max(1e-3, avg_lat_prop)
    for bar in bars:
        h = bar.get_height()
        plt.annotate(f"{h:.1f} ms",
                     xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 5), textcoords="offset points",
                     ha="center", va="bottom", fontsize=11, fontweight="bold")

    plt.annotate(
        f"Kiến trúc đề xuất nhanh hơn ~{speedup:.1f}x\nKhông phụ thuộc GPU inference",
        xy=(1, avg_lat_prop),
        xytext=(0.85, max(latencies) * 0.75),
        arrowprops=dict(facecolor="#1a365d", shrink=0.08, width=1.5, headwidth=8),
        fontsize=10.5, fontweight="bold", color="#1a365d",
        bbox=dict(boxstyle="round,pad=0.5", fc="#ebf3fb", ec="#2b5c8f", lw=1.2)
    )

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "benchmark_latency_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"⚡ Đã tạo biểu đồ Độ trễ: {out_path}")


def main():
    if not os.path.exists(JSON_PATH):
        print(f"❌ Không tìm thấy file JSON kết quả: {JSON_PATH}")
        return

    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    plot_accuracy_comparison(data)
    plot_latency_comparison(data)
    print("✅ Hoàn thành xuất 2 biểu đồ so sánh ấn phẩm học thuật!")


if __name__ == "__main__":
    main()
