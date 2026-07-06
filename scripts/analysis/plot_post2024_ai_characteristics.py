import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def load_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def to_float(rows: List[Dict[str, str]], field: str, group: str) -> np.ndarray:
    return np.array(
        [float(r[field]) for r in rows if r["detectgpt_recommended_class"] == group],
        dtype=float,
    )


def plot_group_counts(rows: List[Dict[str, str]], out_path: Path) -> None:
    ai_n = sum(1 for r in rows if r["detectgpt_recommended_class"] == "AI")
    human_n = sum(1 for r in rows if r["detectgpt_recommended_class"] == "Human")
    vals = [ai_n, human_n]
    labels = ["Predicted AI", "Predicted Human"]
    colors = ["#D65F5F", "#4C9F70"]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bars = ax.bar(labels, vals, color=colors, edgecolor="white", linewidth=1.2)
    total = ai_n + human_n
    for b, v in zip(bars, vals):
        pct = v / total * 100 if total else 0
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n{pct:.1f}%", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Sample Count")
    ax.set_title("Post-2024 DetectGPT Recommended: Sample Counts")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_box_comparison(rows: List[Dict[str, str]], out_path: Path) -> None:
    metrics = [
        ("chars", "Code Length (chars)"),
        ("lines_non_empty", "Non-empty Lines"),
        ("comment_lines", "Comment Lines"),
        ("control_keyword_count", "Control Keywords"),
        ("brace_max_depth", "Brace Max Depth"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.2))
    axes = axes.flatten()

    for i, (field, title) in enumerate(metrics):
        ai_vals = to_float(rows, field, "AI")
        h_vals = to_float(rows, field, "Human")
        ax = axes[i]
        box = ax.boxplot(
            [ai_vals, h_vals],
            tick_labels=["AI", "Human"],
            patch_artist=True,
            showfliers=False,
        )
        for patch, color in zip(box["boxes"], ["#D65F5F", "#4C9F70"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.2)

    # Last subplot for comment ratio
    ax = axes[5]
    ai_ratio = to_float(rows, "comment_ratio", "AI")
    h_ratio = to_float(rows, "comment_ratio", "Human")
    box = ax.boxplot(
        [ai_ratio, h_ratio],
        tick_labels=["AI", "Human"],
        patch_artist=True,
        showfliers=False,
    )
    for patch, color in zip(box["boxes"], ["#D65F5F", "#4C9F70"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_title("Comment Ratio")
    ax.grid(axis="y", linestyle="--", alpha=0.2)

    fig.suptitle("AI vs Human: Feature Distributions", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_mean_delta(rows: List[Dict[str, str]], out_path: Path) -> None:
    # positive means AI > Human
    metrics = [
        "chars",
        "lines_non_empty",
        "comment_lines",
        "comment_ratio",
        "identifier_count",
        "control_keyword_count",
        "brace_max_depth",
        "english_comment_hint",
    ]
    ai = {m: to_float(rows, m, "AI").mean() for m in metrics}
    h = {m: to_float(rows, m, "Human").mean() for m in metrics}
    delta = {m: ai[m] - h[m] for m in metrics}

    # normalize for mixed scales
    norm_delta = {}
    for m in metrics:
        denom = max(abs(ai[m]), abs(h[m]), 1e-9)
        norm_delta[m] = delta[m] / denom

    order = sorted(metrics, key=lambda m: abs(norm_delta[m]), reverse=True)
    vals = [norm_delta[m] for m in order]
    labels = [m for m in order]
    colors = ["#D65F5F" if v >= 0 else "#4C9F70" for v in vals]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, color=colors, alpha=0.85)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Normalized Mean Delta (AI - Human)")
    ax.set_title("Relative Mean Differences Across Features")
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    for b, v in zip(bars, vals):
        ax.text(v, b.get_y() + b.get_height() / 2, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize post-2024 AI-characteristics analysis.")
    parser.add_argument(
        "--input-csv",
        default="../results/reports/post2024_ai_characteristics_features_per_sample.csv",
    )
    parser.add_argument(
        "--out-prefix",
        default="../results/figures/distributions/post2024_ai_characteristics_viz",
    )
    args = parser.parse_args()

    rows = load_rows(Path(args.input_csv))
    out_prefix = Path(args.out_prefix)

    out1 = Path(f"{out_prefix}_group_counts.png")
    out2 = Path(f"{out_prefix}_boxplots.png")
    out3 = Path(f"{out_prefix}_mean_delta.png")

    plot_group_counts(rows, out1)
    plot_box_comparison(rows, out2)
    plot_mean_delta(rows, out3)

    print(f"Saved: {out1}")
    print(f"Saved: {out2}")
    print(f"Saved: {out3}")


if __name__ == "__main__":
    main()
