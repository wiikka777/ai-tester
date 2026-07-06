import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def load_subset(path: Path) -> Tuple[List[str], List[List[str]]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    header = data[0]
    rows = data[1:]
    return header, rows


def load_scores(path: Path) -> Dict[int, Dict[str, str]]:
    out = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            idx = int(row["sample_idx"])
            out[idx] = row
    return out


def build_join_rows(header: List[str], rows: List[List[str]], scores: Dict[int, Dict[str, str]]) -> List[Dict[str, str]]:
    col = {k: i for i, k in enumerate(header)}
    needed = ["taskid", "timestamp", "content"]
    for k in needed:
        if k not in col:
            raise ValueError(f"Missing column in subset: {k}")

    joined = []
    for i, r in enumerate(rows, start=1):
        if i not in scores:
            continue
        rec = scores[i]
        joined.append(
            {
                "sample_idx": i,
                "taskid": str(r[col["taskid"]]),
                "timestamp": str(r[col["timestamp"]]),
                "content": str(r[col["content"]]),
                "class_recommended": rec.get("class_recommended", "Unknown"),
                "class_default": rec.get("class_default", "Unknown"),
                "ai_probability": rec.get("ai_probability", ""),
                "reason": rec.get("reason", ""),
            }
        )
    return joined


def per_task_table(joined: List[Dict[str, str]]) -> List[Dict[str, float]]:
    stats = defaultdict(lambda: {"total": 0, "AI": 0, "Human": 0, "Unknown": 0})
    for r in joined:
        t = r["taskid"]
        c = r["class_recommended"]
        stats[t]["total"] += 1
        if c in ("AI", "Human", "Unknown"):
            stats[t][c] += 1
        else:
            stats[t]["Unknown"] += 1

    out = []
    for t, s in stats.items():
        total = s["total"]
        ai_rate = s["AI"] / total if total else 0.0
        unknown_rate = s["Unknown"] / total if total else 0.0
        out.append(
            {
                "taskid": t,
                "total": total,
                "ai_count": s["AI"],
                "human_count": s["Human"],
                "unknown_count": s["Unknown"],
                "ai_rate": ai_rate,
                "unknown_rate": unknown_rate,
            }
        )
    out.sort(key=lambda x: (-x["ai_rate"], -x["total"], x["taskid"]))
    return out


def save_task_csv(path: Path, rows: List[Dict[str, float]]) -> None:
    fields = ["taskid", "total", "ai_count", "human_count", "unknown_count", "ai_rate", "unknown_rate"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_task_rates(path: Path, rows: List[Dict[str, float]], min_samples: int, top_n: int) -> None:
    filtered = [r for r in rows if int(r["total"]) >= min_samples]
    filtered = sorted(filtered, key=lambda x: x["ai_rate"], reverse=True)[:top_n]
    if not filtered:
        return

    labels = [r["taskid"] for r in filtered]
    ai_rates = [r["ai_rate"] * 100 for r in filtered]
    un_rates = [r["unknown_rate"] * 100 for r in filtered]
    totals = [int(r["total"]) for r in filtered]

    x = np.arange(len(filtered))
    width = 0.42

    fig, ax = plt.subplots(figsize=(13, 6.2))
    b1 = ax.bar(x - width / 2, ai_rates, width, label="AI Rate (%)", color="#D65F5F")
    b2 = ax.bar(x + width / 2, un_rates, width, label="Unknown Rate (%)", color="#7A7A7A")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Rate (%)")
    ax.set_xlabel("Task ID")
    ax.set_title(
        f"Per-Task Detection Rates (post-2024, DetectGPT recommended)\nTop {len(filtered)} tasks by AI rate, min_samples={min_samples}",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.25)

    for i, (bar, t) in enumerate(zip(b1, totals)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            max(ai_rates[i], un_rates[i]) + 0.8,
            f"n={t}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def pick_case_pairs(joined: List[Dict[str, str]], max_pairs: int = 2) -> List[Dict[str, str]]:
    by_task = defaultdict(list)
    for r in joined:
        by_task[r["taskid"]].append(r)

    pairs = []
    for taskid, rows in by_task.items():
        ai_rows = [r for r in rows if r["class_recommended"] == "AI" and r["ai_probability"]]
        h_rows = [r for r in rows if r["class_recommended"] == "Human" and r["ai_probability"]]
        if not ai_rows or not h_rows:
            continue
        try:
            ai_best = max(ai_rows, key=lambda x: float(x["ai_probability"]))
            h_best = min(h_rows, key=lambda x: float(x["ai_probability"]))
        except Exception:
            continue

        pairs.append(
            {
                "taskid": taskid,
                "ai_sample_idx": ai_best["sample_idx"],
                "ai_prob": ai_best["ai_probability"],
                "human_sample_idx": h_best["sample_idx"],
                "human_prob": h_best["ai_probability"],
                "ai_code": ai_best["content"],
                "human_code": h_best["content"],
            }
        )

    pairs.sort(key=lambda x: float(x["ai_prob"]) - float(x["human_prob"]), reverse=True)
    return pairs[:max_pairs]


def save_case_markdown(path: Path, pairs: List[Dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write("# Case Study: AI vs Human (Same Task)\n\n")
        if not pairs:
            f.write("No task with both AI and Human predictions found.\n")
            return
        for i, p in enumerate(pairs, 1):
            f.write(f"## Pair {i} - taskid={p['taskid']}\n")
            f.write(
                f"- AI sample: idx={p['ai_sample_idx']}, ai_probability={float(p['ai_prob']):.4f}\n"
                f"- Human sample: idx={p['human_sample_idx']}, ai_probability={float(p['human_prob']):.4f}\n\n"
            )
            f.write("### Predicted AI Code\n")
            f.write("```c\n")
            f.write(str(p["ai_code"]).rstrip() + "\n")
            f.write("```\n\n")
            f.write("### Predicted Human Code\n")
            f.write("```c\n")
            f.write(str(p["human_code"]).rstrip() + "\n")
            f.write("```\n\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-task analysis and case study extraction.")
    parser.add_argument(
        "--subset-path",
        default="../data/slice_after_2024_06_01_latest_5000.json",
    )
    parser.add_argument(
        "--detectgpt-scores",
        default="../results/reports/post2024_fpr_calibration_scores_detectgpt.csv",
    )
    parser.add_argument(
        "--out-prefix",
        default="../results/reports/post2024_task_analysis",
    )
    parser.add_argument("--min-samples", type=int, default=20)
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--case-pairs", type=int, default=2)
    args = parser.parse_args()

    header, subset_rows = load_subset(Path(args.subset_path))
    scores = load_scores(Path(args.detectgpt_scores))
    joined = build_join_rows(header, subset_rows, scores)

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    task_rows = per_task_table(joined)
    out_task_csv = Path(f"{out_prefix}_per_task_rates.csv")
    out_task_png = Path(f"{out_prefix}_per_task_rates.png")
    out_case_md = Path(f"{out_prefix}_case_study_pairs.md")

    save_task_csv(out_task_csv, task_rows)
    plot_task_rates(out_task_png, task_rows, min_samples=args.min_samples, top_n=args.top_n)

    pairs = pick_case_pairs(joined, max_pairs=args.case_pairs)
    save_case_markdown(out_case_md, pairs)

    print(f"Saved: {out_task_csv}")
    print(f"Saved: {out_task_png}")
    print(f"Saved: {out_case_md}")


if __name__ == "__main__":
    main()
