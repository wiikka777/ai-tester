import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def load_cleaned_rows(path: Path) -> Tuple[Dict[str, int], List[List[str]]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or len(data) < 2:
        raise ValueError("Cleaned dataset must be [header, row1, ...]")
    header = data[0]
    if not isinstance(header, list):
        raise ValueError("First element must be header list")
    idx = {name: i for i, name in enumerate(header)}
    if "timestamp" not in idx:
        raise ValueError("Missing timestamp column in cleaned dataset")
    return idx, data[1:]


def load_predictions(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        preds = json.load(f)
    if not isinstance(preds, list):
        raise ValueError("Prediction file must be a list")
    return preds


def month_key_from_ms(ts_ms: int) -> str:
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    return f"{dt.year:04d}-{dt.month:02d}"


def build_monthly_table(
    row_idx: Dict[str, int], rows: List[List[str]], preds: List[Dict]
) -> Tuple[List[Dict], List[int]]:
    ts_i = row_idx["timestamp"]
    month_stats = defaultdict(lambda: {"total": 0, "ai": 0, "sum_prob": 0.0})
    missing_submission_ids: List[int] = []

    n_rows = len(rows)
    for p in preds:
        sid = int(p["submission_id"])
        if sid < 1 or sid > n_rows:
            missing_submission_ids.append(sid)
            continue
        row = rows[sid - 1]
        try:
            ts_ms = int(row[ts_i])
        except Exception:
            continue

        month = month_key_from_ms(ts_ms)
        pred_label = int(p.get("prediction", 0))
        prob = float(p.get("ai_probability", 0.0))

        month_stats[month]["total"] += 1
        month_stats[month]["ai"] += 1 if pred_label == 1 else 0
        month_stats[month]["sum_prob"] += prob

    out = []
    for month, s in month_stats.items():
        total = s["total"]
        ai_rate = s["ai"] / total if total else 0.0
        avg_prob = s["sum_prob"] / total if total else 0.0
        out.append(
            {
                "month": month,
                "total_samples": total,
                "ai_pred_count": s["ai"],
                "ai_pred_rate": ai_rate,
                "avg_ai_probability": avg_prob,
            }
        )
    out.sort(key=lambda x: x["month"])
    return out, sorted(set(missing_submission_ids))


def save_monthly_csv(path: Path, rows: List[Dict]) -> None:
    fields = ["month", "total_samples", "ai_pred_count", "ai_pred_rate", "avg_ai_probability"]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def plot_monthly_trend(path: Path, rows: List[Dict], min_samples: int) -> None:
    if not rows:
        return
    months = [r["month"] for r in rows]
    ai_rate = [r["ai_pred_rate"] * 100.0 for r in rows]
    avg_prob = [r["avg_ai_probability"] * 100.0 for r in rows]
    counts = [int(r["total_samples"]) for r in rows]

    x = np.arange(len(months))
    fig, ax1 = plt.subplots(figsize=(14, 6.2))
    ax2 = ax1.twinx()

    ax1.plot(x, ai_rate, color="#D65F5F", marker="o", linewidth=2.2, label="AI Predicted Rate (%)")
    ax1.plot(x, avg_prob, color="#4C72B0", marker="s", linewidth=1.8, alpha=0.8, label="Avg AI Probability (%)")
    ax2.bar(x, counts, color="#9A9A9A", alpha=0.25, width=0.7, label="Sample Count")

    ax1.set_xticks(x)
    ax1.set_xticklabels(months, rotation=45, ha="right")
    ax1.set_ylabel("Rate / Probability (%)")
    ax2.set_ylabel("Monthly Sample Count")
    ax1.set_xlabel("Month (UTC)")
    ax1.set_title(
        f"AI Adoption Over Time (Monthly, cleaned last-success dataset)\n"
        f"Displayed months with n >= {min_samples}",
        fontsize=13,
        fontweight="bold",
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.25)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left")

    plt.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def save_summary(path: Path, all_rows: List[Dict], filtered_rows: List[Dict], missing_ids: List[int], min_samples: int) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write("Monthly adoption summary (cleaned last-success dataset)\n")
        f.write(f"Months covered (all): {len(all_rows)}\n")
        f.write(f"Months displayed (n >= {min_samples}): {len(filtered_rows)}\n")
        f.write(f"Total predictions joined: {sum(int(r['total_samples']) for r in all_rows)}\n")
        f.write(f"Missing submission_id in prediction file (outside row range): {len(missing_ids)}\n")
        if missing_ids:
            preview = ", ".join(str(x) for x in missing_ids[:20])
            f.write(f"Missing IDs (first 20): {preview}\n")
        if all_rows:
            peak = max(all_rows, key=lambda x: x["ai_pred_rate"])
            low = min(all_rows, key=lambda x: x["ai_pred_rate"])
            f.write(
                f"Peak AI rate month (all): {peak['month']} ({peak['ai_pred_rate']*100:.2f}%, n={peak['total_samples']})\n"
            )
            f.write(
                f"Lowest AI rate month (all): {low['month']} ({low['ai_pred_rate']*100:.2f}%, n={low['total_samples']})\n"
            )
        if filtered_rows:
            peak_f = max(filtered_rows, key=lambda x: x["ai_pred_rate"])
            low_f = min(filtered_rows, key=lambda x: x["ai_pred_rate"])
            f.write(
                f"Peak AI rate month (filtered): {peak_f['month']} "
                f"({peak_f['ai_pred_rate']*100:.2f}%, n={peak_f['total_samples']})\n"
            )
            f.write(
                f"Lowest AI rate month (filtered): {low_f['month']} "
                f"({low_f['ai_pred_rate']*100:.2f}%, n={low_f['total_samples']})\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze monthly AI adoption over time from cleaned dataset.")
    parser.add_argument(
        "--cleaned-dataset",
        default="../data/smartbeans_submission_last_success.json",
    )
    parser.add_argument(
        "--prediction-json",
        default="../results/full_dataset_results.json",
    )
    parser.add_argument(
        "--out-prefix",
        default="../results/adoption_over_time_last_success",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=100,
        help="Only display/report months with at least this many samples for robust trend interpretation.",
    )
    args = parser.parse_args()

    row_idx, rows = load_cleaned_rows(Path(args.cleaned_dataset))
    preds = load_predictions(Path(args.prediction_json))
    monthly, missing = build_monthly_table(row_idx, rows, preds)

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    out_csv = Path(f"{out_prefix}_monthly.csv")
    out_csv_filtered = Path(f"{out_prefix}_monthly_min{args.min_samples}.csv")
    out_png = Path(f"{out_prefix}_monthly_min{args.min_samples}.png")
    out_txt = Path(f"{out_prefix}_summary.txt")

    save_monthly_csv(out_csv, monthly)
    filtered_monthly = [r for r in monthly if int(r["total_samples"]) >= args.min_samples]
    save_monthly_csv(out_csv_filtered, filtered_monthly)
    plot_monthly_trend(out_png, filtered_monthly, args.min_samples)
    save_summary(out_txt, monthly, filtered_monthly, missing, args.min_samples)

    print(f"Saved: {out_csv}")
    print(f"Saved: {out_csv_filtered}")
    print(f"Saved: {out_png}")
    print(f"Saved: {out_txt}")


if __name__ == "__main__":
    main()
