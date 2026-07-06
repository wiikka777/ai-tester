#!/usr/bin/env python3
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

# Ensure Python can find your base script
sys.path.append("../scripts/analysis")

# Import core functions from your provided base script
from analyze_adoption_over_time import (
    build_monthly_table,
    load_cleaned_rows,
    load_predictions,
    save_monthly_csv,
    month_key_from_ms  # Reusing your exact date formatter
)

def cutoff_ms_utc(year: int, month: int, day: int) -> int:
    return int(datetime(year, month, day, tzinfo=timezone.utc).timestamp() * 1000)

def plot_risk_stacked_bar(risk_data: dict, output_png: Path):
    """Draw a 100% stacked bar chart, fix title overlap, and enhance academic aesthetics"""
    months = sorted(risk_data.keys())
    
    high_pct = []
    med_pct = []
    low_pct = []
    
    # Calculate the percentage for each month
    for m in months:
        total = risk_data[m]['Total']
        if total > 0:
            high_pct.append(risk_data[m]['High'] / total * 100.0)
            med_pct.append(risk_data[m]['Medium'] / total * 100.0)
            low_pct.append(risk_data[m]['Low'] / total * 100.0)
        else:
            high_pct.append(0)
            med_pct.append(0)
            low_pct.append(0)

    # Set more elegant academic fonts and sizes
    plt.rcParams.update({
        "font.family": "serif", 
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 16
    })

    # Widen the canvas ratio to display months more comfortably
    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(months))
    width = 0.72 

    # Optimize color scheme and add edgecolor='white' to enhance premium feel
    c_low = "#D9D9D9"  # Premium light gray
    c_med = "#F4A261"  # Warm sand orange
    c_high = "#9E1B11" # Deep brick red

    # Draw stacked bars (From bottom to top: Low -> Medium -> High)
    ax.bar(x, low_pct, width, color=c_low, edgecolor='white', linewidth=1.0, label="Low Risk / Human (< 0.5)")
    ax.bar(x, med_pct, width, bottom=low_pct, color=c_med, edgecolor='white', linewidth=1.0, label="Medium Risk (0.5 - 0.8)")
    ax.bar(x, high_pct, width, bottom=np.array(low_pct) + np.array(med_pct), color=c_high, edgecolor='white', linewidth=1.0, label="High Risk (> 0.8)")

    # Axis and title settings
    ax.set_ylabel("Proportion of Submissions (%)", fontweight="bold")
    ax.set_xlabel("Month (UTC)", fontweight="bold")
    
    # [Core Fix] Increase pad significantly to push title up, leaving enough space for the legend
    ax.set_title("AI Reliance Risk Distribution Post-ChatGPT (CodeBERT)", fontweight="bold", pad=45)
    
    # [Core Fix] Anchor legend to the top of the axes (1.02), fitting perfectly between axes and title
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=12)
    
    # X-axis ticks
    ax.set_xticks(x)
    ax.set_xticklabels(months, rotation=45, ha="right", fontsize=11)
    ax.set_ylim(0, 100)
    
    # Dashed grid lines, lower transparency so it's not overwhelming
    ax.grid(axis='y', linestyle='--', alpha=0.4)

    # Automatically adjust margins to prevent clipping
    plt.tight_layout()
    fig.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze CodeBERT AI rate and Risk Distribution after 2022-11-01."
    )

    # Hardcoded default paths based on your server structure
    parser.add_argument("--cleaned-dataset", default="../data/smartbeans_submission_last_success.json")
    parser.add_argument("--prediction-json", default="../results/full_dataset_results.json")
    parser.add_argument("--out-prefix", default="../results/codebert_post_2022")
    parser.add_argument("--cutoff", default="2022-11-01", help="UTC date, format YYYY-MM-DD")
    args = parser.parse_args()

    y, m, d = [int(x) for x in args.cutoff.split("-")]
    cutoff = cutoff_ms_utc(y, m, d)

    print(f"Loading raw dataset: {args.cleaned_dataset} ...")
    row_idx, rows = load_cleaned_rows(Path(args.cleaned_dataset))
    ts_i = row_idx["timestamp"]
    
    print(f"Loading CodeBERT prediction results: {args.prediction_json} ...")
    preds = load_predictions(Path(args.prediction_json))

    print(f"Filtering data from {args.cutoff} and calculating risk distribution...")
    
    # --- Safe risk classification & time filtering ---
    risk_data = defaultdict(lambda: {'High': 0, 'Medium': 0, 'Low': 0, 'Total': 0})
    n_rows = len(rows)

    # Iterate through predictions to categorize risks safely
    for p in preds:
        sid = int(p["submission_id"])
        if sid < 1 or sid > n_rows:
            continue
        
        row = rows[sid - 1]
        try:
            ts_ms = int(row[ts_i])
        except Exception:
            continue

        # Keep only data post-cutoff
        if ts_ms >= cutoff:
            month = month_key_from_ms(ts_ms)
            prob = float(p.get("ai_probability", 0.0))
            
            risk_data[month]['Total'] += 1
            if prob > 0.8:
                risk_data[month]['High'] += 1
            elif prob >= 0.5:
                risk_data[month]['Medium'] += 1
            else:
                risk_data[month]['Low'] += 1

    # Filter rows for the original `build_monthly_table` function
    filtered_rows = [r for r in rows if int(r[ts_i]) >= cutoff]
    
    print("Executing data matching and monthly statistics table generation...")
    # Call the external method from analyze_adoption_over_time.py
    monthly, missing = build_monthly_table(row_idx, filtered_rows, preds)

    total = sum(int(r["total_samples"]) for r in monthly)
    ai_total = sum(int(r["ai_pred_count"]) for r in monthly)
    overall_rate = (ai_total / total) if total else 0.0

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    out_csv = Path(f"{out_prefix}_{args.cutoff}_monthly.csv")
    out_json = Path(f"{out_prefix}_{args.cutoff}_summary.json")
    out_txt = Path(f"{out_prefix}_{args.cutoff}_summary.txt")
    out_png = Path(f"{out_prefix}_{args.cutoff}_risk_distribution.png")

    # Save original outputs
    save_monthly_csv(out_csv, monthly)
    
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "cutoff_utc": args.cutoff,
                "model_name": "CodeBERT",
                "total_samples": total,
                "ai_pred_count": ai_total,
                "ai_pred_rate": overall_rate,
                "months": len(monthly),
                "missing_submission_ids_count": len(missing),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    with out_txt.open("w", encoding="utf-8") as f:
        f.write("CodeBERT AI rate after cutoff\n")
        f.write("==============================\n")
        f.write(f"Cutoff (UTC): {args.cutoff}\n")
        f.write(f"Total samples: {total:,}\n")
        f.write(f"AI predicted count: {ai_total:,}\n")
        f.write(f"AI predicted rate: {overall_rate*100:.2f}%\n")
        f.write(f"Months covered: {len(monthly)}\n")
        f.write(f"Missing submission IDs: {len(missing)}\n")

    # === Execute Plotting ===
    print("Generating Risk Stacked Bar Chart...")
    plot_risk_stacked_bar(risk_data, out_png)

    print("\n" + "=" * 50)
    print(f"Final Results (from {args.cutoff}):")
    print(f"Total samples: {total:,} ")
    print(f"CodeBERT AI rate: {overall_rate*100:.2f}%")
    print("=" * 50)
    print(f"CSV  : {out_csv}")
    print(f"JSON : {out_json}")
    print(f"TXT  : {out_txt}")
    print(f"PNG  : {out_png}")


if __name__ == "__main__":
    main()