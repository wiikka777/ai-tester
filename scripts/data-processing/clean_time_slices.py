#!/usr/bin/env python3
"""
Create two time-sliced subsets from the cleaned dataset.

Slice A:
  - earliest N samples with timestamp < early_cutoff

Slice B:
  - latest N samples with timestamp >= recent_cutoff
  - if fewer than N exist, keep all
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_INPUT = "../data/smartbeans_submission_last_success.json"
DEFAULT_EARLY_OUT = "../data/slice_before_2022_11_01_5000.json"
DEFAULT_RECENT_OUT = "../data/slice_after_2024_06_01_latest_5000.json"


def to_epoch_ms(date_str: str) -> int:
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build time-sliced dataset subsets")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Input cleaned dataset JSON")
    parser.add_argument("--early-cutoff", default="2022-11-01", help="YYYY-MM-DD")
    parser.add_argument("--recent-cutoff", default="2024-06-01", help="YYYY-MM-DD")
    parser.add_argument("--sample-size", type=int, default=5000, help="Max rows per slice")
    parser.add_argument("--early-output", default=DEFAULT_EARLY_OUT, help="Output JSON for early slice")
    parser.add_argument("--recent-output", default=DEFAULT_RECENT_OUT, help="Output JSON for recent slice")
    return parser.parse_args()


def load_rows(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list) or len(data) < 2:
        raise ValueError("Dataset must be a JSON list with header + rows")

    header = data[0]
    if not isinstance(header, list):
        raise ValueError("First element must be a header list")

    idx = {name: i for i, name in enumerate(header)}
    if "timestamp" not in idx:
        raise ValueError("Missing required field: timestamp")

    ts_i = idx["timestamp"]
    rows = []
    skipped = 0
    for row in data[1:]:
        if not isinstance(row, list) or len(row) <= ts_i:
            skipped += 1
            continue
        try:
            ts = int(row[ts_i])
        except (TypeError, ValueError):
            skipped += 1
            continue
        rows.append((ts, row))
    return header, rows, skipped


def save_dataset(path: str, header, selected_rows):
    out = [header] + selected_rows
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)


def main() -> None:
    args = parse_args()
    early_cutoff_ms = to_epoch_ms(args.early_cutoff)
    recent_cutoff_ms = to_epoch_ms(args.recent_cutoff)

    header, rows, skipped = load_rows(args.input)
    ts_i = header.index("timestamp")
    rows.sort(key=lambda x: x[0])

    early_pool = [row for ts, row in rows if ts < early_cutoff_ms]
    recent_pool_sorted = [row for ts, row in rows if ts >= recent_cutoff_ms]

    early_slice = early_pool[: args.sample_size]
    latest_recent_desc = sorted(
        [(int(r[ts_i]), r) for r in recent_pool_sorted],
        key=lambda x: x[0],
        reverse=True,
    )
    recent_slice_desc = [row for _, row in latest_recent_desc[: args.sample_size]]
    recent_slice = list(reversed(recent_slice_desc))

    Path(args.early_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.recent_output).parent.mkdir(parents=True, exist_ok=True)
    save_dataset(args.early_output, header, early_slice)
    save_dataset(args.recent_output, header, recent_slice)

    print("=" * 80)
    print("Time-slice cleaning completed")
    print(f"Input: {args.input}")
    print(f"Valid rows: {len(rows):,}")
    print(f"Skipped rows: {skipped:,}")
    print(f"early cutoff (< {args.early_cutoff} UTC): {len(early_pool):,} rows available")
    print(f"recent cutoff (>= {args.recent_cutoff} UTC): {len(recent_pool_sorted):,} rows available")
    print(f"Early slice saved: {len(early_slice):,} -> {args.early_output}")
    print(f"Recent latest slice saved: {len(recent_slice):,} -> {args.recent_output}")
    print("=" * 80)


if __name__ == "__main__":
    main()
