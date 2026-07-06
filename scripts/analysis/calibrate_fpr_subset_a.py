#!/usr/bin/env python3
"""
Calibrate detector threshold on Subset A (pre-2022-11-01) using False Positive Rate.

Assumption:
  Subset A is treated as all-negative (human-written) data.
"""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# Reuse existing detector wrappers from this repository.
from comparison_experiment import DetectGPTApproach, GPTZeroApproach


DEFAULT_SUBSET = "../data/slice_before_2022_11_01_5000.json"
DEFAULT_OUT_JSON = "../results/reports/fpr_calibration_report.json"
DEFAULT_OUT_CSV = "../results/reports/fpr_calibration_scores.csv"
NEUTRAL_SCORE = 0.5


def to_epoch_ms(date_str: str) -> int:
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate threshold using FPR on Subset A")
    parser.add_argument("--subset_path", type=str, default=DEFAULT_SUBSET, help="Subset A JSON path")
    parser.add_argument("--method", choices=["gptzero", "detectgpt"], default="detectgpt")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--target_fpr", type=float, default=0.05, help="Target max FPR, e.g. 0.05")
    parser.add_argument("--default_threshold", type=float, default=None,
                        help="Optional default threshold override")
    parser.add_argument("--max_samples", type=int, default=5000,
                        help="Max number of samples to run for quick calibration")
    parser.add_argument("--min_code_chars", type=int, default=20, help="Minimum code chars")
    parser.add_argument("--early_cutoff", type=str, default="2022-11-01",
                        help="Expected date boundary for Subset A validation")
    parser.add_argument("--out_json", type=str, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out_csv", type=str, default=DEFAULT_OUT_CSV)
    return parser.parse_args()


def load_subset_codes(path: str, min_code_chars: int) -> Tuple[List[str], int, int, int]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list) or len(data) < 2:
        raise ValueError("Subset JSON must be [header, row1, ...]")

    header = data[0]
    if not isinstance(header, list):
        raise ValueError("First element must be header list")

    idx = {name: i for i, name in enumerate(header)}
    for required in ("timestamp", "content"):
        if required not in idx:
            raise ValueError(f"Missing required field: {required}")

    ts_i = idx["timestamp"]
    content_i = idx["content"]
    codes: List[str] = []
    ts_min = math.inf
    ts_max = -math.inf
    skipped = 0

    for row in data[1:]:
        if not isinstance(row, list) or len(row) <= max(ts_i, content_i):
            skipped += 1
            continue

        try:
            ts = int(row[ts_i])
            code = row[content_i]
        except (TypeError, ValueError):
            skipped += 1
            continue

        if not isinstance(code, str) or len(code.strip()) < min_code_chars:
            skipped += 1
            continue

        codes.append(code)
        ts_min = min(ts_min, ts)
        ts_max = max(ts_max, ts)

    if not codes:
        raise ValueError("No valid code samples found in subset")

    return codes, int(ts_min), int(ts_max), skipped


def detectgpt_score_with_reason(detector: DetectGPTApproach, text: str) -> Tuple[int, float, str]:
    """Run DetectGPT with reason labels for diagnostics."""
    if not detector.use_detectgpt:
        return 0, NEUTRAL_SCORE, "model_unavailable"

    if len(text.strip()) < 20:
        return 0, NEUTRAL_SCORE, "too_short_input"

    text = " ".join(text.split())
    if len(text) > detector.max_chars:
        text = text[: detector.max_chars]

    words = text.split()
    if len(words) > detector.max_words:
        text = " ".join(words[: detector.max_words])

    words = text.split()
    if len(words) < detector.min_words_for_perturbation:
        return 0, NEUTRAL_SCORE, "too_few_words_for_perturbation"

    try:
        tok = detector.model.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=detector.max_tokens,
        )
        text = detector.model.tokenizer.decode(tok["input_ids"][0], skip_special_tokens=True)
    except Exception:
        return 0, NEUTRAL_SCORE, "tokenization_error"

    if len(text.strip()) < 20:
        return 0, NEUTRAL_SCORE, "too_short_after_tokenization"

    try:
        result, _ = detector.model(text, detector.chunk_value, "v1.1")
    except ZeroDivisionError:
        return 0, NEUTRAL_SCORE, "zero_division_std0"
    except Exception:
        return 0, NEUTRAL_SCORE, "detectgpt_exception"

    if not isinstance(result, dict):
        return 0, NEUTRAL_SCORE, "invalid_result_type"

    detectgpt_label = result.get("label", 1)
    prob_str = result.get("prob", "50.00%")
    try:
        prob = float(str(prob_str).replace("%", "").strip()) / 100.0
    except Exception:
        return 0, NEUTRAL_SCORE, "prob_parse_error"

    prob = float(np.clip(prob, 0.0, 1.0))
    if detectgpt_label == 0:  # AI
        return 1, prob, "ok"
    return 0, 1.0 - prob, "ok"


def evaluate_detectgpt(codes: List[str], device: str) -> Tuple[np.ndarray, List[str], Dict[str, int]]:
    detector = DetectGPTApproach(device=device)
    scores = []
    reasons = []
    reason_counts: Dict[str, int] = {}
    for i, code in enumerate(codes, 1):
        _, ai_prob, reason = detectgpt_score_with_reason(detector, code)
        scores.append(float(np.clip(ai_prob, 0.0, 1.0)))
        reasons.append(reason)
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
        if i % 10 == 0 or i == len(codes):
            print(f"[DetectGPT] {i}/{len(codes)}")
    return np.array(scores, dtype=np.float32), reasons, reason_counts


def evaluate_gptzero(codes: List[str], device: str) -> np.ndarray:
    detector = GPTZeroApproach(device=device)
    ppls = []
    reasons = []
    reason_counts: Dict[str, int] = {}
    for i, code in enumerate(codes, 1):
        if not detector.use_gpt2:
            ppl = 0.0
            reason = "model_unavailable"
        elif len(code.strip()) < 20:
            ppl = 0.0
            reason = "too_short_input"
        else:
            ppl = detector.compute_perplexity_gpt2(code)
            reason = "ok" if ppl > 0 else "ppl_zero_or_error"

        ppls.append(float(max(0.0, ppl)))
        reasons.append(reason)
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
        if i % 10 == 0 or i == len(codes):
            print(f"[GPTZero] {i}/{len(codes)}")
    return np.array(ppls, dtype=np.float32), reasons, reason_counts


def calibrate_detectgpt(scores: np.ndarray, target_fpr: float):
    default_t = 0.7
    default_fpr = float(np.mean(scores >= default_t))

    candidates = np.unique(scores)
    candidates = np.concatenate(([0.0], candidates, [1.0]))
    candidates = np.unique(np.clip(candidates, 0.0, 1.0))
    candidates.sort()

    best_t = None
    for t in candidates:
        fpr = float(np.mean(scores >= t))
        if fpr <= target_fpr:
            best_t = float(t)
            break

    if best_t is None:
        best_t = 1.0
    best_fpr = float(np.mean(scores >= best_t))
    return default_t, default_fpr, best_t, best_fpr


def calibrate_gptzero(ppls: np.ndarray, target_fpr: float):
    default_t = 50.0
    default_fpr = float(np.mean(ppls < default_t))

    candidates = np.unique(ppls)
    candidates = np.concatenate(([0.0], candidates, [float(np.max(ppls) + 1.0)]))
    candidates = np.unique(np.clip(candidates, 0.0, None))
    candidates.sort()

    # AI rule: ppl < threshold; larger threshold => larger FPR.
    # Choose largest threshold with FPR <= target (maximizes sensitivity under constraint).
    best_t = 0.0
    for t in candidates:
        fpr = float(np.mean(ppls < t))
        if fpr <= target_fpr:
            best_t = float(t)
        else:
            break

    best_fpr = float(np.mean(ppls < best_t))
    return default_t, default_fpr, best_t, best_fpr


def save_scores_csv(path: str, method: str, values: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        if method == "detectgpt":
            f.write("sample_idx,ai_probability\n")
        else:
            f.write("sample_idx,perplexity\n")
        for i, v in enumerate(values, 1):
            f.write(f"{i},{v:.8f}\n")


def save_scores_csv_detectgpt(path: str, values: np.ndarray, reasons: List[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("sample_idx,ai_probability,reason\n")
        for i, (v, reason) in enumerate(zip(values, reasons), 1):
            f.write(f"{i},{v:.8f},{reason}\n")


def classify_detectgpt(score: float, reason: str, threshold: float) -> str:
    if reason != "ok":
        return "Unknown"
    return "AI" if score >= threshold else "Human"


def classify_gptzero(ppl: float, reason: str, threshold: float) -> str:
    if reason != "ok":
        return "Unknown"
    return "AI" if ppl < threshold else "Human"


def save_scores_csv_with_classes(
    path: str,
    method: str,
    values: np.ndarray,
    reasons: List[str],
    default_threshold: float,
    recommended_threshold: float,
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        metric_col = "ai_probability" if method == "detectgpt" else "perplexity"
        f.write(f"sample_idx,{metric_col},reason,class_default,class_recommended\n")
        for i, (v, reason) in enumerate(zip(values, reasons), 1):
            if method == "detectgpt":
                c_default = classify_detectgpt(float(v), reason, default_threshold)
                c_reco = classify_detectgpt(float(v), reason, recommended_threshold)
            else:
                c_default = classify_gptzero(float(v), reason, default_threshold)
                c_reco = classify_gptzero(float(v), reason, recommended_threshold)
            f.write(f"{i},{v:.8f},{reason},{c_default},{c_reco}\n")


def count_classes(labels: List[str]) -> Dict[str, int]:
    out = {"AI": 0, "Human": 0, "Unknown": 0}
    for lab in labels:
        out[lab] = out.get(lab, 0) + 1
    return out


def main() -> None:
    args = parse_args()
    if not (0 < args.target_fpr < 1):
        raise ValueError("--target_fpr must be in (0, 1)")

    codes, ts_min, ts_max, skipped = load_subset_codes(args.subset_path, args.min_code_chars)
    if args.max_samples > 0:
        codes = codes[: args.max_samples]

    cutoff_ms = to_epoch_ms(args.early_cutoff)
    subset_ok = (ts_max < cutoff_ms)

    print("=" * 80)
    print("Subset A FPR Calibration")
    print(f"Subset: {args.subset_path}")
    print(f"Method: {args.method}")
    print(f"Samples used: {len(codes)}")
    print(f"Skipped invalid rows: {skipped}")
    print(f"Timestamp range (ms): min={ts_min}, max={ts_max}")
    print(f"Subset check (max_ts < {args.early_cutoff}): {subset_ok}")
    print("=" * 80)

    if args.method == "detectgpt":
        values, reasons, reason_counts = evaluate_detectgpt(codes, args.device)
        default_t, default_fpr, best_t, best_fpr = calibrate_detectgpt(values, args.target_fpr)
        metric_name = "ai_probability"
        decision_rule = "predict AI if ai_probability >= threshold"
        neutral_mask = np.isclose(values, NEUTRAL_SCORE, atol=1e-8)
        effective_mask = np.array([r == "ok" for r in reasons], dtype=bool)
        non_neutral_mask = ~neutral_mask

        effective_values = values[effective_mask]
        non_neutral_values = values[non_neutral_mask]

        effective_stats = None
        if effective_values.size > 0:
            d_t_eff, d_fpr_eff, b_t_eff, b_fpr_eff = calibrate_detectgpt(effective_values, args.target_fpr)
            effective_stats = {
                "effective_count_reason_ok": int(effective_values.size),
                "effective_ratio_reason_ok": float(effective_values.size / len(values)),
                "default_threshold_effective_only": d_t_eff,
                "default_fpr_effective_only": d_fpr_eff,
                "recommended_threshold_effective_only": b_t_eff,
                "recommended_fpr_effective_only": b_fpr_eff,
            }
        else:
            effective_stats = {
                "effective_count_reason_ok": 0,
                "effective_ratio_reason_ok": 0.0,
                "default_threshold_effective_only": None,
                "default_fpr_effective_only": None,
                "recommended_threshold_effective_only": None,
                "recommended_fpr_effective_only": None,
            }

        non_neutral_stats = None
        if non_neutral_values.size > 0:
            d_t_nn, d_fpr_nn, b_t_nn, b_fpr_nn = calibrate_detectgpt(non_neutral_values, args.target_fpr)
            non_neutral_stats = {
                "non_neutral_count": int(non_neutral_values.size),
                "non_neutral_ratio": float(non_neutral_values.size / len(values)),
                "default_threshold_non_neutral_only": d_t_nn,
                "default_fpr_non_neutral_only": d_fpr_nn,
                "recommended_threshold_non_neutral_only": b_t_nn,
                "recommended_fpr_non_neutral_only": b_fpr_nn,
            }
        else:
            non_neutral_stats = {
                "non_neutral_count": 0,
                "non_neutral_ratio": 0.0,
                "default_threshold_non_neutral_only": None,
                "default_fpr_non_neutral_only": None,
                "recommended_threshold_non_neutral_only": None,
                "recommended_fpr_non_neutral_only": None,
            }
    else:
        values, reasons, reason_counts = evaluate_gptzero(codes, args.device)
        default_t, default_fpr, best_t, best_fpr = calibrate_gptzero(values, args.target_fpr)
        metric_name = "perplexity"
        decision_rule = "predict AI if perplexity < threshold"
        effective_mask = np.array([r == "ok" for r in reasons], dtype=bool)
        effective_values = values[effective_mask]

        if effective_values.size > 0:
            d_t_eff, d_fpr_eff, b_t_eff, b_fpr_eff = calibrate_gptzero(effective_values, args.target_fpr)
            effective_stats = {
                "effective_count_reason_ok": int(effective_values.size),
                "effective_ratio_reason_ok": float(effective_values.size / len(values)),
                "default_threshold_effective_only": d_t_eff,
                "default_fpr_effective_only": d_fpr_eff,
                "recommended_threshold_effective_only": b_t_eff,
                "recommended_fpr_effective_only": b_fpr_eff,
            }
        else:
            effective_stats = {
                "effective_count_reason_ok": 0,
                "effective_ratio_reason_ok": 0.0,
                "default_threshold_effective_only": None,
                "default_fpr_effective_only": None,
                "recommended_threshold_effective_only": None,
                "recommended_fpr_effective_only": None,
            }

    if args.default_threshold is not None:
        default_t = float(args.default_threshold)
        if args.method == "detectgpt":
            default_fpr = float(np.mean(values >= default_t))
        else:
            default_fpr = float(np.mean(values < default_t))

    save_scores_csv_with_classes(
        args.out_csv,
        args.method,
        values,
        reasons,
        default_t,
        best_t,
    )

    if args.method == "detectgpt":
        class_default = [classify_detectgpt(float(v), r, default_t) for v, r in zip(values, reasons)]
        class_recommended = [classify_detectgpt(float(v), r, best_t) for v, r in zip(values, reasons)]
    else:
        class_default = [classify_gptzero(float(v), r, default_t) for v, r in zip(values, reasons)]
        class_recommended = [classify_gptzero(float(v), r, best_t) for v, r in zip(values, reasons)]

    report = {
        "subset_path": args.subset_path,
        "method": args.method,
        "device": args.device,
        "samples_used": len(codes),
        "target_fpr": args.target_fpr,
        "metric_name": metric_name,
        "decision_rule": decision_rule,
        "subset_validation": {
            "early_cutoff": args.early_cutoff,
            "subset_ok": subset_ok,
            "timestamp_min_ms": ts_min,
            "timestamp_max_ms": ts_max,
        },
        "calibration": {
            "default_threshold": default_t,
            "default_fpr": default_fpr,
            "recommended_threshold": best_t,
            "recommended_fpr": best_fpr,
        },
        "three_class_summary": {
            "labels": ["AI", "Human", "Unknown"],
            "class_counts_default_threshold": count_classes(class_default),
            "class_counts_recommended_threshold": count_classes(class_recommended),
        },
        "diagnostics": {},
        "outputs": {
            "scores_csv": args.out_csv,
            "report_json": args.out_json,
        },
    }

    if args.method == "detectgpt":
        report["diagnostics"] = {
            "neutral_score_value": NEUTRAL_SCORE,
            "neutral_count_score_eq_0_5": int(np.sum(np.isclose(values, NEUTRAL_SCORE, atol=1e-8))),
            "neutral_ratio_score_eq_0_5": float(np.mean(np.isclose(values, NEUTRAL_SCORE, atol=1e-8))),
            "reason_counts": reason_counts,
            "effective_only": effective_stats,
            "non_neutral_only": non_neutral_stats,
        }
    else:
        report["diagnostics"] = {
            "zero_ppl_count": int(np.sum(np.isclose(values, 0.0, atol=1e-8))),
            "zero_ppl_ratio": float(np.mean(np.isclose(values, 0.0, atol=1e-8))),
            "reason_counts": reason_counts,
            "effective_only": effective_stats,
        }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\nCalibration result")
    print(f"- Default threshold: {default_t:.6f}, FPR={default_fpr:.4%}")
    print(f"- Recommended threshold (target FPR<={args.target_fpr:.2%}): {best_t:.6f}")
    print(f"- Expected FPR at recommended threshold: {best_fpr:.4%}")
    if args.method == "detectgpt":
        neutral_count = int(np.sum(np.isclose(values, NEUTRAL_SCORE, atol=1e-8)))
        print(f"- Neutral scores (=0.5): {neutral_count}/{len(values)} ({neutral_count/len(values):.2%})")
    else:
        zero_ppl_count = int(np.sum(np.isclose(values, 0.0, atol=1e-8)))
        print(f"- Zero-PPL scores (=0.0): {zero_ppl_count}/{len(values)} ({zero_ppl_count/len(values):.2%})")
    print(f"- Reason counts: {reason_counts}")
    print(f"- 3-class (recommended): {count_classes(class_recommended)}")
    print(f"- Scores CSV: {args.out_csv}")
    print(f"- Report JSON: {args.out_json}")


if __name__ == "__main__":
    main()
