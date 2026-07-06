import argparse
import csv
import json
import re
import statistics
from pathlib import Path
from typing import Dict, List, Tuple


KEYWORDS = {
    "auto", "break", "case", "char", "const", "continue", "default", "do", "double", "else", "enum",
    "extern", "float", "for", "goto", "if", "inline", "int", "long", "register", "restrict", "return",
    "short", "signed", "sizeof", "static", "struct", "switch", "typedef", "union", "unsigned", "void",
    "volatile", "while", "include", "define", "main",
}
CONTROL_WORDS = {"if", "for", "while", "switch", "case", "else", "do"}
IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
CAMEL_RE = re.compile(r"^[a-z]+(?:[A-Z][a-z0-9]*)+$")
SNAKE_RE = re.compile(r"^[a-z]+(?:_[a-z0-9]+)+$")
ENGLISH_COMMENT_HINTS = {
    "function", "calculate", "return", "input", "output", "check", "error", "loop", "array", "string",
    "sort", "value", "index", "initialize", "update", "condition",
}


def load_subset_codes(path: Path, min_code_chars: int = 20) -> List[str]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    header = data[0]
    idx = {name: i for i, name in enumerate(header)}
    ts_i, content_i = idx["timestamp"], idx["content"]
    codes: List[str] = []
    for row in data[1:]:
        if not isinstance(row, list) or len(row) <= max(ts_i, content_i):
            continue
        try:
            _ = int(row[ts_i])
        except Exception:
            continue
        code = row[content_i]
        if isinstance(code, str) and len(code.strip()) >= min_code_chars:
            codes.append(code)
    return codes


def load_detectgpt_recommended_groups(scores_csv: Path) -> Dict[int, str]:
    groups = {}
    with scores_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            idx = int(row["sample_idx"])
            cls = row["class_recommended"].strip()
            groups[idx] = cls
    return groups


def load_ai_consensus_ids(path: Path) -> List[int]:
    ids = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ids.append(int(row["sample_idx"]))
    return ids


def extract_comments(code: str) -> List[str]:
    comments: List[str] = []
    in_block = False
    for raw in code.splitlines():
        line = raw.strip()
        if in_block:
            comments.append(line)
            if "*/" in line:
                in_block = False
            continue
        if line.startswith("//") or line.startswith("#"):
            comments.append(line)
            continue
        if "/*" in line:
            comments.append(line)
            if "*/" not in line:
                in_block = True
    return comments


def max_brace_depth(code: str) -> int:
    depth = 0
    best = 0
    for ch in code:
        if ch == "{":
            depth += 1
            best = max(best, depth)
        elif ch == "}":
            depth = max(depth - 1, 0)
    return best


def features(code: str) -> Dict[str, float]:
    lines = code.splitlines()
    non_empty = [ln for ln in lines if ln.strip()]
    comment_lines = extract_comments(code)
    comment_ratio = (len(comment_lines) / len(non_empty)) if non_empty else 0.0

    ids = [tok for tok in IDENT_RE.findall(code) if tok not in KEYWORDS]
    unique_ids = set(ids)
    avg_id_len = statistics.mean([len(x) for x in ids]) if ids else 0.0
    long_id_ratio = (sum(1 for x in ids if len(x) >= 10) / len(ids)) if ids else 0.0
    snake_ratio = (sum(1 for x in ids if SNAKE_RE.match(x)) / len(ids)) if ids else 0.0
    camel_ratio = (sum(1 for x in ids if CAMEL_RE.match(x)) / len(ids)) if ids else 0.0
    vocab_div = (len(unique_ids) / len(ids)) if ids else 0.0

    tokens_lower = [t.lower() for t in ids]
    control_count = sum(1 for w in re.findall(r"\b(if|for|while|switch|case|else|do)\b", code))

    comments_l = " ".join(comment_lines).lower()
    english_hint = 1 if any(w in comments_l for w in ENGLISH_COMMENT_HINTS) else 0

    return {
        "chars": len(code),
        "lines_total": len(lines),
        "lines_non_empty": len(non_empty),
        "avg_line_length": (sum(len(ln) for ln in non_empty) / len(non_empty)) if non_empty else 0.0,
        "comment_lines": len(comment_lines),
        "comment_ratio": comment_ratio,
        "identifier_count": len(ids),
        "identifier_unique": len(unique_ids),
        "identifier_avg_len": avg_id_len,
        "identifier_long_ratio_ge10": long_id_ratio,
        "identifier_vocab_diversity": vocab_div,
        "snake_case_ratio": snake_ratio,
        "camel_case_ratio": camel_ratio,
        "control_keyword_count": control_count,
        "brace_max_depth": max_brace_depth(code),
        "english_comment_hint": english_hint,
    }


def summarize(values: List[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    return float(statistics.mean(values)), float(statistics.median(values))


def write_ai_consensus_markdown(out_md: Path, ids: List[int], codes: List[str]) -> None:
    with out_md.open("w", encoding="utf-8") as f:
        f.write("# AI Consensus Code Samples (13)\n\n")
        for i, sid in enumerate(ids, 1):
            code = codes[sid - 1] if 1 <= sid <= len(codes) else ""
            feats = features(code) if code else {}
            f.write(f"## {i}. sample_idx={sid}\n")
            if code:
                f.write(
                    f"- chars={int(feats['chars'])}, lines={int(feats['lines_non_empty'])}, "
                    f"comment_ratio={feats['comment_ratio']:.3f}, id_avg_len={feats['identifier_avg_len']:.2f}, "
                    f"brace_depth={int(feats['brace_max_depth'])}\n\n"
                )
                f.write("```c\n")
                f.write(code.rstrip() + "\n")
                f.write("```\n\n")
            else:
                f.write("- missing code mapping\n\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze AI characteristics on post-2024 subset.")
    parser.add_argument(
        "--subset-path",
        default="../scripts/analysis/slice_after_2024_06_01_latest_5000.json",
    )
    parser.add_argument(
        "--detectgpt-scores",
        default="../scripts/analysis/post2024_fpr_calibration_scores_detectgpt.csv",
    )
    parser.add_argument(
        "--ai-consensus-csv",
        default="../scripts/analysis/scheme2_post2024_groups_default_ai_consensus.csv",
    )
    parser.add_argument(
        "--out-prefix",
        default="../scripts/analysis/post2024_ai_characteristics",
    )
    args = parser.parse_args()

    subset_codes = load_subset_codes(Path(args.subset_path), min_code_chars=20)
    groups = load_detectgpt_recommended_groups(Path(args.detectgpt_scores))
    ai_consensus_ids = load_ai_consensus_ids(Path(args.ai_consensus_csv))

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    ai_consensus_md = Path(f"{out_prefix}_ai_consensus_13.md")
    write_ai_consensus_markdown(ai_consensus_md, ai_consensus_ids, subset_codes)

    metrics = [
        "chars", "lines_total", "lines_non_empty", "avg_line_length", "comment_lines", "comment_ratio",
        "identifier_count", "identifier_unique", "identifier_avg_len", "identifier_long_ratio_ge10",
        "identifier_vocab_diversity", "snake_case_ratio", "camel_case_ratio",
        "control_keyword_count", "brace_max_depth", "english_comment_hint",
    ]
    per_sample_csv = Path(f"{out_prefix}_features_per_sample.csv")
    summary_csv = Path(f"{out_prefix}_feature_summary.csv")
    summary_txt = Path(f"{out_prefix}_feature_summary.txt")

    rows = []
    for idx, cls in groups.items():
        if cls not in {"AI", "Human"}:
            continue
        if not (1 <= idx <= len(subset_codes)):
            continue
        feat = features(subset_codes[idx - 1])
        feat_row = {"sample_idx": idx, "detectgpt_recommended_class": cls}
        feat_row.update(feat)
        rows.append(feat_row)

    with per_sample_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_idx", "detectgpt_recommended_class", *metrics])
        writer.writeheader()
        writer.writerows(rows)

    ai_rows = [r for r in rows if r["detectgpt_recommended_class"] == "AI"]
    human_rows = [r for r in rows if r["detectgpt_recommended_class"] == "Human"]

    summary = []
    for m in metrics:
        ai_vals = [float(r[m]) for r in ai_rows]
        human_vals = [float(r[m]) for r in human_rows]
        ai_mean, ai_med = summarize(ai_vals)
        h_mean, h_med = summarize(human_vals)
        delta = ai_mean - h_mean
        summary.append({
            "metric": m,
            "ai_mean": ai_mean,
            "ai_median": ai_med,
            "human_mean": h_mean,
            "human_median": h_med,
            "mean_delta_ai_minus_human": delta,
        })

    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["metric", "ai_mean", "ai_median", "human_mean", "human_median", "mean_delta_ai_minus_human"],
        )
        writer.writeheader()
        writer.writerows(summary)

    with summary_txt.open("w", encoding="utf-8") as f:
        f.write("Post-2024 DetectGPT(recommended) feature comparison\n")
        f.write(f"AI samples: {len(ai_rows)}\n")
        f.write(f"Human samples: {len(human_rows)}\n")
        f.write(f"Unknown excluded: {len(groups) - len(ai_rows) - len(human_rows)}\n\n")
        f.write("Top differences by absolute mean delta:\n")
        for row in sorted(summary, key=lambda x: abs(x["mean_delta_ai_minus_human"]), reverse=True)[:10]:
            f.write(
                f"- {row['metric']}: AI mean={row['ai_mean']:.4f}, Human mean={row['human_mean']:.4f}, "
                f"delta={row['mean_delta_ai_minus_human']:.4f}\n"
            )

    print(f"Saved: {ai_consensus_md}")
    print(f"Saved: {per_sample_csv}")
    print(f"Saved: {summary_csv}")
    print(f"Saved: {summary_txt}")


if __name__ == "__main__":
    main()
