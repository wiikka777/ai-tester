#!/usr/bin/env python3
"""
Clean dataset: keep all SUCCESS submissions.
Input: smartbeans_submission_parsed_full.json
Output: smartbeans_submission_last_success.json
"""
import json


INPUT_PATH = "../data/smartbeans_submission_parsed_full.json"
OUTPUT_PATH = "../data/smartbeans_submission_last_success.json"


def main():
	with open(INPUT_PATH, "r", encoding="utf-8") as f:
		data = json.load(f)

	if not data or not isinstance(data, list):
		raise ValueError("Input data must be a non-empty list")

	headers = data[0]
	idx = {h: i for i, h in enumerate(headers)}

	required = ["resultType"]
	for r in required:
		if r not in idx:
			raise ValueError(f"Missing required field: {r}")

	total = 0
	success = 0
	kept_rows = []

	for row in data[1:]:
		total += 1
		try:
			result = row[idx["resultType"]]
			score = row[idx["score"]] if "score" in idx else ""
		except Exception:
			continue

		is_success = (result == "SUCCESS") or (str(score) == "1")
		if not is_success:
			continue
		success += 1

		kept_rows.append(row)

	cleaned_rows = [headers] + kept_rows

	with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
		json.dump(cleaned_rows, f, ensure_ascii=False)

	print("=" * 80)
	print("Clean dataset completed")
	print(f"Total rows: {total:,}")
	print(f"SUCCESS rows: {success:,}")
	print(f"Kept SUCCESS rows: {len(kept_rows):,}")
	print(f"Output: {OUTPUT_PATH}")
	print("=" * 80)


if __name__ == "__main__":
	main()
