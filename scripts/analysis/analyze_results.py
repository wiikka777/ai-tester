import json
import numpy as np

# loading result
with open('../data/analysis_results.json', 'r', encoding='utf-8') as f:
    results = json.load(f)

# Extract all metrics
perplexities = [r['perplexity'] for r in results]
losses = [r['cross_entropy_loss'] for r in results]
avg_probs = [r['avg_token_probability'] for r in results]
burstiness = [r['burstiness'] for r in results]

# Calculation of statistical information
print("=" * 70)
print("AI Code Detection and Analysis Report")
print("=" * 70)
print(f"\nTotal number of analyzed codes: {len(results)}\n")

print("Statistics of various indicators：")
print(f"{'metrics':<20} {'min':<12} {'average':<12} {'max':<12}")
print("-" * 70)
print(f"{'Perplexity':<20} {min(perplexities):<12.4f} {np.mean(perplexities):<12.4f} {max(perplexities):<12.4f}")
print(f"{'Cross Entropy Loss':<20} {min(losses):<12.4f} {np.mean(losses):<12.4f} {max(losses):<12.4f}")
print(f"{'Avg Token Prob':<20} {min(avg_probs):<12.6f} {np.mean(avg_probs):<12.6f} {max(avg_probs):<12.6f}")
print(f"{'Burstiness':<20} {min(burstiness):<12.4f} {np.mean(burstiness):<12.4f} {max(burstiness):<12.4f}")

print("\n" + "=" * 70)
print("AI code judgment criteria：")
print("=" * 70)
print("""
1. Perplexity - Lower values indicate more AI-generated code
- Low perplexity (< 3.5): Highly predictable code, more likely AI-generated
- High perplexity (> 5.0): Less predictable code, more likely human-written

2. Avg Token Probability - Higher values indicate more AI-generated code
- High probability (> 0.90): Code uses high-frequency tokens, more likely AI-generated
- Low probability (< 0.85): Code uses diverse tokens, more likely human-written

3. Burstiness - Lower values indicate more AI-generated code
- Low burstiness (< 0.70): Consistent code style, more likely AI-generated
- High burstiness (> 0.85): Varied code style, more likely human-written
""")

print("=" * 70)
print("Most likely AI code (Top 10):")
print("=" * 70)

# Overall score: Low perplexity + High probability + Low burstiness = AI code
scores = []
for i, r in enumerate(results):
    # Standardize each indicator to the 0-1 range
    perp_score = 1 - min(r['perplexity'] / max(perplexities), 1)
    prob_score = min(r['avg_token_probability'] / max(avg_probs), 1)
    burst_score = 1 - min(r['burstiness'] / max(burstiness), 1)
    
    # Overall score (weight: confusion level 30% + probability 40% + burstiness 30%)
    ai_score = perp_score * 0.3 + prob_score * 0.4 + burst_score * 0.3
    scores.append((i, ai_score, r))

# Sort
scores.sort(key=lambda x: x[1], reverse=True)

print(f"\n{'Ranking':<5} {'AI score':<10} {'Perplexity':<10} {'Probability':<10} {'Burstiness':<10} {'Record ID':<10}")
print("-" * 70)
for rank, (idx, ai_score, record) in enumerate(scores[:10], 1):
    print(f"{rank:<5} {ai_score:<10.4f} {record['perplexity']:<10.4f} "
          f"{record['avg_token_probability']:<10.6f} {record['burstiness']:<10.4f} "
          f"{record['record_id']:<10}")

print("\n" + "=" * 70)
print("Most likely human code (Bottom 10):")
print("=" * 70)

print(f"\n{'Ranking':<5} {'AI score':<10} {'Perplexity':<10} {'Probability':<10} {'Burstiness':<10} {'Record ID':<10}")
print("-" * 70)
for rank, (idx, ai_score, record) in enumerate(scores[-10:], 1):
    print(f"{rank:<5} {ai_score:<10.4f} {record['perplexity']:<10.4f} "
          f"{record['avg_token_probability']:<10.6f} {record['burstiness']:<10.4f} "
          f"{record['record_id']:<10}")


ai_threshold = np.mean([s[1] for s in scores]) + np.std([s[1] for s in scores])
suspected_ai = [r for _, score, r in scores if score > ai_threshold]
suspected_human = [r for _, score, r in scores if score < np.mean([s[1] for s in scores]) - np.std([s[1] for s in scores])]

report = {
    'total_records': len(results),
    'ai_threshold': ai_threshold,
    'suspected_ai_count': len(suspected_ai),
    'suspected_human_count': len(suspected_human),
    'statistics': {
        'perplexity': {
            'min': min(perplexities),
            'max': max(perplexities),
            'mean': np.mean(perplexities),
            'std': np.std(perplexities)
        },
        'avg_token_probability': {
            'min': min(avg_probs),
            'max': max(avg_probs),
            'mean': np.mean(avg_probs),
            'std': np.std(avg_probs)
        },
        'burstiness': {
            'min': min(burstiness),
            'max': max(burstiness),
            'mean': np.mean(burstiness),
            'std': np.std(burstiness)
        }
    },
    'top_10_ai': [{'record_id': r['record_id'], 'ai_score': float(s)} for _, s, r in scores[:10]],
    'bottom_10_human': [{'record_id': r['record_id'], 'ai_score': float(s)} for _, s, r in scores[-10:]]
}

with open('../data/ai_detection_report.json', 'w', encoding='utf-8') as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

print("\n\n Report has been saved to: ai_detection_report.json")
print("=" * 70)
