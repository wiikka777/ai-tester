import json
import numpy as np
from method import AICodeAnalyzer
import os

print("=" * 80)
print("Comparative Experiment: AI-Generated Code vs. Human Code Detection")
print("=" * 80)


print("\nInitializing AICodeAnalyzer...")
analyzer = AICodeAnalyzer()


# 1. Load AI-generated code (ai.json)
print("\n" + "-" * 80)
print("Analyzing AI-generated code (ai.json)...")
print("-" * 80)

with open('../data/ai.json', 'r', encoding='utf-8') as f:
    ai_data = json.load(f)

headers = ai_data[0]
content_idx = headers.index('content')
id_idx = headers.index('id')

ai_results = []
for i, row in enumerate(ai_data[1:], 1):
    try:
        code_content = row[content_idx]
        if not code_content or not code_content.strip():
            continue
        
        analysis = analyzer.analyze_code(code_content)
        analysis['record_id'] = row[id_idx]
        analysis['source'] = 'AI_GENERATED'
        ai_results.append(analysis)
        
        if i % 10 == 0:
            print(f"Processed {i} AI codes...")
    except Exception as e:
        print(f"Error processing AI code {i}: {e}")

print(f"\nThe number of AI-generated code: {len(ai_results)}")

# 2. Load the already analyzed human code (analysis_results.json)
print("\n" + "-" * 80)
print("Loading manual code results (analysis_results.json)...")
print("-" * 80)

with open('../data/analysis_results.json', 'r', encoding='utf-8') as f:
    human_results = json.load(f)

for result in human_results:
    result['source'] = 'HUMAN'

print(f"Number of human code: {len(human_results)}")

# 3. Statistical analysis
print("\n" + "=" * 80)
print("Statistical comparative analysis")
print("=" * 80)

def calculate_stats(results, label):
    perplexities = [r['perplexity'] for r in results]
    losses = [r['cross_entropy_loss'] for r in results]
    avg_probs = [r['avg_token_probability'] for r in results]
    burstiness = [r['burstiness'] for r in results]
    
    print(f"\n{label}:")
    print(f"  number: {len(results)}")
    print(f" Perplexity:")
    print(f"    - average value: {np.mean(perplexities):.4f} (±{np.std(perplexities):.4f})")
    print(f"    - range: [{min(perplexities):.4f}, {max(perplexities):.4f}]")
    print(f"  Average probability of tokens:")
    print(f"    - average value: {np.mean(avg_probs):.6f} (±{np.std(avg_probs):.6f})")
    print(f"    - range: [{min(avg_probs):.6f}, {max(avg_probs):.6f}]")
    print(f"  Burstiness:")
    print(f"    - average value: {np.mean(burstiness):.4f} (±{np.std(burstiness):.4f})")
    print(f"    - range: [{min(burstiness):.4f}, {max(burstiness):.4f}]")
    print(f"  Cross-entropy loss:")
    print(f"    - average value: {np.mean(losses):.4f} (±{np.std(losses):.4f})")
    print(f"    - range: [{min(losses):.4f}, {max(losses):.4f}]")
    
    return {
        'perplexity': {'mean': np.mean(perplexities), 'std': np.std(perplexities), 'min': min(perplexities), 'max': max(perplexities)},
        'avg_token_prob': {'mean': np.mean(avg_probs), 'std': np.std(avg_probs), 'min': min(avg_probs), 'max': max(avg_probs)},
        'burstiness': {'mean': np.mean(burstiness), 'std': np.std(burstiness), 'min': min(burstiness), 'max': max(burstiness)},
        'loss': {'mean': np.mean(losses), 'std': np.std(losses), 'min': min(losses), 'max': max(losses)}
    }

ai_stats = calculate_stats(ai_results, "【AI-generated code】")
human_stats = calculate_stats(human_results, "【Human code】")


# 4. Difference Comparison
print("\n" + "=" * 80)
print("Key Differences Comparison")
print("=" * 80)

print("\nCompare Perplexity:")
print(f"  average of AI-generate code: {ai_stats['perplexity']['mean']:.4f}")
print(f"  average of human code: {human_stats['perplexity']['mean']:.4f}")
print(f"  difference: {abs(ai_stats['perplexity']['mean'] - human_stats['perplexity']['mean']):.4f}")
print(f"  Low perplexity indicates that AI code is more predictable.")

print("\nToken average probability comparison:")
print(f"  average of AI-generate code: {ai_stats['avg_token_prob']['mean']:.6f}")
print(f"  average of human code: {human_stats['avg_token_prob']['mean']:.6f}")
print(f"  difference: {abs(ai_stats['avg_token_prob']['mean'] - human_stats['avg_token_prob']['mean']):.6f}")
print(f"  High probability indicates that the AI ​​code uses high-frequency tokens.")

print("\nCompare Burstiness:")
print(f"  average of AI-generate code: {ai_stats['burstiness']['mean']:.4f}")
print(f"  average of human code: {human_stats['burstiness']['mean']:.4f}")
print(f"  difference: {abs(ai_stats['burstiness']['mean'] - human_stats['burstiness']['mean']):.4f}")
print(f"  Low burstiness indicates consistent AI coding style")


# 5. Save the comparison results
comparison_report = {
    'timestamp': '2026-01-16',
    'ai_generated': {
        'count': len(ai_results),
        'statistics': ai_stats
    },
    'human_written': {
        'count': len(human_results),
        'statistics': human_stats
    },
    'comparison': {
        'perplexity_diff': ai_stats['perplexity']['mean'] - human_stats['perplexity']['mean'],
        'token_prob_diff': ai_stats['avg_token_prob']['mean'] - human_stats['avg_token_prob']['mean'],
        'burstiness_diff': ai_stats['burstiness']['mean'] - human_stats['burstiness']['mean'],
        'interpretation': {
            'ai_characteristics': 'Low perplexity, high token probability, low burstiness → predictable code, consistent style, and use of common tokens',
            'human_characteristics': 'High confusion, low token probability, high burstiness → Diverse code, varied style, and diverse token usage'
        }
    }
}

with open('../data/comparison_report.json', 'w', encoding='utf-8') as f:
    json.dump(comparison_report, f, indent=2, ensure_ascii=False)

all_results = ai_results + human_results
with open('../data/all_analysis_results.json', 'w', encoding='utf-8') as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)

print("\n" + "=" * 80)
print("Comparative analysis completed！")
print(f"  - Comparison Report: comparison_report.json")
print(f"  - result: all_analysis_results.json")
print("=" * 80)
