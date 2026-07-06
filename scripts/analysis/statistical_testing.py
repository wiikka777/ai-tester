"""
Step 4: Statistical Significance Testing (Scipy Version)
Input: experiment_results.csv
Output:
  - statistical_tests.txt - Detailed statistical test results
  - effect_size_analysis.png - Effect size visualization
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats 
from math import sqrt

def calculate_cohens_d(group1, group2):
    """
    Calculate Cohen's d using Numpy (Vectorized)
    """
    n1, n2 = len(group1), len(group2)
    var1 = np.var(group1, ddof=1) # ddof=1 for sample variance
    var2 = np.var(group2, ddof=1)
    
    # Calculate pooled standard deviation
    pooled_std = sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    mean_diff = np.mean(group1) - np.mean(group2)
    return mean_diff / pooled_std if pooled_std > 0 else 0

def interpret_effect_size(d):
    """Interpret Cohen's d"""
    abs_d = abs(d)
    if abs_d < 0.2: return "negligible"
    elif abs_d < 0.5: return "small"
    elif abs_d < 0.8: return "medium"
    else: return "large"

def interpret_p_value(p):
    """Interpret p-value"""
    if p < 0.001: return "extremely significant (p < 0.001)"
    elif p < 0.01: return "highly significant (p < 0.01)"
    elif p < 0.05: return "significant (p < 0.05)"
    else: return "not significant (p >= 0.05)"

print("=" * 80)
print("Step 4: Statistical Significance Testing")
print("=" * 80)

# 1. Load data
print("\n[1] Loading experiment data...")
df = pd.read_csv("../data/experiment_results.csv")
print(f"✓ Loaded {len(df)} samples from file")

ai_data = df[df['label'] == 'AI']
student_data = df[df['label'] == 'Student']

print(f"  - AI samples: {len(ai_data)}")
print(f"  - Student samples: {len(student_data)}")

# 2. Perform statistical tests for each feature
print("\n[2] Performing statistical significance tests...")
print("-" * 80)


available_features = [f for f in ['perplexity', 'avg_token_prob', 'burstiness'] if f in df.columns]
results = []

for feature in available_features:
    ai_values = ai_data[feature].values
    student_values = student_data[feature].values
    
    #  Calculate Mann-Whitney U 
    u_stat, p_value = stats.mannwhitneyu(ai_values, student_values, alternative='two-sided')
    
    # Calculate Z-score 
    n1, n2 = len(ai_values), len(student_values)
    mean_u = n1 * n2 / 2
    std_u = sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    z_score = (u_stat - mean_u) / std_u

    
    # Effect size (Cohen's d)
    effect_size = calculate_cohens_d(ai_values, student_values)
    
    # Descriptive statistics
    ai_mean = np.mean(ai_values)
    ai_std = np.std(ai_values, ddof=1)
    student_mean = np.mean(student_values)
    student_std = np.std(student_values, ddof=1)
    mean_diff = ai_mean - student_mean
    
    results.append({
        'feature': feature,
        'ai_mean': ai_mean,
        'ai_std': ai_std,
        'student_mean': student_mean,
        'student_std': student_std,
        'mean_diff': mean_diff,
        'u_statistic': u_stat,
        'z_score': z_score,
        'p_value': p_value,
        'cohens_d': effect_size,
        'effect_interpretation': interpret_effect_size(effect_size),
        'significance': interpret_p_value(p_value)
    })
    
    print(f"\n{feature.upper().replace('_', ' ')}:")
    print(f"  AI:       {ai_mean:.4f} ± {ai_std:.4f}")
    print(f"  Student:  {student_mean:.4f} ± {student_std:.4f}")
    print(f"  Difference: {mean_diff:.4f}")
    print(f"  Mann-Whitney U: {u_stat:.2f}, z = {z_score:.4f}, p = {p_value:.6e}") 
    print(f"  Effect size (Cohen's d): {effect_size:.4f} ({interpret_effect_size(effect_size)})")
    print(f"  Significance: {interpret_p_value(p_value)}")

print("\n" + "-" * 80)

# 3. Create visualization of effect sizes
print("\n[3] Creating effect size visualization...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# Effect size bar plot
effect_sizes = [r['cohens_d'] for r in results]
feat_names = [r['feature'] for r in results]
colors = ['green' if abs(d) >= 0.8 else 'orange' if abs(d) >= 0.5 else 'red' for d in effect_sizes]

ax1.barh(feat_names, [abs(d) for d in effect_sizes], color=colors, alpha=0.7, edgecolor='black')
ax1.axvline(x=0.2, color='red', linestyle='--', alpha=0.5, label='Small (0.2)')
ax1.axvline(x=0.5, color='orange', linestyle='--', alpha=0.5, label='Medium (0.5)')
ax1.axvline(x=0.8, color='green', linestyle='--', alpha=0.5, label='Large (0.8)')

ax1.set_xlabel("Effect Size (|Cohen's d|)", fontsize=12, fontweight='bold')
ax1.set_title("Effect Size Analysis", fontsize=14, fontweight='bold')
ax1.legend(loc='best')
ax1.grid(True, alpha=0.3, axis='x')

# P-value bar plot (log scale)
p_values = [r['p_value'] for r in results]
# Handling the case where p=0 to prevent log errors
log_p_values = [-np.log10(p) if p > 1e-300 else 300 for p in p_values]

colors_p = ['green' if p < 0.001 else 'orange' if p < 0.05 else 'red' for p in p_values]
ax2.barh(feat_names, log_p_values, color=colors_p, alpha=0.7, edgecolor='black')
ax2.axvline(x=-np.log10(0.05), color='orange', linestyle='--', alpha=0.5, label='p=0.05')
ax2.axvline(x=-np.log10(0.001), color='green', linestyle='--', alpha=0.5, label='p=0.001')

ax2.set_xlabel("-log10(p-value)", fontsize=12, fontweight='bold')
ax2.set_title("Statistical Significance", fontsize=14, fontweight='bold')
ax2.legend(loc='best')
ax2.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig("../results/figures/distributions/effect_size_analysis.png", dpi=300, bbox_inches='tight')
print("Saved: effect_size_analysis.png")
plt.close()

# 4. Save detailed statistical report
print("\n[4] Saving statistical test report...")
with open("../results/reports/statistical_tests.txt", "w") as f:
    f.write("=" * 80 + "\n")
    f.write("STATISTICAL SIGNIFICANCE TESTING REPORT\n")
    f.write("=" * 80 + "\n\n")
    
    f.write("Dataset Summary:\n")
    f.write(f"  - AI samples: {len(ai_data)}\n")
    f.write(f"  - Student samples: {len(student_data)}\n\n")
    
    f.write("Statistical Tests: Mann-Whitney U Test \n")
    f.write("Effect Size: Cohen's d\n\n")
    
    f.write("=" * 80 + "\n\n")
    
    for r in results:
        f.write(f"{r['feature'].upper().replace('_', ' ')}:\n")
        f.write("-" * 80 + "\n")
        f.write(f"Descriptive Statistics:\n")
        f.write(f"  AI-generated code:    {r['ai_mean']:.4f} ± {r['ai_std']:.4f}\n")
        f.write(f"  Student-written code: {r['student_mean']:.4f} ± {r['student_std']:.4f}\n")
        f.write(f"  Mean difference:      {r['mean_diff']:.4f}\n\n")
        
        f.write(f"Mann-Whitney U Test:\n")
        f.write(f"  U-statistic: {r['u_statistic']:.2f}\n")
        f.write(f"  z-score:     {r['z_score']:.4f}\n")
        f.write(f"  p-value:     {r['p_value']:.6e}\n")
        f.write(f"  Significance: {r['significance']}\n\n")
        
        f.write(f"Effect Size:\n")
        f.write(f"  Cohen's d:    {r['cohens_d']:.4f}\n")
        f.write(f"  Interpretation: {r['effect_interpretation']}\n\n")
        
        f.write("=" * 80 + "\n\n")

print("Saved: statistical_tests.txt")

# 5. Summary
print("\n" + "=" * 80)
print("SUMMARY OF STATISTICAL FINDINGS")
print("=" * 80)
for r in results:
    print(f"\n{r['feature']}:")
    print(f"  • p-value: {r['p_value']:.2e} ({r['significance']})")
    print(f"  • Effect size: {r['cohens_d']:.2f} ({r['effect_interpretation']})")
print("\n" + "=" * 80)
print("Step 4 Completed!")
print("=" * 80)