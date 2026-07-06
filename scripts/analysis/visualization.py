"""
Step 2: Visualization of Distribution
Input: experiment_results.csv
Output:
  - ppl_distribution.png
  - scatter_ppl_burstiness.png
  - feature_comparison.png
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns  

sns.set_theme(style="whitegrid", context="talk") 

print("=" * 80)
print("Step 2: Visualization of Distribution (Seaborn Version)")
print("=" * 80)

# 1. Load data
print("\n[1] Loading experiment data...")
df = pd.read_csv("../data/experiment_results.csv")
print(f"Loaded {len(df)} samples from file")


# 2. Plot perplexity distribution (Histogram + KDE)
print("\n[2] Plotting perplexity distribution...")
plt.figure(figsize=(10, 6))


sns.histplot(
    data=df, 
    x="perplexity", 
    hue="label",     
    kde=True,        
    element="step",  
    palette=["#1f77b4", "#ff7f0e"], 
    alpha=0.6
)

plt.title("Distribution of Perplexity: Student vs AI", fontweight='bold')
plt.xlabel("Perplexity (Lower = More AI-like)")
plt.ylabel("Count / Density")

plt.tight_layout()
plt.savefig("../results/figures/distributions/ppl_distribution.png", dpi=300)
print("Saved: ppl_distribution.png")
plt.close()

# 3. Plot Perplexity vs Burstiness scatter plot
print("\n[3] Plotting scatter plot...")
plt.figure(figsize=(10, 8))


sns.scatterplot(
    data=df,
    x="perplexity",
    y="burstiness",
    hue="label",
    style="label",    
    s=100,            
    palette=["#1f77b4", "#ff7f0e"],
    alpha=0.8,
    edgecolor="w"    
)

plt.title("Feature Space: Perplexity vs Burstiness", fontweight='bold')

plt.axvspan(df['perplexity'].min()-1, 5, color='blue', alpha=0.05)
plt.text(2, df['burstiness'].max()-5, "High Probability AI Region", 
         color='blue', fontweight='bold', alpha=0.6)

plt.tight_layout()
plt.savefig("../results/figures/distributionss/scatter_ppl_burstiness.png", dpi=300)
print("Saved: scatter_ppl_burstiness.png")
plt.close()

# 4. Plot multi-feature comparison boxplot
print("\n[4] Plotting boxplots...")

fig, axes = plt.subplots(1, 3, figsize=(16, 6))

metrics = ['perplexity', 'avg_token_prob', 'burstiness']
titles = ['Perplexity', 'Avg Token Probability', 'Burstiness']

for i, metric in enumerate(metrics):
    sns.boxplot(
        data=df,
        x="label",
        y=metric,
        ax=axes[i],       
        palette=["#1f77b4", "#ff7f0e"],
        width=0.5
    )
    # Adding a stripplot allows you to see both the distribution and the density of specific data points.
    sns.stripplot(
        data=df,
        x="label",
        y=metric,
        ax=axes[i],
        color='black',
        alpha=0.1,      
        size=3,
        jitter=True
    )
    
    axes[i].set_title(titles[i], fontweight='bold')
    axes[i].set_xlabel("")
    axes[i].set_ylabel("Value")

plt.suptitle("Statistical Feature Comparison", fontsize=16, fontweight='bold', y=1.05)
plt.tight_layout()
plt.savefig("../results/figures/distributionss/feature_comparison.png", dpi=300, bbox_inches='tight')
print("Saved: feature_comparison.png")
plt.close()

# 5. Statistical Summary
print("\n[5] Calculating summary statistics...")
summary = df.groupby('label')[metrics].agg(['mean', 'std']).round(4)
print("\n" + "="*60)
print(summary)
print("="*60)

print("\nStep 2 Completed!")