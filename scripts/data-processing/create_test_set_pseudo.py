#!/usr/bin/env python3
"""
Create Pseudo-labeled Test Set
Randomly sample 1000 samples from full dataset predictions as test set
Use predictions from full_dataset_results.json as pseudo-labels
"""

import json
import random
import numpy as np
from datetime import datetime
import sys
import os

# Model cache
os.environ["HF_HOME"] = "../model_cache"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from method import AICodeAnalyzer

def log_msg(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

def main():
    log_msg("="*80)
    log_msg("Creating Pseudo-labeled Test Set")
    log_msg("="*80)
    
    # File paths
    results_file = "../data/full_dataset_results.json"
    data_file = "../data/smartbeans_submission_parsed_full.json"
    
    # [1] Load full dataset predictions
    log_msg("Loading full dataset predictions...")
    with open(results_file, 'r') as f:
        predictions = json.load(f)
    log_msg(f"✓ Loaded {len(predictions):,} predictions")
    
    # [2] Load original dataset (to get code)
    log_msg("Loading original dataset...")
    with open(data_file, 'r') as f:
        full_data = json.load(f)
    log_msg(f"✓ Loaded {len(full_data):,} submissions")
    
    # Build submission_id → code mapping
    log_msg("Building submission ID → code mapping...")
    id_to_code = {}
    for i, row in enumerate(full_data):
        try:
            if isinstance(row, list) and len(row) > 5:
                content = row[5]
                if isinstance(content, str) and len(content.strip()) > 20:
                    id_to_code[i] = content
        except (IndexError, TypeError):
            continue
    log_msg(f"✓ Built mapping for {len(id_to_code):,} valid submissions")
    
    # [3] Randomly sample 1000 samples
    log_msg("Sampling 1000 test samples...")
    sample_size = min(1000, len(predictions))
    random.seed(42)
    sampled_preds = random.sample(predictions, sample_size)
    log_msg(f"✓ Sampled {len(sampled_preds)} predictions")
    
    # [4] Filter samples with valid code
    log_msg("Filtering samples with valid codes...")
    valid_samples = []
    for pred in sampled_preds:
        sub_id = pred['submission_id']
        if sub_id in id_to_code:
            valid_samples.append({
                'submission_id': sub_id,
                'code': id_to_code[sub_id],
                'pseudo_label': pred['prediction'],  # Pseudo-label
                'pseudo_prob': pred['ai_probability']
            })
    log_msg(f"✓ Found {len(valid_samples)} samples with valid codes")
    
    if len(valid_samples) == 0:
        log_msg("❌ No valid samples found!")
        sys.exit(1)
    
    # [5] Extract features
    log_msg("Initializing analyzer...")
    analyzer = AICodeAnalyzer()
    
    log_msg(f"Extracting features for {len(valid_samples)} samples...")
    test_samples = []
    
    for idx, sample in enumerate(valid_samples):
        try:
            features = analyzer.analyze_code(sample['code'])
            if features:
                features['submission_id'] = sample['submission_id']
                features['label'] = sample['pseudo_label']  # 0=Human, 1=AI
                features['pseudo_prob'] = sample['pseudo_prob']
                test_samples.append(features)
        except Exception as e:
            if idx < 3:
                log_msg(f"  Warning: Error on sample {idx}: {str(e)[:100]}")
            continue
        
        if (idx + 1) % 100 == 0:
            log_msg(f"  Progress: {idx+1}/{len(valid_samples)}")
    
    log_msg(f"✓ Extracted {len(test_samples)} feature vectors")
    
    # [6] Count pseudo-label distribution
    ai_count = sum(1 for s in test_samples if s['label'] == 1)
    human_count = len(test_samples) - ai_count
    
    log_msg(f"\nPseudo-label distribution:")
    log_msg(f"  Human: {human_count} ({100*human_count/len(test_samples):.1f}%)")
    log_msg(f"  AI:     {ai_count} ({100*ai_count/len(test_samples):.1f}%)")
    
    # [7] Save test set
    output_path = "../data/test_set_pseudo.json"
    with open(output_path, 'w') as f:
        json.dump(test_samples, f, indent=2)
    log_msg(f"\n✓ Saved to {output_path}")
    
    log_msg("="*80)
    log_msg("Test set ready for independent evaluation!")
    log_msg("="*80)

if __name__ == "__main__":
    main()
