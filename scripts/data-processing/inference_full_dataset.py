#!/usr/bin/env python3
"""
Simplified full dataset inference script - ensures full compatibility
"""
import json
import time
import torch
import numpy as np
from datetime import datetime
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
import sys
import os

# Model cache
os.environ["HF_HOME"] = "../model_cache"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from method import AICodeAnalyzer

def log_msg(msg):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)

def main():
    log_msg("="*80)
    log_msg("Full Dataset AI Detection (Simple Pipeline)")
    log_msg("="*80)
    
    # File paths
    data_file = "../data/smartbeans_submission_last_success.json"
    
    # [1] Load full dataset
    log_msg("Loading dataset...")
    with open(data_file, 'r') as f:
        full_data = json.load(f)
    log_msg(f"✓ Loaded {len(full_data):,} submissions")
    
    # [2] Extract valid code
    log_msg("Extracting valid codes...")
    submissions = []
    for i, row in enumerate(full_data):
        try:
            if isinstance(row, list) and len(row) > 5:
                content = row[5]
                if isinstance(content, str) and len(content.strip()) > 20:
                    submissions.append({"id": i, "content": content})
        except (IndexError, TypeError):
            continue
    log_msg(f"✓ Found {len(submissions):,} valid submissions")
    
    # [3] Initialize analyzer
    log_msg("Initializing CodeBERT analyzer...")
    analyzer = AICodeAnalyzer()
    log_msg("✓ Analyzer initialized")
    
    # [4] Feature extraction
    log_msg("Extracting features...")
    all_features = []
    start_time = time.time()
    
    for idx, item in enumerate(submissions):
        try:
            # Call method to extract features
            features = analyzer.analyze_code(item["content"])
            if features:
                features["submission_id"] = item["id"]
                all_features.append(features)
        except Exception as e:
            if idx < 5:  
                log_msg(f"  Warning: Error on submission {idx}: {str(e)[:100]}")
            continue
        
        # Output progress every 500 samples
        if (idx + 1) % 500 == 0:
            elapsed = (time.time() - start_time) / 60
            speed = (idx + 1) / (time.time() - start_time)
            eta_h = (len(submissions) - (idx + 1)) / speed / 3600 if speed > 0 else 0
            log_msg(f"  Progress: {idx+1:,}/{len(submissions):,} ({100*(idx+1)/len(submissions):.1f}%) | "
                   f"Speed: {speed:.1f} samples/s | ETA: {eta_h:.1f}h")
    
    elapsed_m = (time.time() - start_time) / 60
    log_msg(f"✓ Extracted {len(all_features):,} feature vectors in {elapsed_m:.1f}m")
    
    # [5] Load training data (from experiment_results.csv)
    log_msg("Loading training data from experiment_results.csv...")
    import pandas as pd
    
    feature_cols = ['perplexity', 'avg_token_probability', 'avg_entropy', 'burstiness',
                   'code_length', 'avg_line_length', 'std_line_length', 'comment_ratio',
                   'identifier_entropy', 'ngram_repetition']
    
    try:
        df = pd.read_csv("../data/experiment_results.csv")
        X_train = df[feature_cols].values
        # label column: "Student" → 0, "AI" → 1
        y_train = (df['label'] == 'AI').astype(int).values
        log_msg(f"✓ Loaded {len(X_train):,} training samples ({int(y_train.sum())} AI, {len(y_train)-int(y_train.sum())} human)")
    except FileNotFoundError:
        log_msg(" experiment_results.csv not found! Please run batch_inference.py first")
        sys.exit(1)
    except Exception as e:
        log_msg(f" Error loading training data: {e}")
        sys.exit(1)
    
    # Ensure numpy arrays
    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int32)
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    
    
    clf = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1,
                       subsample=0.8, random_state=42, n_jobs=-1, verbose=0)
    clf.fit(X_train, y_train)
    log_msg(f"✓ Trained XGBoost on {len(X_train):,} samples")
    
    # [7] Batch prediction
    log_msg("Running inference on full dataset...")
    results = []
    for features in all_features:
        try:
            X_test = np.array([[features.get(col, 0.0) for col in feature_cols]])
            X_test = scaler.transform(X_test)
            prob = clf.predict_proba(X_test)[0][1]
            pred = clf.predict(X_test)[0]
            results.append({
                "submission_id": features.get("submission_id"),
                "ai_probability": float(prob),
                "prediction": int(pred)
            })
        except Exception as e:
            continue
    
    log_msg(f"✓ Completed predictions for {len(results):,} submissions")
    
    # [8] Save results
    log_msg("Saving results...")
    
    with open("full_dataset_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    log_msg(f"✓ Saved to full_dataset_results.json")
    
    # High risk
    high_risk = [r for r in results if r['ai_probability'] >= 0.60]
    with open("high_risk_submissions.csv", 'w') as f:
        f.write("submission_id,ai_probability,prediction\n")
        for r in sorted(high_risk, key=lambda x: x['ai_probability'], reverse=True):
            f.write(f"{r['submission_id']},{r['ai_probability']:.4f},{r['prediction']}\n")
    log_msg(f"✓ Saved {len(high_risk):,} high-risk to high_risk_submissions.csv")
    
    # Statistics
    ai_count = sum(1 for r in results if r['prediction'] == 1)
    ai_rate = 100 * ai_count / len(results) if results else 0
    
    summary = f"""
AI Detection Summary
====================
Total analyzed: {len(results):,}
AI-detected: {ai_count:,} ({ai_rate:.2f}%)
Human code: {len(results) - ai_count:,} ({100-ai_rate:.2f}%)
High-risk (prob>=0.60): {len(high_risk):,} ({100*len(high_risk)/len(results):.2f}%)

Statistics:
  Mean AI prob: {np.mean([r['ai_probability'] for r in results]):.4f}
  Std AI prob: {np.std([r['ai_probability'] for r in results]):.4f}
  Min: {np.min([r['ai_probability'] for r in results]):.4f}
  Max: {np.max([r['ai_probability'] for r in results]):.4f}
"""
    
    with open("ai_detection_summary.txt", 'w') as f:
        f.write(summary)
    
    log_msg(summary)
    log_msg("="*80)
    log_msg("✓ Complete!")

if __name__ == "__main__":
    main()
