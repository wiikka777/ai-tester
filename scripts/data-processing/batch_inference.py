"""
Step 1: Batch Inference
Input: ai.json (AI-generated code), parsed.json (student code)
Output: experiment_results.csv (a table containing all analysis metrics)
"""
import pandas as pd
import json
import os
from method import AICodeAnalyzer

print("=" * 80)
print("Batch Inference")
print("=" * 80)

# 
print("\n[1] Loading datasets...")
with open("parsed.json", "r", encoding="utf-8") as f:
    student_data = json.load(f)
    
with open("ai.json", "r", encoding="utf-8") as f:
    ai_data = json.load(f)

print(f"✓ number of student code: {len(student_data) - 1}")
print(f"✓ number of AI code: {len(ai_data) - 1}")


print("\n[2] Initial AICodeAnalyzer...")
analyzer = AICodeAnalyzer()

results = []

def process_json(data, label):
    """Processing JSON format datasets"""
    headers = data[0]
    content_idx = headers.index('content')
    id_idx = headers.index('id')
    
    print(f"\n[3] analysing {label} code...")
    processed = 0
    skipped = 0
    
    for i, row in enumerate(data[1:], 1):
        code = row[content_idx]
        file_id = row[id_idx]
        
        # Skip empty code or code that is too short
        if not code or len(code.strip()) < 20:
            skipped += 1
            continue
        
        try:
            metrics = analyzer.analyze_code(code)
            results.append({
                "filename": file_id,
                "label": label,
                # Language model features
                "perplexity": metrics['perplexity'],
                "avg_token_probability": metrics['avg_token_probability'],
                "avg_entropy": metrics['avg_entropy'],
                "burstiness": metrics['burstiness'],
                # Code structural features
                "code_length": metrics['code_length'],
                "avg_line_length": metrics['avg_line_length'],
                "std_line_length": metrics['std_line_length'],
                "comment_ratio": metrics['comment_ratio'],
                "identifier_entropy": metrics['identifier_entropy'],
                "ngram_repetition": metrics['ngram_repetition']
            })
            processed += 1
            
            if processed % 10 == 0:
                print(f"  Processed{processed} {label} code...")
                
        except Exception as e:
            print(f"  ⚠ Wrong process {file_id}: {str(e)[:50]}")
            skipped += 1
    
    print(f"  ✓ {label} finished process: {processed} success, {skipped} skip")
    return processed, skipped

# Batch processing
student_count, student_skip = process_json(student_data, "Student")
ai_count, ai_skip = process_json(ai_data, "AI")

# Result
print("\n[4] Save result...")
df = pd.DataFrame(results)
output_file = "../data/experiment_results.csv"
df.to_csv(output_file, index=False)

print(f"✓ Result is saved in {output_file}")
print(f"  Total sample size: {len(df)}")
print(f"  - Student: {len(df[df['label'] == 'Student'])}")
print(f"  - AI: {len(df[df['label'] == 'AI'])}")


print("\n[5] Data statistics preview:")
print(df.groupby('label')[['perplexity', 'avg_token_probability', 'avg_entropy', 'burstiness', 
                           'code_length', 'avg_line_length', 'comment_ratio', 'identifier_entropy', 'ngram_repetition']].describe().round(4))

print("\n" + "=" * 80)
print("✓ Step one complete! The CSV table has been generated and can be used for subsequent visualization and statistical analysis.")
print("=" * 80)
