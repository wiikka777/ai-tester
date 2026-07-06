# README (Experiment Steps)

## Project Description
This project aims to detect whether code is AI-generated using a combination of CodeBERT, multi-feature extraction, and XGBoost.  

---

## Experiment Steps

### Data Preprocessing
```bash
# Keep only the last submission for each student
python scripts/data-processing/clean_last_success.py

# Split data into time slices
python scripts/data-processing/clean_time_slices.py
```

### Feature Extraction
```bash
# Extract features for AI-generated and student-written code
python scripts/data-processing/batch_inference.py
```

### Feature Analysis
```bash
# Visualization
python scripts/analysis/visualization.py

# Statistical testing
python scripts/analysis/statistical_testing.py
```

### Model Training & Threshold Optimization
```bash
# Train model and search for optimal threshold
python scripts/experiments/threshold_calibration.py
```

###  Three Model Comparison
```bash
# Run full comparison experiment
python scripts/experiments/comparison_experiment.py
```

### FPR Calibration
```bash
# Control false positive rate
python scripts/analysis/calibrate_fpr_subset_a.py
```

### Full Dataset Inference
```bash
# Run prediction on the full dataset
python scripts/data-processing/inference_full_dataset.py
```

### Post Analysis
```bash
# Analyze AI code characteristics
python scripts/analysis/analyze_post2024_ai_characteristics.py

# Analyze temporal trends
python scripts/analysis/analyze_adoption_over_time.py
python scripts/analysis/analyze_post_2022_11_codebert.py
```

### Notes
This project was executed across multiple servers, so data paths may vary between scripts.
To reproduce the experiments, please adjust the file paths and filenames according to your local environment after downloading the data.
The dataset used in this project is private, and all sensitive or personal data has been removed.
