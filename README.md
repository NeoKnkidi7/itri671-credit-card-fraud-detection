# Machine Learning for Credit Card Fraud Detection in South African Banking

This codebase supports the ITRI671 implementation package. It compares Random Forest and XGBoost for imbalanced credit card fraud detection, applies SMOTE only on training data, evaluates fraud-sensitive metrics, performs paired fold-level comparison, and includes optional SHAP/LIME explainability.

## Dataset
Place the Kaggle `creditcard.csv` file in:

```text
data/raw/creditcard.csv
```

The expected columns are `Time`, `V1` to `V28`, `Amount`, and `Class`.

## Quick demo without Kaggle data
Run:

```bash
python scripts/generate_synthetic_demo_data.py
python scripts/run_experiment.py --data data/raw/creditcard_demo.csv --demo
```

The synthetic demo data is only for checking that the pipeline works. Academic results should be produced using the real benchmark dataset.

## Main commands

```bash
python scripts/run_experiment.py --data data/raw/creditcard.csv
python scripts/explain_model.py --model models/best_model.joblib --data data/raw/creditcard.csv
```

## Project structure

```text
configs/                 Configuration files
src/fraud_detection/      Reusable Python modules
scripts/                  Command-line scripts
data/raw/                 Raw input dataset location
data/processed/           Processed outputs
models/                   Stored trained models
reports/                  Metrics, figures and explanations
```
