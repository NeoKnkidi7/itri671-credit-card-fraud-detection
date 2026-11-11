import argparse, sys
from pathlib import Path
import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))
from fraud_detection.data import load_transactions, profile_dataset
from fraud_detection.features import split_and_scale
from fraud_detection.models import build_random_forest, build_xgboost
from fraud_detection.evaluation import evaluate_classifier, paired_t_test, save_json

parser = argparse.ArgumentParser()
parser.add_argument('--data', required=True)
parser.add_argument('--demo', action='store_true')
args = parser.parse_args()

df = load_transactions(args.data)
profile = profile_dataset(df)
X_train, X_test, y_train, y_test, scaler = split_and_scale(df)
models = {'random_forest': build_random_forest()}
try:
    models['xgboost'] = build_xgboost()
except Exception as e:
    print(f'Skipping XGBoost: {e}')

results = {'profile': profile, 'models': {}, 'cv_f1': {}}
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
for name, model in models.items():
    print(f'Training {name}...')
    cv_scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='f1', n_jobs=-1)
    model.fit(X_train, y_train)
    results['cv_f1'][name] = [float(x) for x in cv_scores]
    results['models'][name] = evaluate_classifier(model, X_test, y_test)
    Path('models').mkdir(exist_ok=True)
    joblib.dump(model, f'models/{name}.joblib')

if 'random_forest' in results['cv_f1'] and 'xgboost' in results['cv_f1']:
    results['paired_t_test_f1'] = paired_t_test(results['cv_f1']['random_forest'], results['cv_f1']['xgboost'])

save_json(results, 'reports/metrics.json')
print('Saved reports/metrics.json and models/*.joblib')
