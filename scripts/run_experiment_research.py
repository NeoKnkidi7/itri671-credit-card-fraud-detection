import argparse
import sys
from pathlib import Path

import joblib
import json

from sklearn.model_selection import StratifiedKFold, cross_val_score

sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

from fraud_detection.data import load_transactions, profile_dataset
from fraud_detection.features_research import split_data
from fraud_detection.models_research import (
    build_random_forest,
    build_xgboost
)
from fraud_detection.evaluation import (
    evaluate_classifier,
    paired_t_test,
    save_json
)


RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 10


parser = argparse.ArgumentParser(
    description='Run the primary research benchmark experiment.'
)

parser.add_argument(
    '--data',
    required=True,
    help='Path to the real Kaggle creditcard.csv dataset.'
)

args = parser.parse_args()


# ---------------------------------------------------------
# 1. Load the real benchmark dataset
# ---------------------------------------------------------

print('=' * 70)
print('PRIMARY RESEARCH EXPERIMENT')
print('=' * 70)

print('\nLoading dataset...')
df = load_transactions(args.data)

profile = profile_dataset(df)

print('\nDataset profile:')
print(json.dumps(profile, indent=2))


# ---------------------------------------------------------
# 2. Stratified train/test split
# ---------------------------------------------------------

print('\nCreating stratified 80/20 train-test split...')

X_train, X_test, y_train, y_test = split_data(
    df,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

print(f'X_train shape: {X_train.shape}')
print(f'X_test shape:  {X_test.shape}')

print('\nTraining class distribution:')
print(y_train.value_counts().sort_index())

print('\nTest class distribution:')
print(y_test.value_counts().sort_index())


# ---------------------------------------------------------
# 3. Define models
# ---------------------------------------------------------

models = {
    'random_forest': build_random_forest(
        random_state=RANDOM_STATE
    )
}

try:
    models['xgboost'] = build_xgboost(
        random_state=RANDOM_STATE
    )
except Exception as e:
    print(f'\nXGBoost unavailable: {e}')


# ---------------------------------------------------------
# 4. 10-fold stratified cross-validation
# ---------------------------------------------------------

skf = StratifiedKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

results = {
    'experiment': 'primary_research_benchmark',
    'dataset': str(args.data),
    'random_state': RANDOM_STATE,
    'test_size': TEST_SIZE,
    'cv_folds': CV_FOLDS,
    'preprocessing': {
        'duplicates_removed': False,
        'missing_values_removed': True,
        'contextual_features_added': False,
        'original_benchmark_features': True,
        'smote_inside_pipeline': True
    },
    'profile': profile,
    'models': {},
    'cv_f1': {}
}


# ---------------------------------------------------------
# 5. Train and evaluate
# ---------------------------------------------------------

for name, model in models.items():

    print('\n' + '=' * 70)
    print(f'TRAINING: {name.upper()}')
    print('=' * 70)

    print('\nRunning 10-fold cross-validation...')

    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=skf,
        scoring='f1',
        n_jobs=-1
    )

    print('\nFold F1 scores:')

    for i, score in enumerate(cv_scores, start=1):
        print(f'Fold {i}: {score:.6f}')

    print(f'\nMean CV F1: {cv_scores.mean():.6f}')
    print(f'Std CV F1:  {cv_scores.std():.6f}')

    print('\nTraining final model on complete training set...')

    model.fit(X_train, y_train)

    print('Evaluating on untouched test set...')

    test_metrics = evaluate_classifier(
        model,
        X_test,
        y_test
    )

    print('\nTest-set results:')

    for metric, value in test_metrics.items():
        print(f'{metric}: {value}')

    results['cv_f1'][name] = [
        float(x) for x in cv_scores
    ]

    results['models'][name] = test_metrics

    Path('models').mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = Path(
        f'models/{name}_research.joblib'
    )

    joblib.dump(
        model,
        model_path
    )

    print(f'\nSaved model: {model_path}')


# ---------------------------------------------------------
# 6. Statistical comparison
# ---------------------------------------------------------

if (
    'random_forest' in results['cv_f1']
    and 'xgboost' in results['cv_f1']
):

    print('\n' + '=' * 70)
    print('PAIRED STATISTICAL COMPARISON')
    print('=' * 70)

    test_result = paired_t_test(
        results['cv_f1']['random_forest'],
        results['cv_f1']['xgboost']
    )

    results['paired_t_test_f1'] = test_result

    print(
        f"T-statistic: {test_result['t_statistic']:.6f}"
    )

    print(
        f"P-value: {test_result['p_value']:.6f}"
    )

    print(
        f"Alpha: {test_result['alpha']}"
    )

    print(
        f"Significant: {test_result['significant']}"
    )


# ---------------------------------------------------------
# 7. Save results
# ---------------------------------------------------------

Path('reports').mkdir(
    parents=True,
    exist_ok=True
)

output_path = 'reports/metrics_research.json'

save_json(
    results,
    output_path
)

print('\n' + '=' * 70)
print('EXPERIMENT COMPLETE')
print('=' * 70)

print(f'\nResults saved to: {output_path}')
print('Research models saved to: models/')