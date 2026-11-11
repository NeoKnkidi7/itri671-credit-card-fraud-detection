import argparse
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

from fraud_detection.data import load_transactions
from fraud_detection.features_research import split_data


parser = argparse.ArgumentParser(
    description='Generate SHAP explanations for the primary research model.'
)

parser.add_argument('--model', required=True)
parser.add_argument('--data', required=True)

args = parser.parse_args()


# ---------------------------------------------------------
# 1. Load trained research model
# ---------------------------------------------------------

print('=' * 70)
print('RESEARCH MODEL EXPLAINABILITY')
print('=' * 70)

print('\nLoading model...')
model = joblib.load(args.model)

print(f'Model: {args.model}')
print(f'Model type: {type(model)}')


# ---------------------------------------------------------
# 2. Load the original Kaggle dataset
# ---------------------------------------------------------

print('\nLoading dataset...')

df = load_transactions(args.data)

X_train, X_test, y_train, y_test = split_data(df)

print(f'X_test shape: {X_test.shape}')
print(f'Number of features: {X_test.shape[1]}')


# ---------------------------------------------------------
# 3. Select a reproducible sample
# ---------------------------------------------------------

sample_size = min(500, len(X_test))

X_sample = X_test.sample(
    sample_size,
    random_state=42
)

print(f'SHAP sample size: {len(X_sample)}')


# ---------------------------------------------------------
# 4. Extract the actual estimator
# ---------------------------------------------------------

try:

    estimator = model.named_steps.get('model', model)

    print(f'\nEstimator: {type(estimator)}')

except Exception:

    estimator = model


# ---------------------------------------------------------
# 5. SHAP explanation
# ---------------------------------------------------------

Path('reports/figures').mkdir(
    parents=True,
    exist_ok=True
)

try:

    import shap

    print('\nCreating SHAP explanation...')

    explainer = shap.TreeExplainer(estimator)

    shap_values = explainer.shap_values(X_sample)

    # Handle different SHAP output formats
    if isinstance(shap_values, list):

        if len(shap_values) == 2:
            shap_values_plot = shap_values[1]
        else:
            shap_values_plot = shap_values[0]

    else:

        shap_values_plot = shap_values

        if len(getattr(shap_values, 'shape', [])) == 3:
            shap_values_plot = shap_values[:, :, 1]


    # -----------------------------------------------------
    # Summary plot
    # -----------------------------------------------------

    plt.figure()

    shap.summary_plot(
        shap_values_plot,
        X_sample,
        show=False
    )

    plt.tight_layout()

    output_path = (
        'reports/figures/'
        + Path(args.model).stem
        + '_shap_summary.png'
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches='tight'
    )

    plt.close()

    print(f'\nSaved: {output_path}')


    # -----------------------------------------------------
    # Bar importance plot
    # -----------------------------------------------------

    plt.figure()

    shap.summary_plot(
        shap_values_plot,
        X_sample,
        plot_type='bar',
        show=False
    )

    plt.tight_layout()

    bar_path = (
        'reports/figures/'
        + Path(args.model).stem
        + '_shap_importance.png'
    )

    plt.savefig(
        bar_path,
        dpi=200,
        bbox_inches='tight'
    )

    plt.close()

    print(f'Saved: {bar_path}')


except Exception as e:

    print('\nSHAP explanation failed:')
    print(type(e).__name__, ':', e)

    sys.exit(1)


print('\n' + '=' * 70)
print('EXPLAINABILITY COMPLETE')
print('=' * 70)