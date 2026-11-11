import json
from pathlib import Path
from scipy.stats import ttest_rel
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix


def evaluate_classifier(model, X_test, y_test):
    pred = model.predict(X_test)
    if hasattr(model, 'predict_proba'):
        prob = model.predict_proba(X_test)[:, 1]
    else:
        prob = pred
    return {
        'accuracy': float(accuracy_score(y_test, pred)),
        'precision': float(precision_score(y_test, pred, zero_division=0)),
        'recall': float(recall_score(y_test, pred, zero_division=0)),
        'f1': float(f1_score(y_test, pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_test, prob)),
        'confusion_matrix': confusion_matrix(y_test, pred).tolist()
    }


def paired_t_test(scores_a, scores_b):
    stat, p = ttest_rel(scores_a, scores_b)
    return {'t_statistic': float(stat), 'p_value': float(p), 'alpha': 0.05, 'significant': bool(p < 0.05)}


def save_json(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
