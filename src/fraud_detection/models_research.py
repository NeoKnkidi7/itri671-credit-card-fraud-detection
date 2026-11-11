from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None


def build_random_forest(random_state=42):
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        max_features='sqrt',
        class_weight='balanced_subsample',
        random_state=random_state,
        n_jobs=-1
    )

    return Pipeline([
        ('smote', SMOTE(random_state=random_state)),
        ('model', clf)
    ])


def build_xgboost(random_state=42):
    if XGBClassifier is None:
        raise ImportError(
            'xgboost is not installed.'
        )

    clf = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        objective='binary:logistic',
        eval_metric='logloss',
        random_state=random_state,
        n_jobs=-1
    )

    return Pipeline([
        ('smote', SMOTE(random_state=random_state)),
        ('model', clf)
    ])