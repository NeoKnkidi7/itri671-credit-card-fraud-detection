from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
try:
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import SMOTE
except Exception:
    ImbPipeline = Pipeline
    SMOTE = None

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None


def build_random_forest(random_state=42):
    clf = RandomForestClassifier(
        n_estimators=100, max_depth=10, max_features='sqrt',
        class_weight='balanced_subsample', random_state=random_state, n_jobs=-1
    )
    steps = []
    if SMOTE is not None:
        steps.append(('smote', SMOTE(random_state=random_state)))
    steps.append(('model', clf))
    return ImbPipeline(steps)


def build_xgboost(random_state=42):
    if XGBClassifier is None:
        raise ImportError('xgboost is not installed. Install requirements.txt or skip XGBoost.')
    clf = XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        objective='binary:logistic', eval_metric='logloss', random_state=random_state,
        n_jobs=-1
    )
    steps = []
    if SMOTE is not None:
        steps.append(('smote', SMOTE(random_state=random_state)))
    steps.append(('model', clf))
    return ImbPipeline(steps)
