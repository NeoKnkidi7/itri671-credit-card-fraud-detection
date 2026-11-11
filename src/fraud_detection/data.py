import pandas as pd
from pathlib import Path

EXPECTED_COLUMNS = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount', 'Class']

def load_transactions(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'Dataset not found: {path}')
    df = pd.read_csv(path)
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f'Missing expected columns: {missing}')
    return df[EXPECTED_COLUMNS].copy()

def profile_dataset(df):
    return {
        'rows': int(len(df)),
        'columns': int(df.shape[1]),
        'missing_values': int(df.isna().sum().sum()),
        'duplicates': int(df.duplicated().sum()),
        'fraud_count': int(df['Class'].sum()),
        'fraud_rate': float(df['Class'].mean())
    }
