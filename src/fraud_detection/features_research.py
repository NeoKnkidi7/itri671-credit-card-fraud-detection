import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']


def clean_data(df):
    """
    Research preprocessing for the primary benchmark.

    The original Kaggle observations are preserved.
    Missing rows are removed only if present.
    Duplicate observations are NOT removed because the benchmark
    dataset is retained as supplied.
    """
    return df.dropna().reset_index(drop=True)


def split_data(df, test_size=0.2, random_state=42):
    """
    Create a stratified train/test split using the original
    benchmark features.

    Scaling is deliberately not performed here. It should be
    performed inside the modelling pipeline to avoid information
    leakage during cross-validation.
    """
    df = clean_data(df)

    X = df[FEATURE_COLUMNS].copy()
    y = df['Class'].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )

    return X_train, X_test, y_train, y_test