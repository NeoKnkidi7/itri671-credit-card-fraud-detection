import pandas as pd
from sklearn.model_selection import train_test_split

BASE_FEATURE_COLUMNS = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']

CONTEXTUAL_FEATURE_COLUMNS = [
    'hour',
    'night_22_04_flag',
    'amount_near_45_or_99_flag'
]


def clean_data(df):
    """
    Preserve the original Kaggle observations.
    Only rows containing missing values are removed.
    """
    return df.dropna().reset_index(drop=True)


def add_contextual_features(df):
    """
    Add domain-inspired contextual transaction features.

    Time is measured in seconds from the beginning of the
    two-day observation period in the Kaggle benchmark.
    """

    df = df.copy()

    df['hour'] = ((df['Time'] % 86400) // 3600).astype(int)

    df['night_22_04_flag'] = (
        (df['hour'] >= 22) |
        (df['hour'] < 4)
    ).astype(int)

    df['amount_near_45_or_99_flag'] = (
        (df['Amount'].sub(45).abs() <= 1) |
        (df['Amount'].sub(99).abs() <= 1)
    ).astype(int)

    return df


def split_data(df, test_size=0.2, random_state=42):

    df = clean_data(df)
    df = add_contextual_features(df)

    feature_columns = (
        BASE_FEATURE_COLUMNS +
        CONTEXTUAL_FEATURE_COLUMNS
    )

    X = df[feature_columns].copy()
    y = df['Class'].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )

    return X_train, X_test, y_train, y_test