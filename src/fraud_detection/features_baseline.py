import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']

def clean_data(df):
    return df.drop_duplicates().dropna().reset_index(drop=True)

def add_contextual_features(df):
    out = df.copy()
    seconds_day = 24 * 60 * 60
    hour = ((out['Time'] % seconds_day) // 3600).astype(int)
    out['hour'] = hour
    out['night_22_04_flag'] = ((hour >= 22) | (hour < 4)).astype(int)
    out['amount_near_45_or_99_flag'] = (
        np.isclose(out['Amount'], 45, atol=2) | np.isclose(out['Amount'], 99, atol=2)
    ).astype(int)
    return out

def split_and_scale(df, test_size=0.2, random_state=42, add_context=True):
    df = clean_data(df)
    if add_context:
        df = add_contextual_features(df)
    y = df['Class'].astype(int)
    X = df.drop(columns=['Class'])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    scale_cols = [c for c in ['Time', 'Amount'] if c in X_train.columns]
    scaler = StandardScaler()
    X_train.loc[:, scale_cols] = scaler.fit_transform(X_train[scale_cols])
    X_test.loc[:, scale_cols] = scaler.transform(X_test[scale_cols])
    return X_train, X_test, y_train, y_test, scaler
