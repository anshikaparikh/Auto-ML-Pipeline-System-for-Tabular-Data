# utils/preprocess.py
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler

def drop_irrelevant_features(df, features_to_drop):
    """
    Drops irrelevant features from the dataframe based on user selection.
    """
    if not features_to_drop:
        return df
    df = df.drop(columns=features_to_drop, errors='ignore')
    return df

def handle_missing_values(df, strategy_map=None, default_strategy='mean', add_missing_flag=False):
    df_copy = df.copy()
    strategy_map = strategy_map or {}

    for col in df_copy.columns:
        col_strategy = strategy_map.get(col, default_strategy)

        if add_missing_flag:
            df_copy[f"{col}_null_flag"] = df_copy[col].isnull().astype(int)

        if col_strategy is None:
            continue

        if col_strategy == 'drop':
            df_copy = df_copy.dropna(subset=[col])
        elif col_strategy == 'mean' and df_copy[col].dtype in ['float64','int64']:
            df_copy[col].fillna(df_copy[col].mean(), inplace=True)
        elif col_strategy == 'median' and df_copy[col].dtype in ['float64','int64']:
            df_copy[col].fillna(df_copy[col].median(), inplace=True)
        elif col_strategy == 'mode':
            df_copy[col].fillna(df_copy[col].mode()[0], inplace=True)
        elif isinstance(col_strategy, dict) and 'custom' in col_strategy:
            fill_value = col_strategy['custom']
            df_copy[col].fillna(fill_value, inplace=True)

    return df_copy


def encode_columns(df, encoding_type, columns):
    df_copy = df.copy()
    if encoding_type == 'Label Encoding':
        le = LabelEncoder()
        for col in columns:
            df_copy[col] = le.fit_transform(df_copy[col].astype(str))
    elif encoding_type == 'OneHot Encoding':
        df_copy = pd.get_dummies(df_copy, columns=columns)
    return df_copy


def scale_columns(df, scaling_type, columns):
    df_copy = df.copy()
    if scaling_type == 'Standard':
        scaler = StandardScaler()
    elif scaling_type == 'MinMax':
        scaler = MinMaxScaler()
    else:
        return df_copy
    df_copy[columns] = scaler.fit_transform(df_copy[columns])
    return df_copy
