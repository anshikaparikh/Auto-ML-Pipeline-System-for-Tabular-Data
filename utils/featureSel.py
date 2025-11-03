# utils/feature_selection_utils.py

import pandas as pd
import numpy as np

from sklearn.feature_selection import VarianceThreshold, mutual_info_classif, mutual_info_regression
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

def _ensure_numeric_df(X):
    """
    Convert non-numeric columns by label-encoding them temporarily.
    Returns transformed X and mapping of columns that were encoded.
    """
    X2 = X.copy()
    encoded_cols = {}
    for col in X2.columns:
        if not pd.api.types.is_numeric_dtype(X2[col]):
            le = LabelEncoder()
            X2[col] = le.fit_transform(X2[col].astype(str))
            encoded_cols[col] = le
    return X2, encoded_cols

# -------------------
# Filter Methods
# -------------------

def variance_threshold_selector(X: pd.DataFrame, threshold: float = 0.0):
    """
    Remove features with variance <= threshold.
    Returns list of selected columns.
    """
    if X.empty:
        return []
    selector = VarianceThreshold(threshold=threshold)
    selector.fit(X.fillna(0))
    support = selector.get_support()
    selected = X.columns[support].tolist()
    return selected

def correlation_filter(X: pd.DataFrame, threshold: float = 0.9):
    """
    Remove one of pairwise highly correlated features.
    Returns list of selected columns.
    """
    if X.empty:
        return []
    X_num, _ = _ensure_numeric_df(X)
    corr = X_num.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
    selected = [c for c in X.columns if c not in to_drop]
    return selected

# -------------------
# Mutual Information
# -------------------

def mutual_info_selector(X: pd.DataFrame, y: pd.Series, problem_type: str = "classification", top_k: int = None):
    """
    Compute mutual info between each feature and target.
    problem_type: "classification" or "regression"
    Returns sorted list of (feature, score) and selected feature names (top_k or all non-zero)
    """
    X_num, _ = _ensure_numeric_df(X)
    X_num = X_num.fillna(0)
    if problem_type == "classification":
        scores = mutual_info_classif(X_num, y)
    else:
        scores = mutual_info_regression(X_num, y)
    mi = pd.Series(scores, index=X.columns).sort_values(ascending=False)
    if top_k:
        selected = mi.head(top_k).index.tolist()
    else:
        selected = mi[mi > 0].index.tolist()
    return mi, selected

# -------------------
# Wrapper / Embedded methods
# -------------------

def rfe_selector(X: pd.DataFrame, y: pd.Series, estimator=None, n_features_to_select=10, problem_type="classification"):
    """
    Recursive Feature Elimination (RFE).
    estimator: sklearn estimator (if None uses LogisticRegression or RandomForest)
    Returns list of selected columns.
    """
    X_num, _ = _ensure_numeric_df(X)
    X_num = X_num.fillna(0)

    if estimator is None:
        if problem_type == "classification":
            estimator = LogisticRegression(max_iter=1000)
        else:
            estimator = RandomForestRegressor(n_estimators=50, random_state=42)

    rfe = RFE(estimator=estimator, n_features_to_select=min(n_features_to_select, X_num.shape[1]))
    rfe.fit(X_num, y)
    selected = X.columns[rfe.support_].tolist()
    return selected

def tree_based_selector(X: pd.DataFrame, y: pd.Series, problem_type="classification", top_k=None):
    """
    Use tree-based model for feature importance (RandomForest).
    Returns (importances_series, selected_columns)
    """
    X_num, _ = _ensure_numeric_df(X)
    X_num = X_num.fillna(0)

    if problem_type == "classification":
        model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    else:
        model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)

    model.fit(X_num, y)
    imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    if top_k:
        selected = imp.head(top_k).index.tolist()
    else:
        # keep features with non-zero importance
        selected = imp[imp > 0].index.tolist()
    return imp, selected
