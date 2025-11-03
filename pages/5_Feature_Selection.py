# pages/feature_selection.py

import streamlit as st
import pandas as pd
from utils.featureSel import (
    variance_threshold_selector,
    correlation_filter,
    mutual_info_selector,
    rfe_selector,
    tree_based_selector
)

st.set_page_config(page_title="Feature Selection", layout="wide")
st.title("🔎 Feature Selection")

# Load data (prefer preprocessed)
df = None
if 'preprocessed_df' in st.session_state:
    df = st.session_state['preprocessed_df'].copy()
elif 'df' in st.session_state:
    df = st.session_state['df'].copy()
else:
    st.warning("Please upload and preprocess data first.")
    st.stop()

st.markdown("**Dataset preview:**")
st.dataframe(df.head())

# Ask user for target (if needed for MI, RFE, tree-based)
all_columns = df.columns.tolist()
target = st.selectbox("Select target column (required for some methods)", ["-- none --"] + all_columns)

# Sidebar: choose method
st.sidebar.header("Select feature selection method")
method = st.sidebar.selectbox("Method", [
    "Variance Threshold (filter)",
    "Correlation Filter (remove collinear)",
    "Mutual Information (filter - needs target)",
    "RFE (wrapper - needs target)",
    "Tree-based importance (embedded - needs target)"
])

st.sidebar.markdown("**Parameters**")
# Common params
if method == "Variance Threshold (filter)":
    thresh = st.sidebar.number_input("Variance threshold", value=0.0, step=0.01, format="%.3f")
elif method == "Correlation Filter (remove collinear)":
    corr_thresh = st.sidebar.slider(
    "Correlation threshold (drop pairs > )",
    min_value=0.5,
    max_value=0.99,
    value=0.9,
    step=0.01
)

elif method == "Mutual Information (filter - needs target)":
    top_k_mi = st.sidebar.number_input("Top-K features (0 = all non-zero)", min_value=0, value=0)
    problem_type = st.sidebar.selectbox("Problem type", ["classification", "regression"])
elif method == "RFE (wrapper - needs target)":
    n_sel = st.sidebar.number_input("Number of features to select", min_value=1, value=min(10, max(1, df.shape[1]//2)))
    problem_type = st.sidebar.selectbox("Problem type", ["classification", "regression"])
elif method == "Tree-based importance (embedded - needs target)":
    top_k_tree = st.sidebar.number_input("Top-K features (0 = all non-zero)", min_value=0, value=10)
    problem_type = st.sidebar.selectbox("Problem type", ["classification", "regression"])

# Show guidance & checks
st.markdown("### ⚙️ Method info & checks")
if method in ["Mutual Information (filter - needs target)", "RFE (wrapper - needs target)", "Tree-based importance (embedded - needs target)"]:
    if target == "-- none --":
        st.error("This method requires a target column. Please select the target from the dropdown above.")
        st.stop()

# Execute selection
if st.button("Run Feature Selection"):
    X = df.drop(columns=[target]) if (target != "-- none --") else df.copy()
    y = df[target] if (target != "-- none --") else None

    st.info(f"Running `{method}`... This may take a few seconds for large datasets.")
    selected = []
    result_details = None

    try:
        if method == "Variance Threshold (filter)":
            selected = variance_threshold_selector(X, threshold=thresh)
            result_details = {"kept_count": len(selected)}

        elif method == "Correlation Filter (remove collinear)":
            selected = correlation_filter(X, threshold=corr_thresh)
            result_details = {"kept_count": len(selected)}

        elif method == "Mutual Information (filter - needs target)":
            mi_series, selected = mutual_info_selector(X, y, problem_type=problem_type, top_k=(None if top_k_mi==0 else top_k_mi))
            result_details = {"mi_scores": mi_series}

        elif method == "RFE (wrapper - needs target)":
            selected = rfe_selector(X, y, n_features_to_select=n_sel, problem_type=problem_type)
            result_details = {"kept_count": len(selected)}

        elif method == "Tree-based importance (embedded - needs target)":
            imp_series, selected = tree_based_selector(X, y, problem_type=problem_type, top_k=(None if top_k_tree==0 else top_k_tree))
            result_details = {"importances": imp_series}

        # Show results
        st.success(f"Feature selection completed — {len(selected)} features selected.")
        st.markdown("### ✅ Selected Features")
        st.write(selected)

        # Show details if available
        if result_details:
            if "mi_scores" in result_details:
                st.markdown("#### Mutual Information Scores")
                st.dataframe(result_details["mi_scores"].to_frame("MI Score").reset_index().rename(columns={"index":"feature"}))
            if "importances" in result_details:
                st.markdown("#### Feature Importances (Tree-based)")
                st.dataframe(result_details["importances"].to_frame("importance").reset_index().rename(columns={"index":"feature"}))

        # Save reduced dataframe to session_state
        reduced_df = df[selected].copy() if target == "-- none --" else pd.concat([df[target], df[selected]], axis=1)
        st.session_state['selected_features'] = selected
        st.session_state['reduced_df'] = reduced_df
        st.success("✅ Reduced dataset saved to session_state['reduced_df']")

        # Offer download
        csv = reduced_df.to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Download reduced dataset (CSV)", csv, file_name="reduced_dataset.csv", mime="text/csv")

    except Exception as e:
        st.error(f"Feature selection failed: {e}")
