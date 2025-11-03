import streamlit as st
import pandas as pd
from utils.model_trainer import (
    train_model, 
    hyperparameter_tuning, 
    classification_models, 
    regression_models
)
from sklearn.model_selection import train_test_split

st.title("🤖 Model Training & Evaluation")

# ------------------- Load Data -------------------
if "df" not in st.session_state:
    st.warning("⚠️ Please upload and preprocess your dataset first.")
    st.stop()

df = st.session_state.df.copy()

# ------------------- Target Column -------------------
st.subheader("1️⃣ Select Target Variable")
target_col = st.selectbox("Choose target column", df.columns)

if target_col:
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # ------------------- Problem Type -------------------
    st.subheader("2️⃣ Select Problem Type")
    problem_type = st.radio("Choose problem type:", ["Classification", "Regression"])

    # ------------------- Train-Test Split -------------------
    test_size = st.slider("Test Size (%)", 10, 50, 20) / 100
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    # ------------------- Model Selection -------------------
    st.subheader("3️⃣ Choose Model(s)")
    if problem_type == "Classification":
        model_choices = st.multiselect("Select Classification Models", list(classification_models.keys()))
    else:
        model_choices = st.multiselect("Select Regression Models", list(regression_models.keys()))

    # ------------------- Hyperparameter Tuning -------------------
    st.subheader("4️⃣ Hyperparameter Tuning")
    tune = st.checkbox("Enable Hyperparameter Tuning?")

    if st.button("🚀 Train Model(s)"):
        if not model_choices:
            st.warning("⚠️ Please select at least one model to train.")
        else:
            for model_choice in model_choices:
                st.write(f"### 🔹 Training `{model_choice}`...")

                if tune:
                    # Simple param grids for demo (extend later)
                    if problem_type == "Classification":
                        if model_choice == "Logistic Regression":
                            param_grid = {"C": [0.1, 1, 10], "solver": ["liblinear", "lbfgs"]}
                        elif model_choice == "Decision Tree":
                            param_grid = {"max_depth": [3, 5, 10, None], "min_samples_split": [2, 5, 10]}
                        elif model_choice == "Random Forest":
                            param_grid = {"n_estimators": [50, 100, 200], "max_depth": [3, 5, 10, None]}
                        elif model_choice == "SVM":
                            param_grid = {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"]}
                        elif model_choice == "KNN":
                            param_grid = {"n_neighbors": [3, 5, 7, 11]}
                        else:
                            param_grid = {}
                    else:  # Regression
                        if model_choice == "Linear Regression":
                            param_grid = {}
                        elif model_choice == "Ridge Regression":
                            param_grid = {"alpha": [0.1, 1.0, 10.0]}
                        elif model_choice == "Lasso Regression":
                            param_grid = {"alpha": [0.001, 0.01, 0.1, 1.0]}
                        elif model_choice == "Decision Tree Regressor":
                            param_grid = {"max_depth": [3, 5, 10, None], "min_samples_split": [2, 5, 10]}
                        elif model_choice == "Random Forest Regressor":
                            param_grid = {"n_estimators": [50, 100, 200], "max_depth": [3, 5, 10, None]}
                        elif model_choice == "SVR":
                            param_grid = {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"]}
                        elif model_choice == "KNN Regressor":
                            param_grid = {"n_neighbors": [3, 5, 7, 11]}
                        else:
                            param_grid = {}

                    best_model, best_params, best_score = hyperparameter_tuning(
                        model_choice, param_grid, X_train, y_train, method="random", problem_type=problem_type
                    )

                    st.success(f"✅ Best Params: {best_params}")
                    st.info(f"📊 Best CV Score: {best_score:.4f}")
                    st.session_state.model = best_model

                else:
                    model, metrics = train_model(model_choice, X_train, y_train, X_test, y_test, problem_type)

                    st.success("✅ Model trained successfully!")
                    st.markdown("### 📊 Performance Metrics")
                    st.json(metrics)

                    st.session_state.model = model
