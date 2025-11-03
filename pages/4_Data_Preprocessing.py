import streamlit as st
import pandas as pd
from utils.preprocess import handle_missing_values, encode_columns, scale_columns, drop_irrelevant_features

st.title("🧹 Data Preprocessing")

# Load data
if 'df' not in st.session_state:
    st.warning("⚠️ Please upload a dataset first.")
    st.stop()

df = st.session_state.df.copy()

# 1️⃣ DROP IRRELEVANT FEATURES
st.subheader("1️⃣ Drop Irrelevant Features")
st.write("Select columns that you think are not important or irrelevant for your model.")

cols = df.columns.tolist()
features_to_drop = st.multiselect("Select columns to drop", cols)

if st.button("Drop Selected Features"):
    df = drop_irrelevant_features(df, features_to_drop)
    st.success(f"✅ Dropped columns: {features_to_drop}")
    st.dataframe(df.head())

# 2️⃣ HANDLE MISSING VALUES
st.subheader("2️⃣ Handle Missing Values (Break-even Approach)")
null_counts = df.isnull().sum()
st.write("Columns with nulls:")
st.dataframe(pd.DataFrame({"Column": null_counts.index, "Null Count": null_counts.values}))

manual_cols = st.multiselect("Select columns to handle manually (others use default)", df.columns[df.isnull().sum() > 0])

strategy_map = {}
for col in manual_cols:
    strategy = st.selectbox(
        f"Strategy for {col}",
        ['drop', 'mean', 'median', 'mode', 'custom', 'None (leave as-is)'],
        index=1
    )
    if strategy == 'custom':
        fill_value = st.text_input(f"Custom value for {col}")
        strategy_map[col] = {'custom': fill_value}
    elif strategy == 'None (leave as-is)':
        strategy_map[col] = None
    else:
        strategy_map[col] = strategy

default_strategy = st.selectbox("Default strategy for other columns with nulls", ['mean', 'median', 'mode', 'None (leave as-is)'], index=0)
add_flag = st.checkbox("Add missing flag column for all columns with nulls?", value=True)

if st.button("Apply Missing Value Handling"):
    df = handle_missing_values(df, strategy_map=strategy_map, default_strategy=default_strategy, add_missing_flag=add_flag)
    st.success("✅ Missing value handling completed!")

# 3️⃣ ENCODE CATEGORICAL COLUMNS
st.subheader("3️⃣ Encode Categorical Columns")
cat_cols = df.select_dtypes(include='object').columns.tolist()
if cat_cols:
    encode_cols = st.multiselect("Select columns to encode", cat_cols)
    encoding_type = st.radio("Encoding type", ['Label Encoding', 'OneHot Encoding'])
    if st.button("Apply Encoding"):
        df = encode_columns(df, encoding_type, encode_cols)
        st.success("✅ Encoding applied.")
else:
    st.info("No categorical columns found.")

# 4️⃣ SCALE NUMERICAL COLUMNS
st.subheader("4️⃣ Scale Numerical Columns")
num_cols = df.select_dtypes(include='number').columns.tolist()
scale_cols = st.multiselect("Select columns to scale", num_cols)
scale_type = st.radio("Scaler", ['Standard', 'MinMax'])
if st.button("Apply Scaling"):
    df = scale_columns(df, scale_type, scale_cols)
    st.success("✅ Scaling applied.")

# Preview and save
st.subheader("📊 Preview Processed Data")
st.dataframe(df.head())

st.session_state.df = df
st.session_state['preprocessed_df'] = df

csv = df.to_csv(index=False).encode('utf-8')
st.download_button("⬇️ Download Processed Data", csv, "processed_data.csv", "text/csv")

