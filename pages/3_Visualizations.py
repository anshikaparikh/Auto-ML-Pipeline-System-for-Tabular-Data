import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="Visualizations", layout="wide")
st.title("📊 Data Visualizations")

if 'df' not in st.session_state:
    st.warning("⚠️ Please upload a CSV file from the Home page first.")
    st.stop()

df = st.session_state.df

# ----- Column Selection -----
selected_col = st.selectbox("Select a column to visualize", df.columns)

col_data = df[selected_col]
col_type = col_data.dtype

st.write(f"📌 Detected column type: **{col_type}**")

# ----- Visualizations -----
if pd.api.types.is_numeric_dtype(col_data):
    # Numeric Visualizations
    st.subheader("📉 Histogram")
    fig1, ax1 = plt.subplots()
    sns.histplot(col_data.dropna(), kde=True, ax=ax1, color='skyblue')
    ax1.set_title(f"Histogram of {selected_col}")
    st.pyplot(fig1) 

    st.subheader("📦 Boxplot")
    fig2, ax2 = plt.subplots()
    sns.boxplot(x=col_data.dropna(), ax=ax2, color='lightgreen')
    ax2.set_title(f"Boxplot of {selected_col}")
    st.pyplot(fig2)

elif pd.api.types.is_object_dtype(col_data) or pd.api.types.is_categorical_dtype(col_data):
    # Categorical Visualizations
    st.subheader("📊 Countplot (Top 20 Categories)")
    fig3, ax3 = plt.subplots()
    top_vals = col_data.value_counts().nlargest(20)
    sns.barplot(x=top_vals.values, y=top_vals.index, ax=ax3)
    ax3.set_title(f"Top 20 frequent values in {selected_col}")
    st.pyplot(fig3)

    st.write("🧾 Category Counts")
    st.dataframe(top_vals.to_frame(name="Count"))

else:
    st.info("ℹ️ This column type is not currently supported for visualization.")
