import streamlit as st
from utils.upload import load_csv

st.title("📁 Upload & Preview")

uploaded_file=st.file_uploader("Upload your CSV file", type=["csv"])

if (uploaded_file):
    df=load_csv(uploaded_file)
    if df is not None:
        st.success("✅ File loaded successfully!")
        st.dataframe(df.head())
        st.session_state.df = df  # Save for other pages
    else:
        st.error("❌ Could not read the file. Check format or contents.")