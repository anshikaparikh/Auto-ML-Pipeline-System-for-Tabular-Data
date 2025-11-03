import streamlit as st
from utils.eda import basic_eda

st.title("📊 EDA Report")

if 'df' in st.session_state:
    df=st.session_state.df
    report=basic_eda(df)
    st.subheader("✅ Summary Report")
    st.json(report)
else:
    st.warning("⚠️ Please upload a CSV file from the 'Upload & Preview' page.")