

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3

st.set_page_config(
    page_title="Automobile Sales Analysis",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Automobile Sales and Price Analysis")
st.write("Interactive Data Analysis Dashboard")

# Load dataset
import os
import pandas as pd
import streamlit as st

DATA_PATH = os.path.join(
    os.path.dirname(__file__),
    "automobile_cleaned (1).csv"
)

if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)
else:
    st.error("automobile_cleaned (1).csv not found!")
    st.stop()
# Sidebar
st.sidebar.header("Filters")

# Dataset preview
st.subheader("Dataset Overview")
st.dataframe(df.head(20), use_container_width=True)

# Summary metrics
col1, col2, col3 = st.columns(3)

col1.metric("Total Vehicles", len(df))

if "selling_price" in df.columns:
    col2.metric(
        "Average Price",
        f"₹{df['selling_price'].mean():,.0f}"
    )

    col3.metric(
        "Maximum Price",
        f"₹{df['selling_price'].max():,.0f}"
    )

# Dataset information
st.subheader("Dataset Information")

st.write(df.describe(include="all"))

# Missing values
st.subheader("Missing Values")
st.dataframe(df.isnull().sum().reset_index())

# Correlation heatmap
st.subheader("Correlation Heatmap")

numeric_df = df.select_dtypes(include="number")

if not numeric_df.empty:
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        ax=ax
    )
    st.pyplot(fig)

st.success("Dashboard loaded successfully!")
