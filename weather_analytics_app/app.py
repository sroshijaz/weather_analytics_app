from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from core.model import WeatherModelTrainer

st.set_page_config(page_title="Weather Analytics App", layout="wide")
st.title("Weather Analytics Application")

# 1. Default dataset ya CSV upload (F2)
uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])
default_path = Path("data/weatherHistory.csv")

if uploaded is not None:
    df = pd.read_csv(uploaded)
elif default_path.exists():
    df = pd.read_csv(default_path)
else:
    st.error("Dataset nahi mila. data/weatherHistory.csv check karein ya CSV upload karein.")
    st.stop()

# Simple cleaning (UI-level prep before filtering)
df = df.drop_duplicates().copy()
if "Precip Type" in df.columns:
    df["Precip Type"] = df["Precip Type"].fillna("none")

# 2. Interactive controls (F4)
if "Precip Type" in df.columns:
    precip_options = sorted(df["Precip Type"].astype(str).unique().tolist())
    selected_precip = st.sidebar.multiselect("Precipitation Type", precip_options, default=precip_options)
    if selected_precip:
        df = df[df["Precip Type"].astype(str).isin(selected_precip)]

show_table = st.sidebar.checkbox("Show preview table", value=False)
max_rows = min(20000, len(df))
default_rows = min(5000, len(df)) if len(df) >= 1000 else len(df)
if len(df) > 1000:
    rows_limit = st.sidebar.slider("Rows to use", 1000, max_rows, default_rows, 1000)
    df = df.head(rows_limit).copy()

if df.empty:
    st.warning("Selected filters ke mutabiq koi row nahi bachi.")
    st.stop()

st.write(f"Rows: {len(df):,} | Columns: {len(df.columns)}")
if show_table:
    st.dataframe(df.head(50), use_container_width=True)

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
temp_col = "Temperature (C)" if "Temperature (C)" in df.columns else (numeric_cols[0] if numeric_cols else None)
humidity_col = "Humidity" if "Humidity" in df.columns else (numeric_cols[1] if len(numeric_cols) > 1 else temp_col)

# 3. 4 Matplotlib chart types (F3)
col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots()
    if temp_col:
        ax.plot(df[temp_col].to_numpy(), label=temp_col)
        ax.set_ylabel(temp_col)
    ax.set_title("Temperature Trend")
    ax.set_xlabel("Row Index")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    fig, ax = plt.subplots()
    if temp_col and humidity_col:
        ax.scatter(df[temp_col], df[humidity_col], s=8, alpha=0.5, label="Records")
        ax.set_xlabel(temp_col)
        ax.set_ylabel(humidity_col)
    ax.set_title("Temperature vs Humidity")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

with col2:
    fig, ax = plt.subplots()
    if humidity_col:
        ax.hist(df[humidity_col].dropna(), bins=20, label=humidity_col)
        ax.set_xlabel(humidity_col)
    ax.set_title("Humidity Distribution")
    ax.set_ylabel("Count")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    fig, ax = plt.subplots()
    if "Precip Type" in df.columns:
        counts = df["Precip Type"].astype(str).value_counts().head(5)
        ax.bar(counts.index, counts.values, label="Precip Type")
        ax.set_xlabel("Precip Type")
    else:
        counts = df.iloc[:, 0].astype(str).value_counts().head(5)
        ax.bar(counts.index, counts.values, label="Top Categories")
        ax.set_xlabel("Category")
    ax.set_title("Top Category Counts")
    ax.set_ylabel("Count")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

# 4. Backend ML model (F5)
task_type = st.selectbox("Model Task", ["regression", "classification"])
target_col = "Temperature (C)" if task_type == "regression" else "Precip Type"

if st.button("Train Model"):
    try:
        trainer = WeatherModelTrainer(target_column=target_col, task_type=task_type)
        result = trainer.train_and_evaluate(df)
        st.success("Model trained successfully.")
        st.write("Metrics:", result.metrics)
        st.write("Sample predictions:", result.sample_predictions)
    except Exception as exc:
        st.error(f"Model error: {exc}")

# 5. Download button (F6)
st.download_button(
    label="Download Cleaned CSV",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="cleaned_weather.csv",
    mime="text/csv",
)