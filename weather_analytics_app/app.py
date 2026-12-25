from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Weather Analytics Application", layout="wide")
st.title("Weather Analytics Application")

BASE_DIR = Path(__file__).resolve().parent
CANDIDATES = [
    BASE_DIR / "data" / "weatherHistory.csv",
    BASE_DIR.parent / "data" / "weatherHistory.csv",
    BASE_DIR.parent / "weather_analytics_app" / "data" / "weatherHistory.csv",
    Path("data/weatherHistory.csv"),
    Path("weather_analytics_app/data/weatherHistory.csv"),
    Path("weather_analytics_app/weather_analytics_app/data/weatherHistory.csv"),
]

csv_path = next((p for p in CANDIDATES if p.exists()), None)

uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

df = None
if csv_path is not None:
    df = pd.read_csv(csv_path)
    st.success(f"Dataset auto-loaded: {csv_path}")
elif uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("Dataset loaded from upload.")
else:
    st.error("Dataset nahi mila. data/weatherHistory.csv check karein ya CSV upload karein.")

if df is not None:
    st.write("Rows, Columns:", df.shape)
    st.dataframe(df.head(50), use_container_width=True)

    num_cols = df.select_dtypes(include="number").columns.tolist()
    if num_cols:
        selected = st.selectbox("Numeric column chart", num_cols)
        st.line_chart(df[selected].head(500))
