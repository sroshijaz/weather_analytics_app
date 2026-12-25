from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CANDIDATES = [
    BASE_DIR / "data" / "weatherHistory.csv",
    BASE_DIR.parent / "data" / "weatherHistory.csv",
    Path("data/weatherHistory.csv"),
    Path("weather_analytics_app/data/weatherHistory.csv"),
]

csv_path = next((p for p in CANDIDATES if p.exists()), None)
if csv_path is not None:
    df = pd.read_csv(csv_path)
