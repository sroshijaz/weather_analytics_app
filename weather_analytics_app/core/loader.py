import logging
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "Formatted Date",
    "Summary",
    "Precip Type",
    "Temperature (C)",
    "Humidity",
    "Wind Speed (km/h)",
    "Visibility (km)",
    "Pressure (millibars)",
]


class DatasetLoader:
    def __init__(self, required_columns=None):
        self.required_columns = required_columns or REQUIRED_COLUMNS

    def load(self, source) -> pd.DataFrame:
        try:
            if isinstance(source, (str, Path)):
                path = Path(source)
                if not path.exists():
                    raise FileNotFoundError(f"File not found: {path}")
                if path.suffix.lower() != ".csv":
                    raise ValueError("Only .csv files are supported.")
                df = pd.read_csv(path)
            else:
                name = getattr(source, "name", "")
                if not name.lower().endswith(".csv"):
                    raise ValueError("Uploaded file must be a .csv file.")
                df = pd.read_csv(source)

            if df.empty:
                raise ValueError("Dataset is empty.")

            missing_cols = [c for c in self.required_columns if c not in df.columns]
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")

            logger.info("Loaded dataset with shape %s", df.shape)
            return df
        except Exception as exc:
            logger.exception("Failed to load dataset: %s", exc)
            raise