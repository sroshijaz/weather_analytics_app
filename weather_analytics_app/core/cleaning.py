import logging
import pandas as pd

logger = logging.getLogger(__name__)

NUMERIC_COLUMNS = [
    "Temperature (C)",
    "Humidity",
    "Wind Speed (km/h)",
    "Visibility (km)",
    "Pressure (millibars)",
]


class DataCleaner:
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.copy()
        cleaned.columns = [c.strip() for c in cleaned.columns]

        cleaned["Formatted Date"] = pd.to_datetime(
            cleaned["Formatted Date"], utc=True, errors="coerce"
        )
        cleaned = cleaned.dropna(subset=["Formatted Date"])

        if "Precip Type" in cleaned.columns:
            cleaned["Precip Type"] = (
                cleaned["Precip Type"].fillna("unknown").astype(str).str.strip()
            )
        if "Summary" in cleaned.columns:
            cleaned["Summary"] = cleaned["Summary"].fillna("Unknown").astype(str).str.strip()

        for col in NUMERIC_COLUMNS:
            if col in cleaned.columns:
                cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
                median_val = cleaned[col].median()
                cleaned[col] = cleaned[col].fillna(median_val)

        cleaned = cleaned.drop_duplicates().sort_values("Formatted Date").reset_index(drop=True)
        logger.info("Cleaned dataset shape: %s", cleaned.shape)
        return cleaned