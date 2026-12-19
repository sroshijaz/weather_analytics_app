import logging
import pandas as pd

logger = logging.getLogger(__name__)


class FeatureEngineer:
    def add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        featured = df.copy()
        dt = pd.to_datetime(featured["Formatted Date"], utc=True, errors="coerce")

        featured["year"] = dt.dt.year
        featured["month"] = dt.dt.month
        featured["day"] = dt.dt.day
        featured["hour"] = dt.dt.hour
        featured["day_of_week"] = dt.dt.dayofweek
        featured["is_weekend"] = featured["day_of_week"].isin([5, 6]).astype(int)

        featured["season"] = featured["month"].map(self._map_season)

        if "Temperature (C)" in featured.columns:
            featured["temp_f"] = (featured["Temperature (C)"] * 9 / 5) + 32
            featured["temp_rolling_24h"] = (
                featured["Temperature (C)"].rolling(window=24, min_periods=1).mean()
            )
            featured["temp_diff_1h"] = featured["Temperature (C)"].diff().fillna(0.0)

        if "Humidity" in featured.columns and "Temperature (C)" in featured.columns:
            featured["humidity_temp_ratio"] = featured["Humidity"] / (
                featured["Temperature (C)"].abs() + 1.0
            )
            featured["discomfort_index"] = (
                0.81 * featured["Temperature (C)"]
                + 0.01 * featured["Humidity"] * (0.99 * featured["Temperature (C)"] - 14.3)
                + 46.3
            )

        logger.info("Feature engineering complete. Columns count: %d", featured.shape[1])
        return featured

    @staticmethod
    def _map_season(month: int) -> str:
        if month in (12, 1, 2):
            return "Winter"
        if month in (3, 4, 5):
            return "Spring"
        if month in (6, 7, 8):
            return "Summer"
        return "Autumn"