import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class WeatherAnalytics:
    def compute_summary(self, df: pd.DataFrame) -> dict:
        summary = {
            "total_records": int(len(df)),
            "date_range": {
                "start": str(df["Formatted Date"].min()),
                "end": str(df["Formatted Date"].max()),
            },
            "mean_temp_c": float(df["Temperature (C)"].mean()),
            "min_temp_c": float(df["Temperature (C)"].min()),
            "max_temp_c": float(df["Temperature (C)"].max()),
            "mean_humidity": float(df["Humidity"].mean()),
            "mean_wind_speed_kmh": float(df["Wind Speed (km/h)"].mean()),
            "mean_pressure_hpa": float(df["Pressure (millibars)"].mean()),
        }
        logger.info("Computed weather summary with %d records", summary["total_records"])
        return summary

    def seasonal_breakdown(self, df: pd.DataFrame) -> pd.DataFrame:
        if "season" not in df.columns:
            return pd.DataFrame()
        grouped = (
            df.groupby("season", observed=False)
            .agg(
                records=("Temperature (C)", "count"),
                avg_temp_c=("Temperature (C)", "mean"),
                avg_humidity=("Humidity", "mean"),
                avg_wind_kmh=("Wind Speed (km/h)", "mean"),
            )
            .reset_index()
        )
        return grouped

    def detect_temperature_anomalies(self, df: pd.DataFrame, z_threshold: float = 3.0) -> pd.DataFrame:
        temps = df["Temperature (C)"]
        std = temps.std()
        if std == 0 or np.isnan(std):
            return df.iloc[0:0].copy()
        z_scores = (temps - temps.mean()) / std
        anomalies = df[z_scores.abs() >= z_threshold].copy()
        anomalies["z_score"] = z_scores.loc[anomalies.index]
        return anomalies