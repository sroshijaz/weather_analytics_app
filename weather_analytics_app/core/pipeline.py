import logging
import pandas as pd

from .analytics import WeatherAnalytics
from .cleaning import DataCleaner
from .features import FeatureEngineer
from .loader import DatasetLoader

logger = logging.getLogger(__name__)


class WeatherPipeline:
    def __init__(
        self,
        loader: DatasetLoader | None = None,
        cleaner: DataCleaner | None = None,
        feature_engineer: FeatureEngineer | None = None,
        analytics: WeatherAnalytics | None = None,
    ) -> None:
        self.loader = loader or DatasetLoader()
        self.cleaner = cleaner or DataCleaner()
        self.feature_engineer = feature_engineer or FeatureEngineer()
        self.analytics = analytics or WeatherAnalytics()

    def run(self, source, z_threshold: float = 3.0) -> dict:
        raw_df = self.loader.load(source)
        cleaned_df = self.cleaner.clean(raw_df)
        featured_df = self.feature_engineer.add_features(cleaned_df)

        summary = self.analytics.compute_summary(featured_df)
        seasonal_df = self.analytics.seasonal_breakdown(featured_df)
        anomalies_df = self.analytics.detect_temperature_anomalies(
            featured_df, z_threshold=z_threshold
        )

        logger.info("Pipeline completed successfully.")
        return {
            "data": featured_df,
            "summary": summary,
            "seasonal": seasonal_df,
            "anomalies": anomalies_df,
        }


def run_pipeline(source, z_threshold: float = 3.0) -> dict:
    return WeatherPipeline().run(source, z_threshold=z_threshold)