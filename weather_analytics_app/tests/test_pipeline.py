import tempfile
import unittest
from pathlib import Path

import pandas as pd

from core import run_pipeline


class WeatherPipelineTests(unittest.TestCase):
    def test_pipeline_with_sample_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "sample.csv"
            df = pd.DataFrame(
                {
                    "Formatted Date": [
                        "2020-01-01 00:00:00.000 +0000",
                        "2020-04-01 00:00:00.000 +0000",
                        "2020-07-01 00:00:00.000 +0000",
                        "2020-10-01 00:00:00.000 +0000",
                        "2020-10-01 01:00:00.000 +0000",
                    ],
                    "Summary": ["Clear"] * 5,
                    "Precip Type": ["rain"] * 5,
                    "Temperature (C)": [2.0, 18.0, 32.0, 15.0, 95.0],
                    "Humidity": [0.7, 0.6, 0.5, 0.65, 0.4],
                    "Wind Speed (km/h)": [10.0, 12.0, 8.0, 14.0, 20.0],
                    "Visibility (km)": [10.0] * 5,
                    "Pressure (millibars)": [1012.0] * 5,
                }
            )
            df.to_csv(csv_path, index=False)

            result = run_pipeline(str(csv_path), z_threshold=1.5)

            self.assertEqual(result["summary"]["total_records"], 5)
            self.assertIn("season", result["data"].columns)
            self.assertFalse(result["seasonal"].empty)
            self.assertGreaterEqual(len(result["anomalies"]), 1)


if __name__ == "__main__":
    unittest.main()