import argparse
import json
import logging
from pathlib import Path

from core import run_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Weather Analytics Pipeline")
    parser.add_argument(
        "--input",
        default="data/weatherHistory.csv",
        help="Path to input CSV file",
    )
    parser.add_argument(
        "--output-dir",
        default="reports",
        help="Directory to save generated reports",
    )
    parser.add_argument(
        "--z-threshold",
        type=float,
        default=3.0,
        help="Z-score threshold for temperature anomalies",
    )
    args = parser.parse_args()

    result = run_pipeline(args.input, z_threshold=args.z_threshold)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "summary.json").write_text(
        json.dumps(result["summary"], indent=2), encoding="utf-8"
    )
    result["seasonal"].to_csv(out_dir / "seasonal_breakdown.csv", index=False)
    result["anomalies"].to_csv(out_dir / "temperature_anomalies.csv", index=False)

    print("Reports saved to:", out_dir.resolve())
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()