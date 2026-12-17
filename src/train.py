"""Command-line entry point for model training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.training import train_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Train financial news sentiment models.")
    parser.add_argument(
        "--dataset",
        default=str(Path(__file__).resolve().parents[1] / "dataset" / "financial_news.csv"),
        help="Path to a labelled CSV with at least 5,000 unique usable headlines.",
    )
    parser.add_argument(
        "--numeric-label-map",
        choices=("canonical", "twitter-financial-news"),
        default=None,
        help=(
            "Numeric label encoding. The bundled financial_news.csv always uses "
            "twitter-financial-news; other datasets default to canonical."
        ),
    )
    args = parser.parse_args()
    result = train_models(args.dataset, numeric_label_map=args.numeric_label_map)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
