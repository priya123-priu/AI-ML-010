"""Preprocess the bundled dataset and write audit artifacts without training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data import (
    BUNDLED_DATASET,
    prepare_training_data_with_diagnostics,
    read_csv_with_encodings,
    resolve_numeric_label_map,
    write_preprocessing_artifacts,
)

REPORT_DIR = BUNDLED_DATASET.parents[1] / "reports"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit dataset labels and duplicates without fitting models."
    )
    parser.add_argument(
        "--dataset",
        default=str(BUNDLED_DATASET),
        help="Path to a labelled dataset CSV.",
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

    label_map = resolve_numeric_label_map(args.dataset, args.numeric_label_map)
    frame = read_csv_with_encodings(args.dataset)
    _, _, summary, invalid_records, conflicting_records = (
        prepare_training_data_with_diagnostics(
            frame, numeric_label_map=label_map
        )
    )
    report_path = write_preprocessing_artifacts(
        summary, invalid_records, conflicting_records, REPORT_DIR
    )
    print(json.dumps({"summary": summary, "report": str(report_path)}, indent=2))


if __name__ == "__main__":
    main()
