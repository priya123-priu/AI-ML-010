import unittest
import tempfile
from pathlib import Path

import pandas as pd

from src.data import (
    clean_text,
    detect_columns,
    normalize_label,
    prepare_prediction_data,
    prepare_training_data,
    prepare_training_data_with_diagnostics,
    resolve_numeric_label_map,
    write_preprocessing_artifacts,
)
from src.data import BUNDLED_DATASET
from src.training import train_models


class DataPreprocessingTests(unittest.TestCase):
    def test_clean_text_normalizes_case_punctuation_and_whitespace(self):
        self.assertEqual(clean_text("  BIG  Gains! #Stocks  "), "big gains stocks")

    def test_column_detection_ignores_header_case(self):
        frame = pd.DataFrame({"Headline": ["Prices rise"], "Sentiment": ["Positive"]})
        self.assertEqual(detect_columns(frame), ("Headline", "Sentiment"))

    def test_financial_corpus_labels_map_to_project_ids(self):
        expected = {0: 0, 1: 2, 2: 1}
        actual = {
            label: normalize_label(label, numeric_label_map="twitter-financial-news")
            for label in expected
        }
        self.assertEqual(actual, expected)

    def test_prepare_training_data_cleans_deduplicates_and_maps_labels(self):
        frame = pd.DataFrame({
            "text": [" Loss! ", " Flat market ", "Gain", "Loss!", None],
            "label": [0, 2, 1, 0, 1],
        })
        texts, labels, summary = prepare_training_data(
            frame, min_rows=1, numeric_label_map="twitter-financial-news"
        )
        self.assertEqual(texts.tolist(), ["loss", "flat market", "gain"])
        self.assertEqual(labels.tolist(), [0, 1, 2])
        self.assertEqual(summary["usable_rows"], 3)

    def test_project_mapping_is_the_default_for_direct_preprocessing(self):
        self.assertEqual([normalize_label(value) for value in (0, 1, 2)], [0, 2, 1])

    def test_bundled_dataset_mapping_is_enforced_for_training_callers(self):
        self.assertEqual(
            resolve_numeric_label_map(BUNDLED_DATASET), "twitter-financial-news"
        )
        with self.assertRaisesRegex(ValueError, "uses the twitter-financial-news"):
            resolve_numeric_label_map(BUNDLED_DATASET, "canonical")
        with self.assertRaisesRegex(ValueError, "uses the twitter-financial-news"):
            train_models(BUNDLED_DATASET, numeric_label_map="canonical")
        self.assertEqual(
            resolve_numeric_label_map("other_dataset.csv"), "canonical"
        )

    def test_invalid_labels_are_counted_and_retained_in_diagnostics(self):
        frame = pd.DataFrame(
            {
                "text": ["bearish item", "bullish item", "neutral item", "bad label"],
                "label": [0, 1, 2, "0A"],
            }
        )
        texts, labels, summary, invalid, conflicts = (
            prepare_training_data_with_diagnostics(frame, min_rows=1)
        )

        self.assertEqual(texts.tolist(), ["bearish item", "bullish item", "neutral item"])
        self.assertEqual(labels.tolist(), [0, 2, 1])
        self.assertEqual(summary["numeric_label_map"], "twitter-financial-news")
        self.assertEqual(summary["invalid_label_rows"], 1)
        self.assertEqual(summary["invalid_label_counts"], {"0A": 1})
        self.assertEqual(summary["invalid_source_rows"], [5])
        self.assertEqual(invalid.loc[0, "issue"], "invalid_label")
        self.assertEqual(invalid.loc[0, "source_row"], 5)
        self.assertTrue(conflicts.empty)

    def test_same_label_duplicates_collapse_and_conflicting_group_is_quarantined(self):
        frame = pd.DataFrame(
            {
                "text": [
                    "Repeat headline!",
                    "Repeat headline",
                    "Conflict headline!",
                    "Conflict headline",
                    "Negative unique",
                    "Positive unique",
                    "Neutral unique",
                ],
                "label": [2, 2, 0, 1, 0, 1, 2],
            }
        )
        texts, labels, summary, invalid, conflicts = (
            prepare_training_data_with_diagnostics(frame, min_rows=1)
        )

        self.assertEqual(texts.tolist(), [
            "repeat headline", "negative unique", "positive unique", "neutral unique"
        ])
        self.assertEqual(len(texts), texts.nunique())
        self.assertEqual(labels.tolist(), [1, 0, 2, 1])
        self.assertEqual(summary["normalized_duplicate_groups"], 2)
        self.assertEqual(summary["same_label_duplicate_rows_collapsed"], 1)
        self.assertEqual(summary["conflicting_duplicate_groups"], 1)
        self.assertEqual(summary["conflicting_duplicate_rows_quarantined"], 2)
        self.assertEqual(summary["conflicting_source_rows"], [4, 5])
        self.assertEqual(len(conflicts), 2)
        self.assertTrue(invalid.empty)

    def test_preprocessing_report_saves_separate_diagnostic_csvs(self):
        frame = pd.DataFrame(
            {
                "text": ["down", "up", "flat", "invalid", "Same item!", "Same item"],
                "label": [0, 1, 2, "0A", 0, 2],
            }
        )
        _, _, summary, invalid, conflicts = (
            prepare_training_data_with_diagnostics(frame, min_rows=1)
        )
        with tempfile.TemporaryDirectory() as directory:
            report_path = write_preprocessing_artifacts(
                summary, invalid, conflicts, directory
            )
            self.assertTrue(report_path.is_file())
            invalid_file = pd.read_csv(Path(directory) / "invalid_labels.csv")
            conflict_file = pd.read_csv(
                Path(directory) / "conflicting_duplicate_headlines.csv"
            )
            report = report_path.read_text(encoding="utf-8")

        self.assertEqual(len(invalid_file), 1)
        self.assertEqual(len(conflict_file), 2)
        self.assertIn("Invalid label rows: 1", report)
        self.assertIn("| Negative | 0 | 1 |", report)
        self.assertIn("1 group / 2 records excluded", report)

    def test_prediction_accepts_unseen_text_column(self):
        texts, column = prepare_prediction_data(pd.DataFrame({"headline": ["New market record!"]}))
        self.assertEqual(column, "headline")
        self.assertEqual(texts.tolist(), ["new market record"])

    def test_invalid_prediction_text_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no usable text"):
            prepare_prediction_data(pd.DataFrame({"headline": ["  ", None]}))


if __name__ == "__main__":
    unittest.main()
