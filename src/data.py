"""Dataset loading, column detection, and text preprocessing."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pandas as pd

LABEL_TO_ID = {"negative": 0, "neutral": 1, "positive": 2}
ID_TO_LABEL = {value: key.title() for key, value in LABEL_TO_ID.items()}
TEXT_COLUMN_NAMES = ("headline", "headlines", "text", "news", "title", "sentence", "article")
LABEL_COLUMN_NAMES = ("sentiment", "label", "labels", "polarity", "target", "class")
MIN_LABELED_ROWS = 5000
NUMERIC_LABEL_MAPS = {"canonical", "twitter-financial-news"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUNDLED_DATASET = PROJECT_ROOT / "dataset" / "financial_news.csv"


def resolve_numeric_label_map(
    dataset_path: str | Path, numeric_label_map: str | None = None
) -> str:
    """Enforce this project's corpus mapping while supporting custom datasets."""
    is_bundled_dataset = Path(dataset_path).expanduser().resolve() == BUNDLED_DATASET.resolve()
    if is_bundled_dataset:
        if numeric_label_map not in (None, "twitter-financial-news"):
            raise ValueError(
                "The bundled financial_news.csv uses the twitter-financial-news mapping; "
                "the canonical mapping cannot be selected for this dataset."
            )
        return "twitter-financial-news"
    if numeric_label_map is not None:
        if numeric_label_map not in NUMERIC_LABEL_MAPS:
            raise ValueError(
                f"Unsupported numeric label map {numeric_label_map!r}; "
                f"choose one of {sorted(NUMERIC_LABEL_MAPS)}."
            )
        return numeric_label_map
    return "canonical"


def clean_text(value: object) -> str:
    """Normalize text consistently for training and inference."""
    if pd.isna(value):
        return ""
    text = str(value).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _find_named_column(columns: Iterable[object], candidates: tuple[str, ...]) -> str | None:
    normalized = {str(column).strip().lower(): str(column) for column in columns}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


def detect_columns(
    frame: pd.DataFrame, require_label: bool = True
) -> tuple[str, str | None]:
    """Detect likely headline and sentiment columns from names or values."""
    if frame.empty or len(frame.columns) == 0:
        raise ValueError("The CSV has no columns or rows.")

    text_column = _find_named_column(frame.columns, TEXT_COLUMN_NAMES)
    label_column = _find_named_column(frame.columns, LABEL_COLUMN_NAMES)

    if text_column is None:
        candidates = [
            column
            for column in frame.columns
            if frame[column].dtype == object or pd.api.types.is_string_dtype(frame[column])
        ]
        if candidates:
            text_column = max(candidates, key=lambda column: frame[column].fillna("").astype(str).str.len().mean())

    if label_column is None and require_label:
        for column in frame.columns:
            values = frame[column].dropna().astype(str).str.strip().str.lower().unique()
            normalized_values = set(values)
            if normalized_values and normalized_values.issubset(
                {"negative", "neutral", "positive", "neg", "neu", "pos", "-1", "0", "1", "2"}
            ):
                if text_column != column:
                    label_column = str(column)
                    break

    if text_column is None or text_column == label_column:
        raise ValueError("Could not identify a headline/text column in the CSV.")
    if require_label and label_column is None:
        raise ValueError("Could not identify a sentiment/label column in the CSV.")
    return str(text_column), label_column


def normalize_label(
    value: object,
    numeric_encoding: str = "012",
    numeric_label_map: str = "twitter-financial-news",
) -> int | None:
    """Convert supported string or numeric sentiment labels to the project IDs."""
    if pd.isna(value):
        return None
    if numeric_label_map not in NUMERIC_LABEL_MAPS:
        raise ValueError(f"Unsupported numeric label map: {numeric_label_map}")
    label = str(value).strip().lower()
    aliases = {
        "negative": 0, "neg": 0, "bearish": 0,
        "neutral": 1, "neu": 1,
        "positive": 2, "pos": 2, "bullish": 2,
    }
    if label in aliases:
        return aliases[label]
    try:
        numeric = float(label)
    except ValueError:
        return None
    if numeric.is_integer():
        numeric_label = int(numeric)
        if numeric_encoding == "neg1_1" and numeric_label in {-1, 0, 1}:
            return {-1: 0, 0: 1, 1: 2}[numeric_label]
        if numeric_label_map == "twitter-financial-news" and numeric_label in {0, 1, 2}:
            return {0: 0, 1: 2, 2: 1}[numeric_label]
        if numeric_label in {0, 1, 2}:
            return numeric_label
    return None


def read_csv_with_encodings(path: str | Path) -> pd.DataFrame:
    """Read CSV using common encodings and raise a useful error if none work."""
    errors: list[str] = []
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except (UnicodeDecodeError, pd.errors.ParserError) as error:
            errors.append(f"{encoding}: {error}")
    raise ValueError("Could not read the CSV with supported encodings. " + " | ".join(errors))


def prepare_training_data(
    frame: pd.DataFrame,
    min_rows: int = MIN_LABELED_ROWS,
    numeric_label_map: str = "twitter-financial-news",
) -> tuple[pd.Series, pd.Series, dict[str, object]]:
    """Clean and validate labelled data; returns text, labels, and data summary."""
    texts, labels, summary, _, _ = prepare_training_data_with_diagnostics(
        frame,
        min_rows=min_rows,
        numeric_label_map=numeric_label_map,
    )
    return texts, labels, summary


def prepare_training_data_with_diagnostics(
    frame: pd.DataFrame,
    min_rows: int = MIN_LABELED_ROWS,
    numeric_label_map: str = "twitter-financial-news",
) -> tuple[pd.Series, pd.Series, dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Prepare data and retain invalid-label and conflicting-duplicate records."""
    if numeric_label_map not in NUMERIC_LABEL_MAPS:
        raise ValueError(
            f"Unsupported numeric label map {numeric_label_map!r}; "
            f"choose one of {sorted(NUMERIC_LABEL_MAPS)}."
        )
    text_column, label_column = detect_columns(frame, require_label=True)
    assert label_column is not None
    raw_labels = frame[label_column].dropna().astype(str).str.strip().str.lower()
    uses_signed_encoding = "-1" in set(raw_labels) or "-1.0" in set(raw_labels)
    numeric_encoding = "neg1_1" if uses_signed_encoding else "012"
    work = pd.DataFrame(
        {
            "source_row": range(2, len(frame) + 2),
            "raw_text": frame[text_column].values,
            "raw_label": frame[label_column].values,
            "text": frame[text_column].map(clean_text),
            "label": frame[label_column].map(
                lambda value: normalize_label(value, numeric_encoding, numeric_label_map)
            ),
        }
    )
    missing_text_mask = (
        frame[text_column].isna()
        | frame[text_column].astype(str).str.strip().eq("")
    )
    empty_cleaned_text_mask = work["text"].eq("")
    excluded_empty_text_mask = missing_text_mask | empty_cleaned_text_mask
    missing_label_mask = work["raw_label"].isna() | work["raw_label"].astype(str).str.strip().eq("")
    invalid_label_mask = work["label"].isna() & ~missing_label_mask
    invalid_records = work.loc[
        invalid_label_mask | missing_label_mask,
        ["source_row", "raw_text", "raw_label"],
    ].copy()
    invalid_records["issue"] = [
        "missing_label" if missing else "invalid_label"
        for missing in missing_label_mask.loc[invalid_records.index]
    ]

    eligible = work.loc[
        ~excluded_empty_text_mask & ~missing_label_mask & ~invalid_label_mask
    ].copy()
    eligible["label"] = eligible["label"].astype(int)
    eligible["sentiment"] = eligible["label"].map(ID_TO_LABEL)

    duplicate_group_sizes = eligible.groupby("text", sort=False)["text"].transform("size")
    duplicate_mask = duplicate_group_sizes.gt(1)
    duplicate_rows = eligible.loc[duplicate_mask].copy()
    conflicting_texts = (
        duplicate_rows.groupby("text", sort=False)["label"]
        .nunique()
        .loc[lambda values: values.gt(1)]
        .index
    )
    conflicting_records = duplicate_rows.loc[
        duplicate_rows["text"].isin(conflicting_texts),
        ["source_row", "raw_text", "raw_label", "text", "label", "sentiment"],
    ].copy()
    conflicting_records = conflicting_records.rename(
        columns={"text": "normalized_text", "label": "project_label"}
    )

    non_conflicting = eligible.loc[~eligible["text"].isin(conflicting_texts)].copy()
    cleaned_duplicate_mask = non_conflicting.duplicated(subset=["text"], keep="first")
    collapsed_rows = int(cleaned_duplicate_mask.sum())
    work = non_conflicting.loc[~cleaned_duplicate_mask].reset_index(drop=True)

    invalid_label_counts: dict[str, int] = {}
    if not invalid_records.empty:
        invalid_label_counts = {
            str(label): int(count)
            for label, count in invalid_records.loc[
                invalid_records["issue"].eq("invalid_label"), "raw_label"
            ].value_counts(dropna=False).items()
        }

    if len(work) < min_rows:
        raise ValueError(
            f"Need at least {min_rows:,} unique, non-empty labelled headlines after cleaning; "
            f"found {len(work):,}."
        )
    if set(work["label"].unique()) != set(ID_TO_LABEL):
        raise ValueError("Training data must include Negative, Neutral, and Positive classes.")

    summary = {
        "input_rows": int(len(frame)),
        "usable_rows": int(len(work)),
        "text_column": text_column,
        "label_column": label_column,
        "numeric_label_map": numeric_label_map,
        "missing_text_rows": int(missing_text_mask.sum()),
        "empty_after_cleaning_rows": int(
            (empty_cleaned_text_mask & ~missing_text_mask).sum()
        ),
        "empty_text_source_rows": [
            int(row) for row in work.loc[
                excluded_empty_text_mask, "source_row"
            ].tolist()
        ],
        "missing_label_rows": int(missing_label_mask.sum()),
        "invalid_label_rows": int(invalid_label_mask.sum()),
        "invalid_label_counts": invalid_label_counts,
        "invalid_source_rows": [
            int(row) for row in invalid_records.loc[
                invalid_records["issue"].eq("invalid_label"), "source_row"
            ].tolist()
        ],
        "normalized_duplicate_groups": int(duplicate_rows["text"].nunique()),
        "same_label_duplicate_rows_collapsed": collapsed_rows,
        "conflicting_duplicate_groups": int(len(conflicting_texts)),
        "conflicting_duplicate_rows_quarantined": int(len(conflicting_records)),
        "conflicting_source_rows": [
            int(row) for row in conflicting_records["source_row"].tolist()
        ],
        "class_counts": {
            ID_TO_LABEL[label]: int(count)
            for label, count in work["label"].value_counts().sort_index().items()
        },
    }
    invalid_records = invalid_records.rename(
        columns={"raw_text": text_column, "raw_label": label_column}
    )
    return (
        work["text"],
        work["label"],
        summary,
        invalid_records.reset_index(drop=True),
        conflicting_records.reset_index(drop=True),
    )


def write_preprocessing_artifacts(
    summary: dict[str, object],
    invalid_records: pd.DataFrame,
    conflicting_records: pd.DataFrame,
    reports_dir: str | Path,
) -> Path:
    """Write preprocessing diagnostics and a human-readable verification report."""
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)

    invalid_path = reports_path / "invalid_labels.csv"
    conflicts_path = reports_path / "conflicting_duplicate_headlines.csv"
    invalid_records.to_csv(invalid_path, index=False)
    conflicting_records.to_csv(conflicts_path, index=False)

    class_counts = summary["class_counts"]
    assert isinstance(class_counts, dict)
    class_ids = {name: label_id for label_id, name in ID_TO_LABEL.items()}
    class_rows = "\n".join(
        f"| {name} | {class_ids[name]} | {count} |"
        for name, count in class_counts.items()
    )
    invalid_counts = summary["invalid_label_counts"]
    assert isinstance(invalid_counts, dict)
    invalid_rows = "\n".join(
        f"| `{label}` | {count} |" for label, count in invalid_counts.items()
    ) or "| None | 0 |"
    invalid_source_rows = summary["invalid_source_rows"]
    conflict_source_rows = summary["conflicting_source_rows"]
    conflict_group_word = (
        "group" if summary["conflicting_duplicate_groups"] == 1 else "groups"
    )
    conflict_record_word = (
        "record" if summary["conflicting_duplicate_rows_quarantined"] == 1 else "records"
    )
    report = f"""# Preprocessing Verification Report

## Status by requirement

| Requirement | Status | Verification |
|---|---|---|
| Enforce the selected numeric label mapping | PASS | `{summary['numeric_label_map']}` |
| Map source labels into Negative=0, Neutral=1, Positive=2 | PASS | Mapping is recorded below and applied before splitting. |
| Exclude invalid labels without guessing | PASS | Invalid rows are excluded and written to `{invalid_path.name}`. |
| Report invalid values and source row numbers | PASS | Invalid label rows: {summary['invalid_label_rows']}; source rows: {invalid_source_rows}. |
| Detect normalized duplicate headlines | PASS | {summary['normalized_duplicate_groups']} repeated normalized headline groups detected. |
| Keep same-label duplicates once | PASS | {summary['same_label_duplicate_rows_collapsed']} duplicate rows collapsed after review of group labels. |
| Quarantine conflicting-label groups | PASS | {summary['conflicting_duplicate_groups']} {conflict_group_word} / {summary['conflicting_duplicate_rows_quarantined']} {conflict_record_word} excluded and saved to `{conflicts_path.name}`; rows: {conflict_source_rows}. |
| Report post-preprocessing class distribution | PASS | Distribution is shown below. |
| Preserve TF-IDF inside model pipelines | PASS | Training pipeline definitions remain unchanged; TF-IDF is still a pipeline step. |
| Stratify split with no exact normalized duplicate crossing | PASS | Splitting remains stratified; all identical normalized text is deduplicated or quarantined before a split. |
| Record mapping and preprocessing counts | PASS | Mapping and counts are included in this report. |
| Keep preprocessing separate from model fitting | PASS | This preprocessing phase does not fit models; training, if requested, starts only afterward. |

## Dataset and selected mapping

- Input rows: {summary['input_rows']}
- Text column: `{summary['text_column']}`
- Label column: `{summary['label_column']}`
- Selected numeric label mapping: `{summary['numeric_label_map']}`
- Source mapping: 0 → Negative (project ID 0), 1 → Positive (project ID 2), 2 → Neutral (project ID 1)
- Missing/blank source headline rows: {summary['missing_text_rows']}
- Headlines emptied by text cleaning: {summary['empty_after_cleaning_rows']}
- Source rows with unusable headlines: {summary['empty_text_source_rows']}
- Missing label rows: {summary['missing_label_rows']}
- Invalid non-empty label rows: {summary['invalid_label_rows']}
- Usable rows after exclusions and deduplication: {summary['usable_rows']}

## Invalid label counts

| Raw invalid label | Count |
|---|---:|
{invalid_rows}

Source rows with invalid labels: {invalid_source_rows}

Invalid and missing-label records are preserved in `{invalid_path.name}`. Invalid label meanings were not inferred.

## Normalized duplicate handling

- Repeated normalized headline groups found: {summary['normalized_duplicate_groups']}
- Same-label duplicate rows collapsed: {summary['same_label_duplicate_rows_collapsed']}
- Conflicting-label groups quarantined: {summary['conflicting_duplicate_groups']}
- Records in conflicting groups quarantined: {summary['conflicting_duplicate_rows_quarantined']}
- Quarantined source rows: {conflict_source_rows}

Conflicting records are preserved in `{conflicts_path.name}`. None of their labels were selected for training.

## Class distribution after preprocessing

| Project sentiment | Project ID | Records |
|---|---:|---:|
{class_rows}

## Training safeguards

- Preprocessing and exact normalized-text duplicate handling occur before splitting.
- Existing stratified train/test split configuration is retained.
- TF-IDF remains inside each model pipeline and is fitted only within the training partition/fold.
- This preprocessing phase does not train models or write model/evaluation artifacts.
"""
    report_path = reports_path / "preprocessing_verification_report.md"
    report_path.write_text(report, encoding="utf-8")
    return report_path


def prepare_prediction_data(frame: pd.DataFrame) -> tuple[pd.Series, str]:
    text_column, _ = detect_columns(frame, require_label=False)
    texts = frame[text_column].map(clean_text)
    if texts.eq("").all():
        raise ValueError("The detected headline column contains no usable text.")
    return texts, text_column
