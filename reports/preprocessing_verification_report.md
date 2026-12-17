# Preprocessing Verification Report

## Status by requirement

| Requirement | Status | Verification |
|---|---|---|
| Enforce the selected numeric label mapping | PASS | `twitter-financial-news` |
| Map source labels into Negative=0, Neutral=1, Positive=2 | PASS | Mapping is recorded below and applied before splitting. |
| Exclude invalid labels without guessing | PASS | Invalid rows are excluded and written to `invalid_labels.csv`. |
| Report invalid values and source row numbers | PASS | Invalid label rows: 1; source rows: [9]. |
| Detect normalized duplicate headlines | PASS | 20 repeated normalized headline groups detected. |
| Keep same-label duplicates once | PASS | 20 duplicate rows collapsed after review of group labels. |
| Quarantine conflicting-label groups | PASS | 1 group / 2 records excluded and saved to `conflicting_duplicate_headlines.csv`; rows: [799, 1393]. |
| Report post-preprocessing class distribution | PASS | Distribution is shown below. |
| Preserve TF-IDF inside model pipelines | PASS | Training pipeline definitions remain unchanged; TF-IDF is still a pipeline step. |
| Stratify split with no exact normalized duplicate crossing | PASS | Splitting remains stratified; all identical normalized text is deduplicated or quarantined before a split. |
| Record mapping and preprocessing counts | PASS | Mapping and counts are included in this report. |
| Keep preprocessing separate from model fitting | PASS | This preprocessing phase does not fit models; training, if requested, starts only afterward. |

## Dataset and selected mapping

- Input rows: 9543
- Text column: `text`
- Label column: `label`
- Selected numeric label mapping: `twitter-financial-news`
- Source mapping: 0 → Negative (project ID 0), 1 → Positive (project ID 2), 2 → Neutral (project ID 1)
- Missing/blank source headline rows: 0
- Headlines emptied by text cleaning: 1
- Source rows with unusable headlines: [3953]
- Missing label rows: 0
- Invalid non-empty label rows: 1
- Usable rows after exclusions and deduplication: 9519

## Invalid label counts

| Raw invalid label | Count |
|---|---:|
| `0A` | 1 |

Source rows with invalid labels: [9]

Invalid and missing-label records are preserved in `invalid_labels.csv`. Invalid label meanings were not inferred.

## Normalized duplicate handling

- Repeated normalized headline groups found: 20
- Same-label duplicate rows collapsed: 20
- Conflicting-label groups quarantined: 1
- Records in conflicting groups quarantined: 2
- Quarantined source rows: [799, 1393]

Conflicting records are preserved in `conflicting_duplicate_headlines.csv`. None of their labels were selected for training.

## Class distribution after preprocessing

| Project sentiment | Project ID | Records |
|---|---:|---:|
| Negative | 0 | 1439 |
| Neutral | 1 | 6158 |
| Positive | 2 | 1922 |

## Training safeguards

- Preprocessing and exact normalized-text duplicate handling occur before splitting.
- Existing stratified train/test split configuration is retained.
- TF-IDF remains inside each model pipeline and is fitted only within the training partition/fold.
- This preprocessing phase does not train models or write model/evaluation artifacts.
