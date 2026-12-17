# Label Mapping and Preprocessing Audit

**Scope:** Read-only review of the existing dataset documentation, upstream dataset card, label/preprocessing code, training CLI and workflow, prediction/inference code, Flask presentation, existing dataset inspection report, and saved evaluation summary.

**Restrictions observed:** No dataset or existing code was modified. No model training was run.

## Status summary

| # | Check | Status | Summary |
|---:|---|---|---|
| 1 | Dataset documentation and source information | **NEEDS ATTENTION** | Local documentation identifies the source and mapping. The upstream dataset card confirms the label semantics, but the currently available upstream split counts differ from the checked-in CSV; pinning the exact source revision would improve reproducibility. |
| 2 | Meanings of source labels 0, 1 and 2 | **PASS** | Upstream source defines 0=Bearish, 1=Bullish, 2=Neutral. |
| 3 | Mapping to project sentiment IDs | **PASS for CLI; NEEDS ATTENTION for programmatic defaults** | CLI default maps source 0→Negative 0, 1→Positive 2, 2→Neutral 1. Reusable function defaults instead use canonical identity mapping. |
| 4 | Consistency among mapping definitions and saved artifacts | **NEEDS ATTENTION** | Canonical IDs and the corpus-specific conversion are individually defined. Calling the library entry point without the CLI can use the wrong mapping. Existing metrics do not record the mapping/configuration used when they were produced. |
| 5 | Flask, prediction and class-order consistency | **PASS** | Inference maps estimator class IDs through `ID_TO_LABEL`; metrics and confusion matrices use IDs 0, 1, 2 in Negative, Neutral, Positive order; dashboard sentiment names match. |
| 6 | Handling of invalid label `0A` | **NEEDS ATTENTION** | It is rejected by normalization and excluded from training, but it is silently dropped rather than explicitly counted or reported. |
| 7 | Normalized duplicate headline handling | **FAIL** | Exact cleaned-text duplicates are collapsed, but conflicting labels are resolved by input order. One actual duplicate group has different source labels. |
| 8 | Class imbalance | **NEEDS ATTENTION** | The usable corpus is substantially Neutral-heavy; stratification and macro-F1 evaluation are present, but no class weights or other training-only imbalance strategy is configured. |
| 9 | Train/test leakage risk | **NEEDS ATTENTION** | TF-IDF is pipeline-fitted within training/CV folds, and identical cleaned texts are deduplicated before splitting. However, the random split does not group near-duplicate stories, entities, or time periods. |
| 10 | Recommended preprocessing | **NEEDS ATTENTION** | Keep the current deterministic cleaning and pipeline placement, but resolve conflicting duplicate labels, make invalid-row handling explicit, and use one enforced mapping configuration for every training entry point. |

## 1. Dataset documentation and source

The local [README](../README.md) and [dataset README](../dataset/README.md) identify `dataset/financial_news.csv` as the MIT-licensed *Twitter Financial News Sentiment* corpus and describe its source labels. The upstream [Hugging Face dataset card](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) independently states:

```text
LABEL_0 = Bearish
LABEL_1 = Bullish
LABEL_2 = Neutral
```

The card currently reports 9,938 training instances and 2,486 validation instances. The checked-in `financial_news.csv` has 9,543 parsed rows. The local documentation describes the file as the downloaded training CSV, but does not pin a dataset revision/commit or checksum. That count discrepancy does not invalidate the label definitions, but it means the exact source snapshot and completeness of this CSV cannot be established from the local metadata alone.

The existing [dataset inspection report](./dataset_inspection_report.md) records 9,543 rows, raw counts, one `0A` value, and duplicate checks. No inspection or training operation was performed again for this audit.

## 2. Source label meanings and project IDs

The source labels are **not** already in the project's canonical ID order:

| Source label | Source meaning | Project class name | Project ID |
|---:|---|---|---:|
| 0 | Bearish | Negative | 0 |
| 1 | Bullish | Positive | 2 |
| 2 | Neutral | Neutral | 1 |

This conversion matches the stated project convention `Negative=0`, `Neutral=1`, `Positive=2`. It is implemented in `normalize_label` in [src/data.py](../src/data.py), selected by the default option in [src/train.py](../src/train.py), and described in both local READMEs.

The source dataset card, not an inference from the observed counts or headline wording, is the evidence for the source label meanings.

## 3. Mapping consistency across code paths

### CLI path: PASS

The CLI option in [src/train.py](../src/train.py) offers `canonical` and `twitter-financial-news`, and defaults to `twitter-financial-news`. The CLI passes that selected value explicitly to `train_models`. For this bundled corpus, the default CLI path applies the correct source conversion.

### Reusable function defaults: NEEDS ATTENTION

The following lower-level defaults use `canonical`:

- `normalize_label(..., numeric_label_map="canonical")` in [src/data.py](../src/data.py)
- `prepare_training_data(..., numeric_label_map="canonical")` in [src/data.py](../src/data.py)
- `train_models(..., numeric_label_map="canonical")` in [src/training.py](../src/training.py)

Consequently, a caller that invokes `train_models("dataset/financial_news.csv")` directly, or calls `prepare_training_data` without specifying the corpus mapping, assigns source label 1 to Neutral and source label 2 to Positive—the wrong meanings for this dataset. The CLI avoids this only because it supplies its distinct default explicitly.

`LABEL_TO_ID` / `ID_TO_LABEL` in `data.py` define the canonical project order. The Twitter-specific branch converts the source numbers to that order. This two-stage approach is reasonable, but relying on entry-point-specific defaults is error-prone.

### Existing model/report provenance: NEEDS ATTENTION

The saved metrics contain class names/counts but do not record `numeric_label_map`, the dataset revision, or a dataset checksum. Their class semantics therefore cannot be proven from the metrics JSON alone. The values previously inspected appear compatible with the Twitter conversion, but this audit did not retrain or independently reproduce those artifacts.

## 4. Inference and UI class order

**PASS.** `src/predict.py` imports `ID_TO_LABEL` and converts the estimator's numeric prediction/probability class IDs through that mapping. The output probability fields are keyed as Negative=0, Neutral=1, Positive=2.

`src/training.py` sets `CLASS_IDS` to `[0, 1, 2]` and uses `ID_TO_LABEL` for confusion matrix axis labels and ROC-AUC binarization. The current dashboard in `app.py` counts the string labels `Positive`, `Negative`, and `Neutral`; the template's sentiment badge classes use the same names. The dashboard's confusion-matrix labels are ordered Negative, Neutral, Positive, matching IDs `[0, 1, 2]`.

This is consistent provided that training used the correct source mapping. Inference cannot determine or correct a model trained with an incorrect mapping.

## 5. Invalid label `0A`

**NEEDS ATTENTION.** `normalize_label` attempts to parse numeric strings, so `0A` returns `None`. `prepare_training_data` filters null normalized labels with `work["label"].notna()`. This prevents `0A` from becoming an unintended model class, and it does not modify the source CSV.

However, the row is silently discarded. The preprocessing summary does not report invalid-label counts or source row numbers, and no warning/error makes the dropped record visible during a normal CLI run. The existing inspection report identifies it at CSV row 9; its correct sentiment cannot be inferred safely from the malformed token and should not be guessed.

## 6. Duplicate normalized headlines

**FAIL.** `clean_text` lowercases, strips all non-ASCII-alphanumeric characters, and normalizes whitespace. `prepare_training_data` then drops duplicates using `subset=["text"]`, keeping the first row in CSV order.

On the current dataset, the existing inspection found 20 cleaned-text duplicate groups with 21 excess rows. One group has a conflicting source label:

```text
Cleaned headline: credit suisse s top investor wants chairman to follow ceo out
Source row 799:  label 0 (Bearish / Negative)
Source row 1393: label 2 (Neutral)
```

Because row 799 occurs first, current preprocessing silently keeps Negative and discards Neutral. This is a label-quality decision made implicitly by row order. Same-label repeated rows are also collapsed, which may be appropriate for preventing direct duplicate leakage, but the conflicting-label case should be quarantined or resolved from source evidence rather than arbitrarily assigned.

## 7. Class imbalance

**NEEDS ATTENTION.** The inspection counts before cleaning/deduplication are:

- Negative: 1,441 (`label=0`)
- Positive: 1,923 (`label=1`)
- Neutral: 6,178 (`label=2`)
- Invalid/unmapped: 1 (`label=0A`)

After invalid-label exclusion and first-occurrence normalized-text deduplication, the saved metrics report 9,521 usable records: 1,441 Negative, 1,922 Positive, 6,158 Neutral. This is about 65% Neutral and roughly 4.3 times as many Neutral as Negative examples.

The training split is stratified and the project reports macro-F1, which are useful safeguards for imbalanced classes. Neither Logistic Regression nor XGBoost is configured with class weights/sample weights, and no training-only resampling or threshold analysis is present. This is not a label-mapping error, but minority-class performance may be weaker. Any balancing method should be applied only within training folds, never before the holdout split.

## 8. Train/test leakage

**NEEDS ATTENTION; no direct TF-IDF leakage found.**

- `train_test_split` is stratified and occurs after deterministic text cleaning, label normalization, invalid-row exclusion, and normalized-text deduplication.
- The TF-IDF vectorizer is inside each model pipeline. Therefore vocabulary and IDF are fitted on each training partition/fold, not on the full corpus before splitting.
- Collapsing equal cleaned text before splitting prevents those exact normalized duplicates from occurring on both sides.
- No entity, event, source-thread, or date grouping is used. Distinct near-duplicate headlines or posts about the same event/company may still be split across train and test. A random split consequently estimates performance on a similar in-distribution sample, not necessarily future-time or unseen-event performance.

For a future-news/generalization claim, use a chronological holdout if reliable timestamps exist, or group related/near-duplicate items before splitting. Keep a stratified random split only when the intended estimate is IID performance and state that limitation.

## 9. Recommended preprocessing before any future training

1. Keep the CSV unchanged; preserve its source and compute/store a checksum and source revision outside the data file.
2. Select and validate the label mapping once at the entry point. For this corpus require `twitter-financial-news`; fail clearly if an unsupported mapping or unexpected source label is encountered.
3. Normalize valid labels to project IDs before splitting. Preserve the source label in diagnostics so mappings can be audited.
4. Count, report, and explicitly exclude or quarantine invalid labels such as `0A`; do not infer a replacement label.
5. Normalize text deterministically, then detect duplicate normalized headlines. Keep same-label duplicates only once if that is the declared policy. Quarantine conflicting-label duplicates for review instead of retaining whichever row appears first.
6. Split after deduplication to avoid exact normalized copies crossing partitions. Use stratification for the random split; use time/group-based separation where future or unseen-event performance is the objective.
7. Keep TF-IDF inside the estimator pipeline so it is fit independently on each training fold and the final training partition.
8. Address imbalance, if justified, only within training data/folds (for example class weights), and evaluate macro-F1 plus per-class metrics on an untouched holdout.
9. Record the selected label mapping, source revision/checksum, post-cleaning class counts, excluded invalid rows, duplicate/conflict counts, split policy, and model artifact version with each evaluation report.

## Files reviewed

- `README.md`
- `dataset/README.md`
- `dataset/financial_news.csv` (read-only; raw counts and duplicate analysis)
- `reports/dataset_inspection_report.md`
- `src/data.py`
- `src/train.py`
- `src/training.py`
- `src/predict.py`
- `app.py`
- Upstream dataset card: <https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment>

