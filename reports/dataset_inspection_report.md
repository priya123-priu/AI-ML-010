# Dataset Inspection Report

## Dataset

- **File:** `dataset/financial_news.csv`
- **Encoding used:** UTF-8
- **Data rows:** 9,543 (excluding the header)
- **Columns:** `text`, `label`
- **Detected headline/text column:** `text`
- **Detected sentiment/label column:** `label`
- **Model training:** Not run as part of this inspection.

## Label counts

Counts below are from the file as stored, before removing invalid labels or duplicate headlines:

| Raw label | Row count | Interpretation in the project's `twitter-financial-news` mapping |
|---|---:|---|
| `0` | 1,441 | Negative |
| `1` | 1,923 | Positive |
| `2` | 6,178 | Neutral |
| `0A` | 1 | Invalid / unmapped |
| **Total** | **9,543** | |

The numeric mapping above is the mapping selected by the project's training CLI for this financial-news corpus. It is not the canonical `0=Negative, 1=Neutral, 2=Positive` interpretation.

## Missing values

Missing values are blank or absent CSV cells.

| Column | Missing count |
|---|---:|
| `text` | 0 |
| `label` | 0 |
| **Total missing cells** | **0** |

## Duplicate checks

- **Exact duplicate rows across both columns:** 0.
- **Duplicate headlines after trimming surrounding whitespace and case-folding:** 3 excess rows (3 repeated headline groups).
- **Duplicate headlines after the project's text normalization** (lowercase, remove non-alphanumeric characters, normalize whitespace): 21 excess rows, across 20 repeated normalized headline groups.

The normalized headline count is reported separately because punctuation and URL differences can disappear during the project's text cleaning step, making otherwise distinct raw strings identical to the model.

## Invalid labels

There is **1 invalid label**:

| CSV row (including header as row 1) | Headline | Invalid label |
|---:|---|---|
| 9 | `$GM: Deutsche Bank cuts to Hold` | `0A` |

This value is not one of the recognized text labels or numeric sentiment IDs. The current data preprocessing normalizer does not map it to a class, so this record should be excluded from labelled training data unless its correct label is verified from the dataset source. No correction has been made to the dataset.

## Ten sample records

These are the first ten data records in the existing CSV, preserved as read:

| # | Text | Raw label |
|---:|---|---|
| 1 | `$BYND - JPMorgan reels in expectations on Beyond Meat https://t.co/bd0xbFGjkT` | `0` |
| 2 | `$CCL $RCL - Nomura points to bookings weakness at Carnival and Royal Caribbean https://t.co/yGjpT2ReD3` | `0` |
| 3 | `$CX - Cemex cut at Credit Suisse, J.P. Morgan on weak building outlook https://t.co/KN1g4AWFIb` | `0` |
| 4 | `$ESS: BTIG Research cuts to Neutral https://t.co/MCyfTsXc2N` | `0` |
| 5 | `$FNKO - Funko slides after Piper Jaffray PT cut https://t.co/z37IJmCQzB` | `0` |
| 6 | `$FTI - TechnipFMC downgraded at Berenberg but called Top Pick at Deutsche Bank https://t.co/XKcPDilIuU` | `0` |
| 7 | `$GM - GM loses a bull https://t.co/tdUfG5HbXy` | `0` |
| 8 | `$GM: Deutsche Bank cuts to Hold https://t.co/7Fv1ZiFZBS` | `0A` |
| 9 | `$GTT: Cowen cuts to Market Perform` | `0` |
| 10 | `$HNHAF $HNHPD $AAPL - Trendforce cuts iPhone estimate after Foxconn delay https://t.co/rlnEwzlzzS` | `0` |

## Inspection notes

- The dataset file was only read; it was not created, replaced, or modified.
- No model training was started.
- The report describes raw labels separately from the training pipeline's corpus-specific numeric mapping.
