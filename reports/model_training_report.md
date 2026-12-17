# Model Training Report

All scores below were calculated from model predictions on the held-out test partition. No metric values were entered manually.

## Requirement verification

| Requirement | Status |
|---|---|
| Use verified preprocessing and Twitter Financial News mapping | PASS |
| Use the verified 9,519 usable records | PASS |
| Create an 80/20 train/test split | PASS |
| Use stratified train_test_split with random_state=42 | PASS |
| Train Logistic Regression | PASS |
| Train XGBoost | PASS |
| Use requested TF-IDF settings inside each model pipeline | PASS |
| Run 5-fold StratifiedKFold on training rows only | PASS |
| Evaluate on the untouched test partition | PASS |
| Calculate required aggregate metrics and cross-validation values | PASS |
| Calculate per-class precision, recall and F1 | PASS |
| Save confusion matrix reports | PASS |
| Calculate OVR ROC-AUC where supported | PASS |
| Compare Logistic Regression and XGBoost | PASS |
| Save fitted model and TF-IDF pipelines with Joblib | PASS |
| Save metrics, configuration, mapping, seed and preprocessing counts | PASS |
| Check and document existing model artifacts before replacement | PASS |
| Keep Flask model paths and supported models unchanged | PASS |

## Dataset and split

- Input records: 9543
- Usable records after verified preprocessing: 9519
- Training rows: 7615
- Testing rows: 1904
- Label mapping: `twitter-financial-news`
- Source label mapping: `0 → Negative (project 0), 1 → Positive (project 2), 2 → Neutral (project 1)`
- Project class order: `0=Negative, 1=Neutral, 2=Positive`
- Random state: 42
- Split: stratified 80/20; test partition was not used for fitting or CV.

### Post-preprocessing class distribution

| Class | Project ID | Records |
|---|---:|---:|
| Negative | 0 | 1439 |
| Neutral | 1 | 6158 |
| Positive | 2 | 1922 |

## Model configuration

```json
{
  "tfidf": {
    "max_features": 5000,
    "ngram_range": [
      1,
      2
    ],
    "min_df": 2,
    "max_df": 0.9,
    "stop_words": "english"
  },
  "LogisticRegression": {
    "penalty": "l2",
    "solver": "lbfgs",
    "max_iter": 1000,
    "random_state": 42,
    "scikit_learn_regularization_parameters": {
      "alpha": 1.0,
      "l1_ratio": 0.0
    }
  },
  "XGBoost": {
    "objective": "multi:softprob",
    "num_class": 3,
    "eval_metric": "mlogloss",
    "reg_lambda": 1.0,
    "reg_alpha": 0.1,
    "random_state": 42,
    "n_jobs": -1
  },
  "cross_validation": {
    "class": "StratifiedKFold",
    "n_splits": 5,
    "shuffle": true,
    "random_state": 42,
    "scoring": "f1_macro",
    "data": "training partition only"
  }
}
```

Both TF-IDF vectorizers remain inside their respective sklearn Pipelines. Each fold fits its own vectorizer; final fitted pipelines use only the training partition.

## Existing model artifacts checked before training

These SHA-256 values were collected before any model training or replacement. The prior artifacts were retained until both new models and evaluation reports completed.

| Existing model file | Prior SHA-256 |
|---|---|
| `logisticregression.joblib` | `a18ed3d7c5c25f59a2489281edd331f5d27d271f46a9aeb81057a6dc3f98bf8b` |
| `xgboost.joblib` | `d62cdeaf3b66e5c517960fcf4bd63e20c93d344566aa362b5b8b1d99077ffe6a` |

| Trained model file | New SHA-256 |
|---|---|
| `logisticregression.joblib` | `f511535375021c02ddddd68f270c8df259ec2c9eb1a70ec74e008d74a39c9293` |
| `xgboost.joblib` | `3b82674f172f588b4c8881ab4ca1c484ede41123e4ce04c52c714d1f8057bd61` |

## Held-out evaluation results

### LogisticRegression

| Metric | Value |
|---|---:|
| Accuracy | 0.776786 |
| Precision (macro) | 0.764317 |
| Recall (macro) | 0.609503 |
| F1 (micro) | 0.776786 |
| Macro F1 | 0.652792 |
| Weighted F1 | 0.753856 |
| ROC-AUC OVR (macro) | 0.884327 |
| 5-fold CV macro F1 mean | 0.636751 |
| 5-fold CV macro F1 standard deviation | 0.010355 |

Per-class test-set metrics:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Negative | 0.759124 | 0.361111 | 0.489412 | 288 |
| Neutral | 0.782869 | 0.956981 | 0.861213 | 1232 |
| Positive | 0.750958 | 0.510417 | 0.607752 | 384 |

Confusion matrix CSV: `reports/logisticregression_confusion_matrix.csv`

```text
[[104, 157, 27], [15, 1179, 38], [18, 170, 196]]
```

### XGBoost

| Metric | Value |
|---|---:|
| Accuracy | 0.760504 |
| Precision (macro) | 0.752014 |
| Recall (macro) | 0.571120 |
| F1 (micro) | 0.760504 |
| Macro F1 | 0.613180 |
| Weighted F1 | 0.729423 |
| ROC-AUC OVR (macro) | 0.852614 |
| 5-fold CV macro F1 mean | 0.614489 |
| 5-fold CV macro F1 standard deviation | 0.008554 |

Per-class test-set metrics:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Negative | 0.745614 | 0.295139 | 0.422886 | 288 |
| Neutral | 0.763648 | 0.965097 | 0.852635 | 1232 |
| Positive | 0.746781 | 0.453125 | 0.564019 | 384 |

Confusion matrix CSV: `reports/xgboost_confusion_matrix.csv`

```text
[[85, 174, 29], [13, 1189, 30], [16, 194, 174]]
```

## Model comparison

| Model (ranked by held-out macro F1) | Accuracy | Macro F1 | Weighted F1 | CV macro F1 mean ± std |
|---|---:|---:|---:|---:|
| LogisticRegression | 0.776786 | 0.652792 | 0.753856 | 0.636751 ± 0.010355 |
| XGBoost | 0.760504 | 0.613180 | 0.729423 | 0.614489 ± 0.008554 |

### Generated artifacts

- `models/logisticregression.joblib` — fitted TF-IDF + Logistic Regression pipeline
- `models/xgboost.joblib` — fitted TF-IDF + XGBoost pipeline
- `reports/metrics.json` — full metrics, per-class results, mapping and configurations
- `reports/evaluation.txt` — text evaluation
- `reports/evaluation.html` — HTML evaluation
- `reports/model_comparison.csv` and `reports/model_comparison.png`
- Per-model confusion matrix CSV and PNG reports
- Logistic Regression top-feature CSV and PNG
- `reports/preprocessing_verification_report.md` and the invalid/conflict diagnostic CSVs
