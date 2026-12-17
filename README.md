# AI-ML-010 – Financial News Sentiment and Market Movement Prediction System

A locally run financial-news sentiment classifier and dashboard. It trains Logistic Regression and XGBoost models on a real labelled CSV, compares them on a stratified holdout set, and serves headline and batch predictions through Flask.

> Sentiment classification is not a forecast of price direction and is not investment advice. Evaluation scores are generated from the provided dataset at training time; this repository contains no fabricated dataset or prefilled metrics.

## Project layout

```text
AI-ML-010/
├── app.py
├── dataset/                 # Add your labelled financial news CSV here
├── models/                  # Joblib models created by training
├── notebooks/               # Optional experimentation
├── reports/                 # Actual evaluation reports and prediction history
├── src/
│   ├── data.py              # CSV detection, cleaning, label normalization
│   ├── predict.py           # Shared inference and explanations
│   ├── preprocess_dataset.py # Pre-fit preprocessing audit and diagnostics
│   ├── train.py             # CLI entry point
│   └── training.py          # Training and evaluation workflow
├── static/style.css
└── templates/index.html
```

## Dataset

The project includes the MIT-licensed [Twitter Financial News Sentiment dataset](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) training CSV at `dataset/financial_news.csv`. The downloaded CSV has 9,543 parsed records; current preprocessing retains 9,519 records after invalid-label exclusion and same-label deduplication, and quarantines conflicting-label duplicate groups. These are financial social posts rather than conventional news headlines; the app and evaluation should be interpreted accordingly. If downloading afresh, use:

```powershell
Invoke-WebRequest -Uri "https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment/resolve/main/sent_train.csv" -OutFile "dataset\financial_news.csv"
```

The upstream encoding is `0=Bearish`, `1=Bullish`, and `2=Neutral`; the enforced mapping for this bundled corpus is `0=Negative`, `1=Positive`, `2=Neutral` (project IDs `0`, `2`, `1`, respectively). The bundled CSV always uses this mapping, including direct calls to `train_models()`; selecting `canonical` for that file raises an error. For custom datasets, use `--numeric-label-map canonical` when the IDs already follow `Negative=0, Neutral=1, Positive=2`. The CSV must contain at least **5,000 unique, non-empty labelled examples after preprocessing** and all three sentiment classes. The loader tries UTF-8, UTF-8 with BOM, CP1252, and Latin-1.

Before fitting models, run `python -m src.preprocess_dataset` to inspect preprocessing counts and write invalid-label and conflicting-duplicate CSVs under `reports/`. This command does not train models.

Headline columns are detected from names such as `headline`, `text`, `news`, or `title`, otherwise the longest string column is used. Sentiment columns are detected from names such as `sentiment`, `label`, `polarity`, or `target`, otherwise a column with supported sentiment values is selected. Accepted labels:

| Sentiment | Model ID |
|---|---:|
| Negative | 0 |
| Neutral | 1 |
| Positive | 2 |

String labels (`Negative`, `Neutral`, `Positive`, and common abbreviations) and numeric encodings `0/1/2` are supported. Numeric `-1/0/1` is interpreted as Negative/Neutral/Positive. Missing text and invalid or missing labels are excluded; invalid-label rows are saved for review. Same-label normalized duplicate headlines are collapsed. Conflicting-label normalized duplicate groups are quarantined in full for manual review and excluded from training. Records are not synthesized or duplicated to reach the minimum.

## Setup and execution (VS Code / Windows)

1. Install Python 3.10+ and open this folder in VS Code.
2. In the integrated PowerShell terminal, create and activate an environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

3. Add a properly licensed financial-news headline CSV to `dataset\financial_news.csv`.
4. Train and evaluate the bundled source (using its documented label mapping):

   ```powershell
   python -m src.train
   ```

   Or supply a different file:

   ```powershell
   python -m src.train --dataset "C:\data\financial_news.csv" --numeric-label-map canonical
   ```

5. Start the dashboard:

   ```powershell
   python app.py
   ```

6. Open `http://127.0.0.1:5000`. Choose a trained model, enter a headline or upload a CSV. Batch input must have a detectable headline/text column and contain at most 10,000 rows (5 MB maximum). Results include predicted class, class probabilities, confidence, a CSV download, and Logistic Regression feature contributions where available.

The app starts without trained models and explains how to train them. It does not silently generate default models or sample scores.

## Training and evaluation details

- Text is lowercased, punctuation/special characters are removed, and whitespace is normalized.
- The 80/20 split is stratified with `random_state=42`.
- TF-IDF uses `max_features=5000`, `(1, 2)` n-grams, `min_df=2`, `max_df=0.9`, and English stop words. Each vectorizer is fitted only on its training partition. During cross-validation, the vectorizer is part of the estimator pipeline, so it is independently fitted within each fold.
- Logistic Regression uses L2 regularization. XGBoost uses multi-class probabilities and L1/L2 regularization.
- Both estimators use 5-fold shuffled `StratifiedKFold` cross-validation with `f1_macro`.
- Holdout outputs: accuracy, macro precision/recall/F1, weighted F1, macro OVR ROC-AUC, and confusion matrices.
- Artifacts are written to `models/` and `reports/`: `metrics.json`, `evaluation.txt`, `evaluation.html`, confusion matrices, model comparison chart/CSV, and Logistic Regression top-20 feature chart/CSV. Reports only exist after successful training and contain measured results.

## Operational notes

- The Flask development server is for local use only. Replace `SECRET_KEY` and use a production WSGI server before any deployment.
- CSV uploads are parsed as data only and are limited to 5 MB / 10,000 rows. Prediction history is stored locally in `reports/prediction_history.csv`; treat it as potentially sensitive and clear it according to your data-retention requirements.
- Headlines unseen in training are accepted. If their vectorized representation is empty, model confidence may be uninformative; interpret predictions cautiously.
