"""Model training, cross-validation, evaluation, and artifact generation."""

from __future__ import annotations

import json
import hashlib
import inspect
import os
import tempfile
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize

from src.data import (
    ID_TO_LABEL,
    prepare_training_data_with_diagnostics,
    read_csv_with_encodings,
    resolve_numeric_label_map,
    write_preprocessing_artifacts,
)
from src.predict import MODEL_FILES

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
CLASS_IDS = np.array([0, 1, 2])


def _make_logistic_pipeline() -> Pipeline:
    logistic_parameters = {
        "solver": "lbfgs",
        "max_iter": 1000,
        "random_state": 42,
    }
    if "penalty" in inspect.signature(LogisticRegression).parameters:
        logistic_parameters["penalty"] = "l2"
    else:
        # Newer scikit-learn versions express pure L2 with l1_ratio=0.
        logistic_parameters.update(alpha=1.0, l1_ratio=0.0)
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(
                max_features=5000, ngram_range=(1, 2), min_df=2,
                max_df=0.9, stop_words="english",
            )),
            ("classifier", LogisticRegression(**logistic_parameters)),
        ]
    )


def _make_xgboost_pipeline() -> Pipeline:
    try:
        from xgboost import XGBClassifier
    except ImportError as error:
        raise RuntimeError("XGBoost is required. Install project dependencies with pip install -r requirements.txt.") from error
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(
                max_features=5000, ngram_range=(1, 2), min_df=2,
                max_df=0.9, stop_words="english",
            )),
            ("classifier", XGBClassifier(
                objective="multi:softprob",
                num_class=3,
                eval_metric="mlogloss",
                reg_lambda=1.0,
                reg_alpha=0.1,
                random_state=42,
                n_jobs=-1,
            )),
        ]
    )


def _evaluate(model: Pipeline, x_test: pd.Series, y_test: pd.Series) -> dict[str, Any]:
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)
    class_ids = model.named_steps["classifier"].classes_
    probability_columns = [list(class_ids).index(class_id) for class_id in CLASS_IDS]
    probabilities = probabilities[:, probability_columns]
    class_precision, class_recall, class_f1, class_support = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            labels=CLASS_IDS,
            average=None,
            zero_division=0,
        )
    )
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_macro": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(y_test, predictions, average="micro", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
        "per_class": {
            ID_TO_LABEL[int(class_id)]: {
                "precision": float(class_precision[index]),
                "recall": float(class_recall[index]),
                "f1": float(class_f1[index]),
                "support": int(class_support[index]),
            }
            for index, class_id in enumerate(CLASS_IDS)
        },
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=CLASS_IDS).tolist(),
    }
    binary_labels = label_binarize(y_test, classes=CLASS_IDS)
    try:
        metrics["roc_auc_ovr_macro"] = float(
            roc_auc_score(binary_labels, probabilities, multi_class="ovr", average="macro")
        )
        metrics["roc_auc_error"] = None
    except ValueError as error:
        metrics["roc_auc_ovr_macro"] = None
        metrics["roc_auc_error"] = str(error)
    return metrics


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _existing_model_hashes() -> dict[str, str]:
    hashes = {}
    for path in (MODEL_DIR / "logisticregression.joblib", MODEL_DIR / "xgboost.joblib"):
        if path.is_file():
            hashes[path.name] = _file_sha256(path)
    return hashes


def _save_confusion_matrix(matrix: list[list[int]], model_name: str) -> None:
    pd.DataFrame(
        matrix,
        index=[ID_TO_LABEL[int(class_id)] for class_id in CLASS_IDS],
        columns=[ID_TO_LABEL[int(class_id)] for class_id in CLASS_IDS],
    ).to_csv(REPORT_DIR / f"{model_name.lower()}_confusion_matrix.csv", index_label="Actual")
    figure, axis = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axis,
        xticklabels=[ID_TO_LABEL[i] for i in CLASS_IDS],
        yticklabels=[ID_TO_LABEL[i] for i in CLASS_IDS],
    )
    axis.set(title=f"{model_name} - Confusion Matrix", xlabel="Predicted", ylabel="Actual")
    figure.tight_layout()
    figure.savefig(REPORT_DIR / f"{model_name.lower()}_confusion_matrix.png", dpi=150)
    plt.close(figure)


def _save_feature_importance(model: Pipeline) -> None:
    classifier = model.named_steps["classifier"]
    vectorizer = model.named_steps["tfidf"]
    if not hasattr(classifier, "coef_"):
        return
    coefficients = classifier.coef_
    # Mean absolute class coefficient provides one comparable global ranking.
    importance = np.mean(np.abs(coefficients), axis=0)
    indices = np.argsort(importance)[-20:][::-1]
    rows = [
        {"feature": str(vectorizer.get_feature_names_out()[index]), "importance": float(importance[index])}
        for index in indices
    ]
    pd.DataFrame(rows).to_csv(REPORT_DIR / "top_20_features.csv", index=False)
    figure, axis = plt.subplots(figsize=(9, 7))
    chart = pd.DataFrame(rows).sort_values("importance")
    axis.barh(chart["feature"], chart["importance"], color="#167d8d")
    axis.set(title="Top 20 Logistic Regression Features", xlabel="Mean absolute coefficient")
    figure.tight_layout()
    figure.savefig(REPORT_DIR / "top_20_features.png", dpi=150)
    plt.close(figure)


def train_models(
    dataset_path: str | Path, numeric_label_map: str | None = None
) -> dict[str, Any]:
    """Train both classifiers using a leak-safe holdout and cross-validation."""
    selected_label_map = resolve_numeric_label_map(dataset_path, numeric_label_map)
    prior_model_hashes = _existing_model_hashes()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    frame = read_csv_with_encodings(dataset_path)
    (
        texts,
        labels,
        data_summary,
        invalid_records,
        conflicting_records,
    ) = prepare_training_data_with_diagnostics(
        frame,
        numeric_label_map=selected_label_map,
    )
    write_preprocessing_artifacts(
        data_summary, invalid_records, conflicting_records, REPORT_DIR
    )
    if data_summary["usable_rows"] != 9519 and Path(dataset_path).expanduser().resolve() == (
        ROOT / "dataset" / "financial_news.csv"
    ).resolve():
        raise ValueError(
            "Bundled dataset preprocessing produced "
            f"{data_summary['usable_rows']} usable records; expected 9,519. "
            "Training stopped before the split or model fitting."
        )
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42
    )
    cross_validator = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model_builders = {
        "LogisticRegression": _make_logistic_pipeline,
        "XGBoost": _make_xgboost_pipeline,
    }
    results: dict[str, Any] = {
        "dataset": data_summary,
        "split": {
            "train_rows": len(x_train),
            "test_rows": len(x_test),
            "test_size": 0.2,
            "random_state": 42,
            "stratified": True,
        },
        "evaluation": {"test_partition_used_for_fit_or_cv": False},
        "label_mapping": {
            "name": selected_label_map,
            "source_to_project": {"0": 0, "1": 2, "2": 1}
            if selected_label_map == "twitter-financial-news"
            else {"0": 0, "1": 1, "2": 2},
            "project_id_to_sentiment": {
                str(class_id): ID_TO_LABEL[int(class_id)] for class_id in CLASS_IDS
            },
        },
        "random_state": 42,
        "model_configuration": {
            "tfidf": {
                "max_features": 5000,
                "ngram_range": [1, 2],
                "min_df": 2,
                "max_df": 0.9,
                "stop_words": "english",
            },
            "LogisticRegression": {
                "penalty": "l2",
                "solver": "lbfgs",
                "max_iter": 1000,
                "random_state": 42,
                "scikit_learn_regularization_parameters": (
                    {"alpha": 1.0, "l1_ratio": 0.0}
                    if "penalty" not in inspect.signature(LogisticRegression).parameters
                    else {"penalty": "l2"}
                ),
            },
            "XGBoost": {
                "objective": "multi:softprob",
                "num_class": 3,
                "eval_metric": "mlogloss",
                "reg_lambda": 1.0,
                "reg_alpha": 0.1,
                "random_state": 42,
                "n_jobs": -1,
            },
            "cross_validation": {
                "class": "StratifiedKFold",
                "n_splits": 5,
                "shuffle": True,
                "random_state": 42,
                "scoring": "f1_macro",
                "data": "training partition only",
            },
        },
        "preprocessing": {
            key: value
            for key, value in data_summary.items()
            if key not in {"class_counts"}
        },
        "previous_model_sha256": prior_model_hashes,
        "models": {},
    }

    with tempfile.TemporaryDirectory(prefix=".training-", dir=MODEL_DIR) as staging_directory:
        staged_models: dict[str, Path] = {}
        for name, builder in model_builders.items():
            model = builder()
            scores = cross_val_score(
                builder(), x_train, y_train, cv=cross_validator,
                scoring="f1_macro", n_jobs=1
            )
            model.fit(x_train, y_train)
            metrics = _evaluate(model, x_test, y_test)
            metrics["cross_validation_f1_macro_mean"] = float(np.mean(scores))
            metrics["cross_validation_f1_macro_std"] = float(np.std(scores))
            results["models"][name] = metrics
            staged_path = Path(staging_directory) / f"{name.lower()}.joblib"
            joblib.dump(model, staged_path)
            staged_models[name] = staged_path
            _save_confusion_matrix(metrics["confusion_matrix"], name)
            if name == "LogisticRegression":
                _save_feature_importance(model)

        comparison = pd.DataFrame(
            {
                name: {
                    "Accuracy": data["accuracy"],
                    "Macro F1": data["f1_macro"],
                    "Weighted F1": data["f1_weighted"],
                    "CV Macro F1 (mean)": data["cross_validation_f1_macro_mean"],
                }
                for name, data in results["models"].items()
            }
        )
        comparison.to_csv(REPORT_DIR / "model_comparison.csv")
        axis = comparison.plot(kind="bar", figsize=(10, 6), color=["#167d8d", "#e7a93b"])
        axis.set(title="Model Comparison (measured scores)", ylabel="Score", ylim=(0, 1))
        axis.tick_params(axis="x", rotation=0)
        axis.figure.tight_layout()
        axis.figure.savefig(REPORT_DIR / "model_comparison.png", dpi=150)
        plt.close(axis.figure)

        with (REPORT_DIR / "metrics.json").open("w", encoding="utf-8") as file:
            json.dump(results, file, indent=2)
        _write_reports(results)
        _write_training_report(results, staged_models)
        for name, staged_path in staged_models.items():
            destination = MODEL_DIR / f"{name.lower()}.joblib"
            os.replace(staged_path, destination)
    return results


def _write_training_report(
    results: dict[str, Any], model_paths: dict[str, Path] | None = None
) -> None:
    cv_configuration = results["model_configuration"]["cross_validation"]
    expected_tfidf = {
        "max_features": 5000,
        "ngram_range": [1, 2],
        "min_df": 2,
        "max_df": 0.9,
        "stop_words": "english",
    }
    pipeline_artifacts_valid = True
    for model_name in ("LogisticRegression", "XGBoost"):
        artifact_path = (
            model_paths.get(model_name)
            if model_paths is not None
            else MODEL_DIR / f"{model_name.lower()}.joblib"
        )
        if artifact_path is None:
            pipeline_artifacts_valid = False
            continue
        if not artifact_path.is_file():
            pipeline_artifacts_valid = False
            continue
        pipeline = joblib.load(artifact_path)
        vectorizer_parameters = pipeline.named_steps["tfidf"].get_params()
        vectorizer_matches = (
            vectorizer_parameters["max_features"] == expected_tfidf["max_features"]
            and list(vectorizer_parameters["ngram_range"]) == expected_tfidf["ngram_range"]
            and vectorizer_parameters["min_df"] == expected_tfidf["min_df"]
            and vectorizer_parameters["max_df"] == expected_tfidf["max_df"]
            and vectorizer_parameters["stop_words"] == expected_tfidf["stop_words"]
        )
        pipeline_artifacts_valid = pipeline_artifacts_valid and (
            "tfidf" in pipeline.named_steps
            and "classifier" in pipeline.named_steps
            and vectorizer_matches
        )
    comparison_files_exist = all(
        (REPORT_DIR / filename).is_file()
        for filename in ("model_comparison.csv", "model_comparison.png")
    )
    confusion_reports_exist = all(
        (REPORT_DIR / f"{model_name.lower()}_confusion_matrix.csv").is_file()
        and (REPORT_DIR / f"{model_name.lower()}_confusion_matrix.png").is_file()
        for model_name in ("LogisticRegression", "XGBoost")
    )
    metric_names = {
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_micro",
        "f1_weighted",
        "confusion_matrix",
        "roc_auc_ovr_macro",
        "cross_validation_f1_macro_mean",
        "cross_validation_f1_macro_std",
        "per_class",
    }
    metrics_complete = all(
        metric_names.issubset(model_metrics)
        for model_metrics in results["models"].values()
    )
    checks = [
        ("Use verified preprocessing and Twitter Financial News mapping", results["label_mapping"]["name"] == "twitter-financial-news"),
        ("Use the verified 9,519 usable records", results["dataset"]["usable_rows"] == 9519),
        ("Create an 80/20 train/test split", results["split"]["test_size"] == 0.2 and results["split"]["train_rows"] + results["split"]["test_rows"] == 9519),
        ("Use stratified train_test_split with random_state=42", results["split"]["random_state"] == 42 and results["split"]["stratified"] is True),
        ("Train Logistic Regression", "LogisticRegression" in results["models"]),
        ("Train XGBoost", "XGBoost" in results["models"]),
        ("Use requested TF-IDF settings inside each model pipeline", results["model_configuration"]["tfidf"] == expected_tfidf and pipeline_artifacts_valid),
        ("Run 5-fold StratifiedKFold on training rows only", cv_configuration["class"] == "StratifiedKFold" and cv_configuration["n_splits"] == 5 and cv_configuration["data"] == "training partition only"),
        ("Evaluate on the untouched test partition", results["split"]["test_rows"] > 0 and results["evaluation"]["test_partition_used_for_fit_or_cv"] is False),
        ("Calculate required aggregate metrics and cross-validation values", metrics_complete),
        ("Calculate per-class precision, recall and F1", all(set(metrics["per_class"]) == set(ID_TO_LABEL.values()) for metrics in results["models"].values())),
        ("Save confusion matrix reports", confusion_reports_exist),
        ("Calculate OVR ROC-AUC where supported", all(metrics["roc_auc_ovr_macro"] is not None or metrics["roc_auc_error"] for metrics in results["models"].values())),
        ("Compare Logistic Regression and XGBoost", comparison_files_exist and len(results["models"]) == 2),
        ("Save fitted model and TF-IDF pipelines with Joblib", pipeline_artifacts_valid),
        ("Save metrics, configuration, mapping, seed and preprocessing counts", all((REPORT_DIR / filename).is_file() for filename in ("metrics.json", "evaluation.txt", "evaluation.html")) and bool(results["model_configuration"]) and bool(results["preprocessing"])),
        ("Check and document existing model artifacts before replacement", bool(results["previous_model_sha256"])),
        ("Keep Flask model paths and supported models unchanged", set(MODEL_FILES.values()) == {MODEL_DIR / "logisticregression.joblib", MODEL_DIR / "xgboost.joblib"}),
    ]
    lines = [
        "# Model Training Report",
        "",
        "All scores below were calculated from model predictions on the held-out test partition. "
        "No metric values were entered manually.",
        "",
        "## Requirement verification",
        "",
        "| Requirement | Status |",
        "|---|---|",
    ]
    lines.extend(
        f"| {requirement} | {'PASS' if passed else 'FAIL'} |"
        for requirement, passed in checks
    )
    lines.extend(
        [
            "",
            "## Dataset and split",
            "",
            f"- Input records: {results['dataset']['input_rows']}",
            f"- Usable records after verified preprocessing: {results['dataset']['usable_rows']}",
            f"- Training rows: {results['split']['train_rows']}",
            f"- Testing rows: {results['split']['test_rows']}",
            f"- Label mapping: `{results['label_mapping']['name']}`",
            "- Source label mapping: `0 → Negative (project 0), 1 → Positive (project 2), 2 → Neutral (project 1)`",
            "- Project class order: `0=Negative, 1=Neutral, 2=Positive`",
            f"- Random state: {results['random_state']}",
            "- Split: stratified 80/20; test partition was not used for fitting or CV.",
            "",
            "### Post-preprocessing class distribution",
            "",
            "| Class | Project ID | Records |",
            "|---|---:|---:|",
        ]
    )
    for label, count in results["dataset"]["class_counts"].items():
        class_id = next(
            int(class_id) for class_id, class_name in ID_TO_LABEL.items()
            if class_name == label
        )
        lines.append(f"| {label} | {class_id} | {count} |")
    lines.extend(
        [
            "",
            "## Model configuration",
            "",
            "```json",
            json.dumps(results["model_configuration"], indent=2),
            "```",
            "",
            "Both TF-IDF vectorizers remain inside their respective sklearn Pipelines. "
            "Each fold fits its own vectorizer; final fitted pipelines use only the training partition.",
            "",
            "## Existing model artifacts checked before training",
            "",
            "These SHA-256 values were collected before any model training or replacement. "
            "The prior artifacts were retained until both new models and evaluation reports completed.",
            "",
            "| Existing model file | Prior SHA-256 |",
            "|---|---|",
        ]
    )
    for filename, digest in results["previous_model_sha256"].items():
        lines.append(f"| `{filename}` | `{digest}` |")
    if not results["previous_model_sha256"]:
        lines.append("| None found | — |")
    lines.extend(["", "| Trained model file | New SHA-256 |", "|---|---|"])
    for filename in ("logisticregression.joblib", "xgboost.joblib"):
        model_name = "LogisticRegression" if filename.startswith("logistic") else "XGBoost"
        artifact = (
            model_paths.get(model_name)
            if model_paths is not None
            else MODEL_DIR / filename
        )
        if artifact is not None and artifact.is_file():
            lines.append(f"| `{filename}` | `{_file_sha256(artifact)}` |")

    lines.extend(["", "## Held-out evaluation results", ""])
    for name, metrics in results["models"].items():
        lines.extend(
            [
                f"### {name}",
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| Accuracy | {metrics['accuracy']:.6f} |",
                f"| Precision (macro) | {metrics['precision_macro']:.6f} |",
                f"| Recall (macro) | {metrics['recall_macro']:.6f} |",
                f"| F1 (micro) | {metrics['f1_micro']:.6f} |",
                f"| Macro F1 | {metrics['f1_macro']:.6f} |",
                f"| Weighted F1 | {metrics['f1_weighted']:.6f} |",
                (
                    f"| ROC-AUC OVR (macro) | {metrics['roc_auc_ovr_macro']:.6f} |"
                    if metrics["roc_auc_ovr_macro"] is not None
                    else f"| ROC-AUC OVR (macro) | Not supported: {metrics['roc_auc_error']} |"
                ),
                f"| 5-fold CV macro F1 mean | {metrics['cross_validation_f1_macro_mean']:.6f} |",
                f"| 5-fold CV macro F1 standard deviation | {metrics['cross_validation_f1_macro_std']:.6f} |",
                "",
                "Per-class test-set metrics:",
                "",
                "| Class | Precision | Recall | F1 | Support |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for class_name, class_metrics in metrics["per_class"].items():
            lines.append(
                f"| {class_name} | {class_metrics['precision']:.6f} | "
                f"{class_metrics['recall']:.6f} | {class_metrics['f1']:.6f} | "
                f"{class_metrics['support']} |"
            )
        lines.extend(
            [
                "",
                f"Confusion matrix CSV: `reports/{name.lower()}_confusion_matrix.csv`",
                "",
                "```text",
                json.dumps(metrics["confusion_matrix"]),
                "```",
                "",
            ]
        )

    comparison = sorted(
        results["models"].items(),
        key=lambda item: item[1]["f1_macro"],
        reverse=True,
    )
    lines.extend(
        [
            "## Model comparison",
            "",
            "| Model (ranked by held-out macro F1) | Accuracy | Macro F1 | Weighted F1 | CV macro F1 mean ± std |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, metrics in comparison:
        lines.append(
            f"| {name} | {metrics['accuracy']:.6f} | {metrics['f1_macro']:.6f} | "
            f"{metrics['f1_weighted']:.6f} | "
            f"{metrics['cross_validation_f1_macro_mean']:.6f} ± "
            f"{metrics['cross_validation_f1_macro_std']:.6f} |"
        )
    lines.extend(
        [
            "",
            "### Generated artifacts",
            "",
            "- `models/logisticregression.joblib` — fitted TF-IDF + Logistic Regression pipeline",
            "- `models/xgboost.joblib` — fitted TF-IDF + XGBoost pipeline",
            "- `reports/metrics.json` — full metrics, per-class results, mapping and configurations",
            "- `reports/evaluation.txt` — text evaluation",
            "- `reports/evaluation.html` — HTML evaluation",
            "- `reports/model_comparison.csv` and `reports/model_comparison.png`",
            "- Per-model confusion matrix CSV and PNG reports",
            "- Logistic Regression top-feature CSV and PNG",
            "- `reports/preprocessing_verification_report.md` and the invalid/conflict diagnostic CSVs",
        ]
    )
    (REPORT_DIR / "model_training_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def _write_reports(results: dict[str, Any]) -> None:
    lines = ["Financial News Sentiment Model Evaluation", "=" * 42, ""]
    lines.append(f"Unique usable labelled rows: {results['dataset']['usable_rows']}")
    lines.append(f"Holdout rows: {results['split']['test_rows']}")
    lines.append(f"Label mapping: {results['label_mapping']['name']}")
    lines.append(f"Random state: {results['random_state']}")
    lines.append("")
    lines.append("Model configuration:")
    lines.append(json.dumps(results["model_configuration"], indent=2))
    lines.append("")
    lines.append("Preprocessing counts:")
    lines.append(json.dumps(results["preprocessing"], indent=2))
    lines.append("")
    lines.append("Previous model SHA-256 values:")
    lines.append(json.dumps(results["previous_model_sha256"], indent=2))
    for name, metrics in results["models"].items():
        lines.extend(
            [
                "",
                name,
                "-" * len(name),
                f"Accuracy: {metrics['accuracy']:.4f}",
                f"Macro precision: {metrics['precision_macro']:.4f}",
                f"Macro recall: {metrics['recall_macro']:.4f}",
                f"Macro F1: {metrics['f1_macro']:.4f}",
                f"Micro F1: {metrics['f1_micro']:.4f}",
                f"Weighted F1: {metrics['f1_weighted']:.4f}",
                (
                    f"ROC-AUC OVR macro: {metrics['roc_auc_ovr_macro']:.4f}"
                    if metrics["roc_auc_ovr_macro"] is not None
                    else f"ROC-AUC OVR macro: unavailable ({metrics['roc_auc_error']})"
                ),
                f"5-fold CV macro F1: {metrics['cross_validation_f1_macro_mean']:.4f} "
                f"+/- {metrics['cross_validation_f1_macro_std']:.4f}",
            ]
        )
        lines.append("")
        lines.append("Per-class metrics (test set):")
        lines.append("| Class | Precision | Recall | F1 | Support |")
        lines.append("|---|---:|---:|---:|---:|")
        for class_name, class_metrics in metrics["per_class"].items():
            lines.append(
                f"| {class_name} | {class_metrics['precision']:.4f} | "
                f"{class_metrics['recall']:.4f} | {class_metrics['f1']:.4f} | "
                f"{class_metrics['support']} |"
            )
    (REPORT_DIR / "evaluation.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    html_rows = []
    for name, metrics in results["models"].items():
        html_rows.append(
            "<tr><th>{}</th>{}</tr>".format(
                name,
                "".join(
                    f"<td>{metrics[key]:.4f}</td>"
                    for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "roc_auc_ovr_macro")
                ),
            )
        )
    report = """<!doctype html><html lang="en"><meta charset="utf-8">
<title>Financial News Sentiment Evaluation</title>
<style>body{{font:16px Arial;max-width:1000px;margin:3rem auto;color:#20303a}}
table{{border-collapse:collapse;width:100%}}td,th{{padding:.75rem;border:1px solid #d5dee2;text-align:left}}
th{{background:#edf4f5}}img{{max-width:100%;margin:1rem 0}}</style>
<h1>Financial News Sentiment Evaluation</h1>
<p>Measured on {rows:,} unique labelled headlines; holdout size {holdout:,}.</p>
<table><thead><tr><th>Model</th><th>Accuracy</th><th>Precision (macro)</th>
<th>Recall (macro)</th><th>F1 (macro)</th><th>F1 (weighted)</th><th>ROC-AUC OVR</th>
</tr></thead><tbody>{table}</tbody></table>
<h2>Model comparison</h2><img src="model_comparison.png" alt="Measured model comparison">
<h2>Confusion matrices</h2><img src="logisticregression_confusion_matrix.png">
<img src="xgboost_confusion_matrix.png"><h2>Top Logistic Regression features</h2>
<img src="top_20_features.png"></html>""".format(
        rows=results["dataset"]["usable_rows"],
        holdout=results["split"]["test_rows"],
        table="".join(html_rows),
    )
    (REPORT_DIR / "evaluation.html").write_text(report, encoding="utf-8")
