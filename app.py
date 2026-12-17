"""Flask dashboard for financial news sentiment prediction."""

from __future__ import annotations

import io
import json
import threading
import uuid
from datetime import datetime, timezone

import pandas as pd
from flask import Flask, Response, flash, redirect, render_template, request, send_file, url_for

from src.predict import (
    ROOT,
    available_models,
    explain_logistic_prediction,
    predict_headlines,
)

app = Flask(__name__)
app.config["SECRET_KEY"] = "local-development-key-change-before-deployment"
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
HISTORY_PATH = ROOT / "reports" / "prediction_history.csv"
HISTORY_LOCK = threading.Lock()
REPORT_PATH = ROOT / "reports"
EXPORTS: dict[str, pd.DataFrame] = {}
EXPORT_LOCK = threading.Lock()


def _load_dashboard_data(history: list[dict]) -> dict:
    """Build chart and statistic payloads from real history and evaluation files."""
    sentiment_counts = {"Positive": 0, "Negative": 0, "Neutral": 0}
    for row in history:
        sentiment = str(row.get("sentiment", "")).title()
        if sentiment in sentiment_counts:
            sentiment_counts[sentiment] += 1

    trend: dict[str, dict[str, int]] = {}
    for row in history:
        timestamp = str(row.get("timestamp_utc", ""))
        date = timestamp[:10] if len(timestamp) >= 10 else "Unknown"
        sentiment = str(row.get("sentiment", "")).title()
        if sentiment not in sentiment_counts:
            continue
        trend.setdefault(date, {"Positive": 0, "Negative": 0, "Neutral": 0})[sentiment] += 1

    trend_dates = sorted(trend)
    trend_data = {
        "labels": trend_dates,
        "positive": [trend[date]["Positive"] for date in trend_dates],
        "negative": [trend[date]["Negative"] for date in trend_dates],
        "neutral": [trend[date]["Neutral"] for date in trend_dates],
    }

    metrics = {"models": {}}
    metrics_path = REPORT_PATH / "metrics.json"
    if metrics_path.is_file():
        try:
            with metrics_path.open("r", encoding="utf-8") as metrics_file:
                metrics = json.load(metrics_file)
        except Exception:
            metrics = {"models": {}}

    model_metrics = {}
    for name, values in metrics.get("models", {}).items():
        model_metrics[name] = {
            "accuracy": float(values.get("accuracy", 0)),
            "f1_macro": float(values.get("f1_macro", 0)),
            "f1_weighted": float(values.get("f1_weighted", 0)),
        }

    confusion_matrices = {}
    for name, values in metrics.get("models", {}).items():
        confusion_matrices[name] = values.get("confusion_matrix", [[0, 0, 0], [0, 0, 0], [0, 0, 0]])

    return {
        "total_predictions": len(history),
        "sentiment_counts": sentiment_counts,
        "trend": trend_data,
        "model_metrics": model_metrics,
        "confusion_matrices": confusion_matrices,
    }


def _record_history(rows: pd.DataFrame, model_name: str) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    with HISTORY_LOCK:
        exists = HISTORY_PATH.exists()
        rows_to_write = rows.copy()
        rows_to_write.insert(0, "timestamp_utc", timestamp)
        rows_to_write.insert(1, "model", model_name)
        rows_to_write.to_csv(HISTORY_PATH, mode="a", index=False, header=not exists)


@app.errorhandler(413)
def file_too_large(_error: Exception) -> tuple[str, int]:
    return "Upload exceeds the 5 MB limit.", 413


@app.route("/", methods=["GET", "POST"])
def index():
    models = available_models()
    predictions = None
    explanations = {}
    if request.method == "POST":
        model_name = request.form.get("model", "")
        try:
            if model_name not in models:
                raise ValueError("Choose a model that has been trained and is available.")
            if "headline" in request.form and request.form["headline"].strip():
                frame = pd.DataFrame({"headline": [request.form["headline"]]})
                predictions, _ = predict_headlines(frame, model_name)
            else:
                uploaded = request.files.get("file")
                if uploaded is None or not uploaded.filename or not uploaded.filename.lower().endswith(".csv"):
                    raise ValueError("Upload a CSV file or enter a headline.")
                try:
                    frame = pd.read_csv(uploaded, encoding="utf-8-sig")
                except UnicodeDecodeError:
                    uploaded.stream.seek(0)
                    try:
                        frame = pd.read_csv(uploaded, encoding="cp1252")
                    except UnicodeDecodeError:
                        uploaded.stream.seek(0)
                        frame = pd.read_csv(uploaded, encoding="latin-1")
                if frame.empty or len(frame) > 10000:
                    raise ValueError("CSV must contain between 1 and 10,000 rows.")
                predictions, _ = predict_headlines(frame, model_name)
            _record_history(predictions, model_name)
            export_id = uuid.uuid4().hex
            with EXPORT_LOCK:
                EXPORTS[export_id] = predictions.copy()
                if len(EXPORTS) > 100:
                    EXPORTS.pop(next(iter(EXPORTS)))
            if model_name == "Logistic Regression":
                for _, row in predictions.iterrows():
                    explanations[row["headline"]] = explain_logistic_prediction(
                        row["headline"], row["sentiment"]
                    )
        except (ValueError, FileNotFoundError, pd.errors.ParserError, UnicodeDecodeError) as error:
            flash(str(error), "error")
        except Exception as error:
            app.logger.exception("Prediction failed")
            flash(f"Prediction failed: {error}", "error")
    history = []
    all_history = []
    if HISTORY_PATH.exists():
        try:
            history_frame = pd.read_csv(HISTORY_PATH)
            all_history = history_frame.to_dict("records")
            history = history_frame.tail(10).iloc[::-1].to_dict("records")
        except (pd.errors.ParserError, UnicodeDecodeError) as error:
            app.logger.error("Could not read prediction history: %s", error)
            flash("Prediction history could not be loaded.", "error")
    dashboard_data = _load_dashboard_data(all_history)
    return render_template(
        "index.html", models=models, predictions=predictions,
        explanations=explanations, history=history,
        export_id=locals().get("export_id"),
        dashboard=dashboard_data,
    )


@app.get("/download")
def download_predictions():
    export_id = request.args.get("id")
    if not export_id:
        flash("Make a prediction before downloading results.", "error")
        return redirect(url_for("index"))
    with EXPORT_LOCK:
        frame = EXPORTS.get(export_id)
        if frame is not None:
            frame = frame.copy()
    if frame is None:
        flash("That prediction export is no longer available. Run the prediction again.", "error")
        return redirect(url_for("index"))
    output = io.StringIO()
    frame.to_csv(output, index=False)
    return Response(
        output.getvalue(), mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=sentiment_predictions.csv"},
    )


@app.get("/report/<path:filename>")
def report(filename: str):
    allowed = {"evaluation.html", "evaluation.txt"}
    if filename not in allowed or not (REPORT_PATH / filename).is_file():
        flash("No evaluation report is available. Train the models first.", "error")
        return redirect(url_for("index"))
    return send_file(REPORT_PATH / filename, as_attachment=filename.endswith(".txt"))


@app.get("/health")
def health():
    return {"status": "ok", "available_models": available_models()}


if __name__ == "__main__":
    app.run(debug=True)
