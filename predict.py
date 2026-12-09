"""Predict spam/ham for one SMS.

Usage:
    python predict.py "Free entry!! Text WIN to 80086 now"
    python predict.py --file example_input.txt
    echo "Are we meeting at 5?" | python predict.py
"""
import argparse
import json
import sys
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).parent / "model.joblib"
LABELS = {0: "ham", 1: "spam"}
_model = None


def load_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("model.joblib not found - run `python train.py` first.")
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_sms(text):
    """Return dict with label and probabilities. Raises TypeError / ValueError on bad input."""
    if not isinstance(text, str):
        raise TypeError(f"Input must be a string, got {type(text).__name__}.")
    text = text.strip()
    if not text:
        raise ValueError("Input SMS is empty.")
    model = load_model()
    proba = model.predict_proba([text])[0]
    classes = [int(c) for c in model.classes_]
    probs = {LABELS[c]: round(float(p), 4) for c, p in zip(classes, proba)}
    label = max(probs, key=probs.get)
    return {"label": label, "probabilities": probs}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="SMS spam predictor")
    ap.add_argument("text", nargs="?", help="SMS text (or use --file / stdin)")
    ap.add_argument("--file", help="Read SMS text from a file")
    a = ap.parse_args()
    if a.file:
        msg = Path(a.file).read_text(encoding="utf-8")
    elif a.text is not None:
        msg = a.text
    elif not sys.stdin.isatty():
        msg = sys.stdin.read()
    else:
        ap.error("Provide SMS text, --file, or pipe via stdin.")
    try:
        print(json.dumps(predict_sms(msg), indent=2))
    except (TypeError, ValueError, FileNotFoundError) as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        sys.exit(1)
