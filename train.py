"""SMS Spam Detection - training script.

Usage:
    python train.py                       # downloads dataset from UCI if missing
    python train.py --data path/to/SMSSpamCollection
"""
import argparse
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (make_scorer, ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

SEED = 42
ROOT = Path(__file__).parent
DATA_DIR, FIG_DIR, OUT_DIR = ROOT / "data", ROOT / "figures", ROOT / "outputs"
DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
LABEL_MAP = {"ham": 0, "spam": 1}  # spam is the positive (minority) class


def get_data_file(user_path):
    if user_path:
        return Path(user_path)
    f = DATA_DIR / "SMSSpamCollection"
    if not f.exists():
        print(f"Downloading dataset from {DATA_URL} ...")
        raw = urllib.request.urlopen(DATA_URL, timeout=60).read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            f.write_bytes(z.read("SMSSpamCollection"))
    return f


def mask_sensitive(text):
    """Mask phone numbers / long digit runs, URLs and emails in displayed examples."""
    text = re.sub(r"https?://\S+|www\.\S+", "<URL>", text)
    text = re.sub(r"\S+@\S+\.\S+", "<EMAIL>", text)
    text = re.sub(r"\+?\d[\d\s\-]{6,}\d", "<NUM>", text)
    return text


def make_pipeline(clf):
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2,
                                  sublinear_tf=True)),
        ("clf", clf),
    ])


def main(args):
    for d in (DATA_DIR, FIG_DIR, OUT_DIR):
        d.mkdir(exist_ok=True)

    # ------------------------------------------------------------ Task 1: EDA
    df = pd.read_csv(get_data_file(args.data), sep="\t", header=None,
                     names=["label", "text"], quoting=3, encoding="utf-8",
                     keep_default_na=False)
    print(f"Raw shape: {df.shape}")
    print("Raw label values:", df["label"].value_counts().to_dict())
    assert set(df["label"].unique()) <= set(LABEL_MAP), "Unexpected label values"
    df["y"] = df["label"].map(LABEL_MAP)  # verified mapping: ham=0, spam=1

    df["text"] = df["text"].astype(str).str.strip()
    n_empty = int((df["text"] == "").sum())
    n_dup = int(df.duplicated("text").sum())
    # conflicting labels = same exact text labelled both ham and spam
    conflict = df.groupby("text")["y"].nunique()
    n_conflict = int((conflict > 1).sum())
    print(f"Empty messages: {n_empty} | exact-duplicate rows: {n_dup} | "
          f"texts with conflicting labels: {n_conflict}")

    # Policy: drop empty; drop texts with conflicting labels entirely;
    # keep the first copy of every remaining exact duplicate. Done BEFORE splitting
    # so identical messages can never appear in both train and test.
    df = df[df["text"] != ""]
    df = df[~df["text"].isin(conflict[conflict > 1].index)]
    df = df.drop_duplicates("text", keep="first").reset_index(drop=True)
    print(f"Clean shape: {df.shape}")

    df["length"] = df["text"].str.len()
    df["words"] = df["text"].str.split().str.len()
    stats = df.groupby("label")["length"].agg(["count", "mean", "median", "std"]).round(2)
    print("\nMessage length (characters) by class:\n", stats)
    stats.to_csv(OUT_DIR / "length_stats_by_class.csv")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    counts = df["label"].value_counts()
    ax[0].bar(counts.index, counts.values, color=["#4c78a8", "#e45756"])
    for i, v in enumerate(counts.values):
        ax[0].text(i, v, f"{v}\n({v / len(df):.1%})", ha="center", va="bottom")
    ax[0].set_title("Class balance (after cleaning)")
    for lab, c in [("ham", "#4c78a8"), ("spam", "#e45756")]:
        ax[1].hist(df.loc[df.label == lab, "length"], bins=40, alpha=.6, label=lab,
                   color=c, density=True)
    ax[1].set_title("Message length distribution"); ax[1].set_xlabel("characters")
    ax[1].legend()
    ax[2].boxplot([df.loc[df.label == l, "length"] for l in ("ham", "spam")],
                  tick_labels=["ham", "spam"])
    ax[2].set_title("Length by class")
    plt.tight_layout(); plt.savefig(FIG_DIR / "eda.png", dpi=130); plt.close()

    # ------------------------------------------------- Task 2: split
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["y"], test_size=0.20, stratify=df["y"], random_state=SEED)
    assert not set(X_train) & set(X_test), "Train/test overlap!"
    print(f"\nTrain {len(X_train)} | Test {len(X_test)} | "
          f"spam rate train {y_train.mean():.3f} test {y_test.mean():.3f}")

    # ------------------------------------------------- Task 3: models + CV
    models = {
        "Dummy (most_frequent)": make_pipeline(DummyClassifier(strategy="most_frequent")),
        "Multinomial NB": make_pipeline(MultinomialNB(alpha=0.1)),
        "Logistic Regression": make_pipeline(
            LogisticRegression(C=10, class_weight="balanced", max_iter=2000,
                               random_state=SEED)),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"accuracy": "accuracy",
               "precision_spam": make_scorer(precision_score, zero_division=0),
               "recall_spam": "recall",
               "f1_spam": "f1"}
    rows = []
    for name, pipe in models.items():
        # TF-IDF lives inside the pipeline -> re-fit on each CV training fold only
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        row = {"model": name}
        for m in scoring:
            row[f"{m}_mean"] = res[f"test_{m}"].mean()
            row[f"{m}_std"] = res[f"test_{m}"].std()
        rows.append(row)
    cv_df = pd.DataFrame(rows).round(4)
    cv_df.to_csv(OUT_DIR / "cv_results.csv", index=False)
    print("\n5-fold CV results (train set only):\n", cv_df.to_string(index=False))

    # Selection: best CV spam-F1 among real models (dummy excluded)
    best_name = cv_df[~cv_df.model.str.startswith("Dummy")] \
        .sort_values("f1_spam_mean", ascending=False).iloc[0]["model"]
    print(f"\nSelected model (best CV spam F1): {best_name}")

    # ------------------------------------------------- Task 4: test evaluation
    summary = {}
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        p = pipe.predict(X_test)
        summary[name] = {
            "accuracy": accuracy_score(y_test, p),
            "precision_spam": precision_score(y_test, p, zero_division=0),
            "recall_spam": recall_score(y_test, p),
            "f1_spam": f1_score(y_test, p),
        }
    pd.DataFrame(summary).T.round(4).to_csv(OUT_DIR / "test_results_all_models.csv")

    final = models[best_name]
    pred = final.predict(X_test)
    proba = final.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, pred)
    tn, fp, fn, tp = cm.ravel()
    metrics = {**summary[best_name], "selected_model": best_name,
               "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
               "n_train": int(len(X_train)), "n_test": int(len(X_test))}
    print(f"\nFINAL TEST METRICS ({best_name})")
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_test, pred, target_names=["ham", "spam"]))
    (OUT_DIR / "final_metrics.json").write_text(json.dumps(metrics, indent=2))

    ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"]).plot(cmap="Blues")
    plt.title(f"Test confusion matrix - {best_name}")
    plt.savefig(FIG_DIR / "confusion_matrix.png", dpi=130); plt.close()

    err = pd.DataFrame({"text": X_test.values, "true": y_test.values,
                        "pred": pred, "p_spam": proba.round(3)})
    err = err[err.true != err.pred].copy()
    err["error_type"] = np.where(err.pred == 1, "false_positive (ham blocked)",
                                 "false_negative (spam allowed)")
    err["text"] = err["text"].map(mask_sensitive)
    err.to_csv(OUT_DIR / "misclassified_masked.csv", index=False)
    print(f"\nMisclassified examples (masked) - total {len(err)}:")
    for et, g in err.groupby("error_type"):
        print(f"\n[{et}]")
        for _, r in g.head(3).iterrows():
            print(f"  p_spam={r.p_spam:.2f} | {r.text[:160]}")

    # ------------------------------------------------- Task 5: serialize
    joblib.dump(final, ROOT / "model.joblib")
    print("\nSaved full TF-IDF + model pipeline to model.joblib")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="Path to SMSSpamCollection (tab-delimited). "
                                   "If omitted, it is downloaded from UCI.")
    main(ap.parse_args())
