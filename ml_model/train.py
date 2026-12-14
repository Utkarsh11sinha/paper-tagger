"""Model 1 (classical ML): TF-IDF + one-vs-rest Logistic Regression.

Each tag gets its own binary logistic regression on TF-IDF word uni/bi-grams.
The regularisation strength C and the decision threshold are tuned on the
validation split; the final scores are reported on the test split.

The result is saved as the next version (ml_model/versions/vN/, or
ml_model/versions_<dataset>/vN/ for other datasets). It becomes the production version
only if it beats the current one on validation micro-F1 (see --promote).

Usage:
    python ml_model/train.py
    python ml_model/train.py --dataset stackoverflow
    python ml_model/train.py --c-grid 2 5 10 20 --notes "wider C search"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `python <folder>/<script>.py`

import argparse
import tempfile
import time

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier

from shared.common import binarize, combine, load_labels, load_split, strips_math
from shared.config import DATASETS, DEFAULT_DATASET, ML_MODEL_FILE, ml_versions_dir, tag_name
from shared.metrics import evaluate, per_tag_table, predict_from_probs, print_metrics, tune_threshold
from shared.registry import describe_promotion, register


# Keeps programming tokens whole: c#, c++, .net -> net, asp.net, node.js, objective-c.
# The default pattern would drop "c#" and "c++" completely (single letters are ignored).
CODE_TOKEN_PATTERN = r"(?u)\b\w[\w#+.\-]*[\w#+]|\b\w\b"


def texts(df, strip_math):
    return [combine(t, a, strip_math) for t, a in zip(df["title"], df["abstract"], strict=True)]


def top_terms(vectorizer, clf, labels, n=12):
    vocab = np.array(vectorizer.get_feature_names_out())
    lines = []
    for tag, est in zip(labels, clf.estimators_, strict=True):
        if not hasattr(est, "coef_"):
            continue
        best = np.argsort(est.coef_[0])[::-1][:n]
        lines.append(f"{tag} ({tag_name(tag)}): " + ", ".join(vocab[best]))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=list(DATASETS), default=DEFAULT_DATASET)
    ap.add_argument("--c-grid", type=float, nargs="+", default=[1.0, 4.0, 10.0])
    ap.add_argument("--max-features", type=int, default=50_000)
    ap.add_argument("--promote", choices=["if-better", "always", "never"], default="if-better",
                    help="when to make the new version the production version")
    ap.add_argument("--notes", default="", help="free-text note stored with the version")
    args = ap.parse_args()
    t_start = time.time()

    dataset, strip_math = args.dataset, strips_math(args.dataset)
    versions_dir = ml_versions_dir(dataset)
    labels = load_labels(dataset)
    train, val, test = (load_split(s, dataset) for s in ("train", "val", "test"))
    y_train, y_val, y_test = (binarize(d["tags"], labels) for d in (train, val, test))
    print(f"Dataset: {DATASETS[dataset]['title']}")
    print(f"{len(train)} train / {len(val)} val / {len(test)} test texts, {len(labels)} tags")

    token_pattern = CODE_TOKEN_PATTERN if dataset == "stackoverflow" else r"(?u)\b\w\w+\b"
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_df=0.9, max_features=args.max_features,
        sublinear_tf=True, stop_words="english", strip_accents="unicode", token_pattern=token_pattern,
    )
    x_train = vectorizer.fit_transform(texts(train, strip_math))
    x_val, x_test = vectorizer.transform(texts(val, strip_math)), vectorizer.transform(texts(test, strip_math))
    # Parallel workers get read-only copies of large matrices; sort indices up front so
    # scikit-learn never needs to modify them in place.
    for x in (x_train, x_val, x_test):
        x.sort_indices()
    print(f"TF-IDF vocabulary: {len(vectorizer.vocabulary_)} features")

    best, trials = None, []
    for c in args.c_grid:
        t0 = time.time()
        clf = OneVsRestClassifier(LogisticRegression(C=c, solver="liblinear", max_iter=1000), n_jobs=-1)
        clf.fit(x_train, y_train)
        p_val = clf.predict_proba(x_val)
        thr = tune_threshold(y_val, p_val)
        f1 = f1_score(y_val, predict_from_probs(p_val, thr), average="micro", zero_division=0)
        print(f"  C={c:<6} val micro-F1={f1:.4f}  threshold={thr}  ({time.time() - t0:.1f}s)")
        trials.append({"C": c, "val_micro_f1": round(float(f1), 4), "val_threshold": thr})
        if best is None or f1 > best[0]:
            best = (f1, c, thr, clf)

    best_val_f1, best_c, threshold, clf = best
    print(f"Best C={best_c}, threshold={threshold}")

    p_test = clf.predict_proba(x_test)
    metrics = evaluate(y_test, p_test, threshold)
    print_metrics("TF-IDF + Logistic Regression (test)", metrics)
    terms = top_terms(vectorizer, clf, labels)
    per_tag = per_tag_table(y_test, p_test, threshold, labels)

    # Keep the saved file small: stop_words_ lists every pruned n-gram and is not
    # needed for prediction; float32 weights are plenty.
    vectorizer.stop_words_ = None
    for est in clf.estimators_:
        if hasattr(est, "coef_"):
            est.coef_ = est.coef_.astype(np.float32)
            est.intercept_ = est.intercept_.astype(np.float32)
    # Save as a new version.
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / "model"
        staged.mkdir()
        joblib.dump({"vectorizer": vectorizer, "clf": clf, "labels": labels, "threshold": threshold,
                     "dataset": dataset},
                    staged / ML_MODEL_FILE, compress=9)
        per_tag.to_csv(staged / "per_tag.csv", index=False, float_format="%.4f")
        (staged / "top_terms.txt").write_text(terms, encoding="utf-8")
        info = {
            "model": "TF-IDF + OneVsRest LogisticRegression",
            "dataset": dataset,
            "hyperparameters": {"C": best_c, "c_grid": args.c_grid, "max_features": args.max_features,
                                "ngram_range": [1, 2], "min_df": 2, "max_df": 0.9, "sublinear_tf": True,
                                "token_pattern": token_pattern, "solver": "liblinear"},
            "trials": trials,
            "threshold": threshold,
            "val_metrics": {"micro_f1": float(best_val_f1), "threshold": threshold},
            "test_metrics": {k: float(v) for k, v in metrics.items()},
            "data": {"dataset": dataset, "train_papers": len(train), "val_papers": len(val),
                     "test_papers": len(test), "tags": len(labels)},
            "training_minutes": round((time.time() - t_start) / 60, 1),
            "notes": args.notes,
        }
        name, promoted = register(versions_dir, staged, info, promote=args.promote)

    size = (versions_dir / name / ML_MODEL_FILE).stat().st_size / 1e6
    print()
    print(describe_promotion(name, promoted, versions_dir))
    print(f"Version folder: {versions_dir / name}  (model file {size:.1f} MB)")


if __name__ == "__main__":
    main()
