"""Model 1 inference: load a version of the TF-IDF + Logistic Regression model and suggest tags."""
import numpy as np

from shared.common import combine, select_tags, strips_math
from shared.config import DEFAULT_DATASET, ML_MODEL_FILE, ml_versions_dir
from shared.registry import load_registry, resolve


class MLTagger:
    name = "TF-IDF + Logistic Regression"

    def __init__(self, version: str | None = None, dataset: str = DEFAULT_DATASET):
        """version: "v1", "v2", ..., "latest", or None for the production version."""
        import joblib
        path = resolve(ml_versions_dir(dataset), version)
        self.version, self.dataset = path.name, dataset
        bundle = joblib.load(path / ML_MODEL_FILE)
        self.vectorizer, self.clf = bundle["vectorizer"], bundle["clf"]
        self.labels, self.threshold = bundle["labels"], bundle["threshold"]
        self.strip_math = strips_math(bundle.get("dataset", DEFAULT_DATASET))

    def predict_proba(self, title: str, abstract: str = "") -> np.ndarray:
        text = combine(title, abstract, self.strip_math)
        return self.clf.predict_proba(self.vectorizer.transform([text]))[0]

    def suggest(self, title, abstract="", top_k=5, threshold=None):
        thr = self.threshold if threshold is None else threshold
        return select_tags(self.predict_proba(title, abstract), self.labels, thr, top_k)


def is_trained(dataset: str = DEFAULT_DATASET) -> bool:
    return bool(load_registry(ml_versions_dir(dataset)).get("production"))
