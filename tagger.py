"""Load the trained models (used by app.py, api.py and suggest_tags.py)."""
from dl_model import predict as dl_predict
from ml_model import predict as ml_predict
from shared.config import DEFAULT_DATASET, ENABLED_MODELS, MODEL_KEYS  # noqa: F401  (MODEL_KEYS re-exported)


def load_tagger(key: str, version: str | None = None, dataset: str = DEFAULT_DATASET):
    """key: "ml" or "dl"; version: "v1", "v2", ..., "latest", or None for production."""
    if key == "ml":
        return ml_predict.MLTagger(version, dataset)
    if key == "dl":
        return dl_predict.BertTagger(version, dataset)
    raise ValueError(f"unknown model '{key}' (use 'ml' or 'dl')")


def is_trained(key: str, dataset: str = DEFAULT_DATASET) -> bool:
    return (ml_predict if key == "ml" else dl_predict).is_trained(dataset)


def load_available(ml_version: str | None = None, dl_version: str | None = None, dataset: str = DEFAULT_DATASET):
    """Return {"ml": MLTagger, "dl": BertTagger} for the models that have a trained version
    (and are enabled by TAGGER_MODELS, if that is set)."""
    taggers = {}
    if "ml" in ENABLED_MODELS and (ml_version or ml_predict.is_trained(dataset)):
        taggers["ml"] = ml_predict.MLTagger(ml_version, dataset)
    if "dl" in ENABLED_MODELS and (dl_version or dl_predict.is_trained(dataset)):
        taggers["dl"] = dl_predict.BertTagger(dl_version, dataset)
    return taggers
