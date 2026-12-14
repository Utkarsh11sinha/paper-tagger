"""Helpers shared by the training scripts, the tagger and the app."""
import json
import re

import numpy as np
import pandas as pd

from shared.config import DEFAULT_DATASET, DATASETS, processed_dir

_MATH_RE = re.compile(r"\$[^$]*\$")
_WS_RE = re.compile(r"\s+")


def clean_text(text: str, strip_math: bool = True) -> str:
    """Light cleaning: drop inline LaTeX math (papers only), collapse whitespace."""
    text = str(text or "")
    if strip_math:
        text = _MATH_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def combine(title: str, abstract: str, strip_math: bool = True) -> str:
    """Single text field used by the TF-IDF model."""
    title, abstract = clean_text(title, strip_math), clean_text(abstract, strip_math)
    return f"{title}. {abstract}" if abstract else title


def get_device():
    """NVIDIA GPU -> Apple Silicon GPU -> CPU."""
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp_context(device, enabled: bool):
    """fp16 autocast on CUDA only; a no-op everywhere else."""
    import contextlib
    import torch
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def strips_math(dataset: str = DEFAULT_DATASET) -> bool:
    return DATASETS[dataset]["strip_math"]


def load_split(name: str, dataset: str = DEFAULT_DATASET) -> pd.DataFrame:
    path = processed_dir(dataset) / f"{name}.jsonl"
    if not path.exists():
        script = "prepare_data.py" if dataset == "arxiv" else f"prepare_{dataset}.py"
        raise SystemExit(f"{path} not found. Run data_prep/{script} first.")
    df = pd.read_json(path, lines=True, dtype={"title": str, "abstract": str})
    if "abstract" not in df:
        df["abstract"] = ""
    df["abstract"] = df["abstract"].fillna("")
    return df


def load_labels(dataset: str = DEFAULT_DATASET) -> list:
    return json.loads((processed_dir(dataset) / "labels.json").read_text(encoding="utf-8"))


def binarize(tag_lists, labels) -> np.ndarray:
    index = {t: i for i, t in enumerate(labels)}
    y = np.zeros((len(tag_lists), len(labels)), dtype=np.float32)
    for row, tags in enumerate(tag_lists):
        for t in tags:
            if t in index:
                y[row, index[t]] = 1.0
    return y


def select_tags(probs, labels, threshold, top_k):
    """Tags above the threshold, best first, capped at top_k; never empty."""
    from shared.config import tag_name
    order = np.argsort(-probs)
    chosen = [i for i in order[:top_k] if probs[i] >= threshold] or [order[0]]
    return [{"tag": labels[i], "name": tag_name(labels[i]), "score": float(probs[i])} for i in chosen]
