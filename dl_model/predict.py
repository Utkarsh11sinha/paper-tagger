"""Model 2 inference: load a version of the fine-tuned BERT (MiniLM) model and suggest tags."""
import json

import numpy as np

from shared.common import clean_text, get_device, select_tags, strips_math
from shared.config import DEFAULT_DATASET, dl_versions_dir
from shared.registry import load_registry, resolve


class BertTagger:
    name = "Fine-tuned BERT"

    def __init__(self, version: str | None = None, dataset: str = DEFAULT_DATASET):
        """version: "v1", "v2", ..., "latest", or None for the production version."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        path = resolve(dl_versions_dir(dataset), version)
        self.version, self.dataset = path.name, dataset
        cfg = json.loads((path / "tagger_config.json").read_text(encoding="utf-8"))
        self.labels, self.threshold, self.max_len = cfg["labels"], cfg["threshold"], cfg["max_len"]
        self.strip_math = strips_math(cfg.get("dataset", DEFAULT_DATASET))
        self.pair_input = cfg.get("pair_input", True)
        self.name = f"Fine-tuned {cfg['base_model'].split('/')[-1]}"
        self.torch = torch
        self.device = get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        # Weights are stored in fp16 to halve the file size; run in fp32 for portability.
        self.model = AutoModelForSequenceClassification.from_pretrained(path).float().to(self.device).eval()

    def predict_proba(self, title: str, abstract: str = "") -> np.ndarray:
        title, abstract = clean_text(title, self.strip_math), clean_text(abstract, self.strip_math)
        if self.pair_input:      # trained on [CLS] title [SEP] abstract [SEP]
            args = (title, abstract)
        else:                    # trained on titles only; any extra text is appended
            args = (f"{title} {abstract}".strip(),)
        enc = self.tokenizer(*args, truncation="longest_first",
                             max_length=self.max_len, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            logits = self.model(**enc).logits
        return self.torch.sigmoid(logits.float())[0].cpu().numpy()

    def suggest(self, title, abstract="", top_k=5, threshold=None):
        thr = self.threshold if threshold is None else threshold
        return select_tags(self.predict_proba(title, abstract), self.labels, thr, top_k)


def is_trained(dataset: str = DEFAULT_DATASET) -> bool:
    return bool(load_registry(dl_versions_dir(dataset)).get("production"))
