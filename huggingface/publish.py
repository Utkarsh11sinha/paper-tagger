"""Publish both trained models to the Hugging Face Hub as open-source model repos.

Creates two public model repos under your account:
    <user>/paper-tagger-minilm        Model 2: fine-tuned BERT (MiniLM), loads with `transformers`
    <user>/paper-tagger-tfidf-logreg  Model 1: TF-IDF + Logistic Regression (scikit-learn)

Each gets the model files plus a model card (README.md) with results, tags and usage code.

Usage (from the project root):
    python huggingface/publish.py --user <hf-username> --dry-run   # build only, look at huggingface/build/
    hf auth login                                                   # once; paste a token with "write" access
    python huggingface/publish.py --user <hf-username>             # build and upload
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.config import DL_VERSIONS_DIR, ML_MODEL_FILE, ML_VERSIONS_DIR, ROOT, tag_name  # noqa: E402
from shared.registry import resolve  # noqa: E402

BUILD_DIR = ROOT / "huggingface" / "build"
GITHUB_URL = "https://github.com/Utkarsh11sinha/paper-tagger"
DL_REPO, ML_REPO = "paper-tagger-minilm", "paper-tagger-tfidf-logreg"


def load_info(version_dir: Path) -> dict:
    return json.loads((version_dir / "version.json").read_text(encoding="utf-8"))


def tag_table(labels) -> str:
    rows = "\n".join(f"| `{t}` | {tag_name(t)} |" for t in labels)
    return "| Tag | Subject |\n|---|---|\n" + rows


def results_table(m: dict) -> str:
    return (
        "| Metric | Score |\n|---|---:|\n"
        f"| Micro F1 | {m['micro_f1']:.3f} |\n"
        f"| Macro F1 | {m['macro_f1']:.3f} |\n"
        f"| Precision@1 (top tag correct) | {m['precision@1']:.3f} |\n"
        f"| Recall@3 (true tags in top 3) | {m['recall@3']:.3f} |\n"
        f"| Hamming loss (lower is better) | {m['hamming_loss']:.3f} |"
    )


def model_index(name: str, m: dict) -> str:
    metrics = [("f1", "Micro F1", m["micro_f1"]), ("f1", "Macro F1", m["macro_f1"]),
               ("precision", "Precision@1", m["precision@1"]), ("recall", "Recall@3", m["recall@3"])]
    lines = "\n".join(f"      - type: {t}\n        name: {n}\n        value: {v:.4f}" for t, n, v in metrics)
    return f"""model-index:
- name: {name}
  results:
  - task:
      type: text-classification
      name: Multi-label arXiv subject tagging
    dataset:
      type: arxiv
      name: arXiv papers (title + abstract), 52k papers, 40 subject tags
      split: test
    metrics:
{lines}"""


COMMON_DATA = """## Training data

52,311 recent arXiv papers (title + abstract) collected through the public
[arXiv API](https://info.arxiv.org/help/api/index.html) in November 2026, labelled with their
arXiv categories (primary + cross-lists). The 40 most frequent categories are kept
(avg. 1.78 tags per paper). Split 80/10/10: 41,849 train, 5,231 validation, 5,231 test.
Thank you to arXiv for use of its open access interoperability.

## Limitations

- Only knows the 40 tags below; trained on recent papers, mostly CS, statistics, EESS, quant-ph.
- Predicts arXiv *categories*, not free-form keywords.
- English text only.
"""


def dl_card(user: str, labels, m: dict, cfg: dict) -> str:
    return f"""---
license: mit
language: en
library_name: transformers
pipeline_tag: text-classification
base_model: {cfg['base_model']}
tags:
- multi-label-classification
- arxiv
- scientific-papers
- bert
- minilm
{model_index(DL_REPO, m)}
---

# Paper Tagger: fine-tuned MiniLM

Suggests **arXiv subject tags** (e.g. `cs.CV` Computer Vision, `stat.ML`, `quant-ph`) for a
research paper from its **title and abstract**. Multi-label: a paper can get several tags.

This is [`{cfg['base_model']}`](https://huggingface.co/{cfg['base_model']}) (a 6-layer distilled BERT,
22M parameters) fine-tuned end to end with a sigmoid output per tag. Companion classical model:
[`{user}/{ML_REPO}`](https://huggingface.co/{user}/{ML_REPO}). Code, training scripts and a web
demo: [GitHub]({GITHUB_URL}).

## Usage

```python
from transformers import pipeline

tagger = pipeline("text-classification", model="{user}/{DL_REPO}", top_k=None)

title = "Deep reinforcement learning for robot grasping"
abstract = "We train a robotic arm to grasp unseen objects using deep reinforcement learning ..."

scores = tagger({{"text": title, "text_pair": abstract}})
tags = [s for s in scores if s["score"] >= {cfg['threshold']}] or scores[:1]
print(tags)   # e.g. [{{'label': 'cs.RO', 'score': 0.66}}]
```

Input is encoded as `[CLS] title [SEP] abstract [SEP]` (max {cfg['max_len']} tokens). Scores are
independent sigmoid probabilities; the decision threshold **{cfg['threshold']}** was tuned on the
validation set. Always keep at least the top tag.

## Results (test set, 5,231 papers)

{results_table(m)}

The TF-IDF + Logistic Regression companion model scores higher on this task (micro F1 0.666);
see the GitHub repo for the full comparison.

## Training

- Base model: `{cfg['base_model']}`
- Loss: binary cross-entropy over 40 tags; AdamW, lr 5e-5, weight decay 0.01, linear warm-up/decay
- Batch 32, max length {cfg['max_len']}, fp16 mixed precision, 4 epochs (best epoch by validation micro F1)
- Hardware: one NVIDIA RTX 3050 Laptop GPU (~5 min per epoch)
- Weights stored in fp16 (46 MB)

{COMMON_DATA}
## Tags

{tag_table(labels)}
"""


def ml_card(user: str, labels, m: dict, threshold: float) -> str:
    return f"""---
license: mit
language: en
library_name: sklearn
pipeline_tag: text-classification
tags:
- multi-label-classification
- arxiv
- scientific-papers
- tf-idf
- logistic-regression
- scikit-learn
{model_index(ML_REPO, m)}
---

# Paper Tagger: TF-IDF + Logistic Regression

Suggests **arXiv subject tags** (e.g. `cs.CV` Computer Vision, `stat.ML`, `quant-ph`) for a
research paper from its **title and abstract**. Multi-label: a paper can get several tags.

A classical, fast (milliseconds on CPU) and small (8 MB) model: TF-IDF features (50,000 word
uni- and bi-grams) and one Logistic Regression per tag. Companion deep-learning model:
[`{user}/{DL_REPO}`](https://huggingface.co/{user}/{DL_REPO}). Code, training scripts and a
web demo: [GitHub]({GITHUB_URL}).

## Usage

```python
import re
import joblib
from huggingface_hub import hf_hub_download

bundle = joblib.load(hf_hub_download("{user}/{ML_REPO}", "tfidf_logreg.joblib"))
vectorizer, clf, labels, threshold = (bundle[k] for k in ("vectorizer", "clf", "labels", "threshold"))

def clean(text):  # same preprocessing as in training
    return re.sub(r"\\s+", " ", re.sub(r"\\$[^$]*\\$", " ", text)).strip()

title = "Deep reinforcement learning for robot grasping"
abstract = "We train a robotic arm to grasp unseen objects using deep reinforcement learning ..."

probs = clf.predict_proba(vectorizer.transform([f"{{clean(title)}}. {{clean(abstract)}}"]))[0]
ranked = sorted(zip(labels, probs), key=lambda x: -x[1])
tags = [(t, round(p, 2)) for t, p in ranked if p >= threshold] or ranked[:1]
print(tags)   # e.g. [('cs.RO', 1.0), ('cs.LG', 0.39)]
```

Requires `scikit-learn` (trained with 1.9) and `joblib`. The decision threshold
**{threshold}** was tuned on the validation set. The file is a pickle: only load model files
from sources you trust.

## Results (test set, 5,231 papers)

{results_table(m)}

## Training

- `TfidfVectorizer(ngram_range=(1, 2), max_features=50000, min_df=2, max_df=0.9, sublinear_tf=True, stop_words="english")`
- `OneVsRestClassifier(LogisticRegression(C=4, solver="liblinear"))`, C chosen from {{1, 4, 10}} on validation
- Trains in ~1 minute on a laptop CPU

{COMMON_DATA}
## Tags

{tag_table(labels)}
"""


def build(user: str, ml_version: str | None = None, dl_version: str | None = None) -> dict:
    """Package the chosen versions (default: production) for upload."""
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
    dl_src, ml_src = resolve(DL_VERSIONS_DIR, dl_version), resolve(ML_VERSIONS_DIR, ml_version)
    cfg = json.loads((dl_src / "tagger_config.json").read_text(encoding="utf-8"))
    labels = cfg["labels"]

    dl = BUILD_DIR / DL_REPO
    shutil.copytree(dl_src, dl)
    (dl / "per_tag.csv").rename(dl / "per_tag_results.csv")
    dl_info = load_info(dl_src)
    (dl / "README.md").write_text(dl_card(user, labels, dl_info["test_metrics"], cfg) + version_note(dl_info),
                                  encoding="utf-8")

    ml = BUILD_DIR / ML_REPO
    ml.mkdir(parents=True)
    shutil.copy2(ml_src / ML_MODEL_FILE, ml / ML_MODEL_FILE)
    shutil.copy2(ml_src / "per_tag.csv", ml / "per_tag_results.csv")
    shutil.copy2(ml_src / "version.json", ml / "version.json")
    ml_info = load_info(ml_src)
    (ml / "README.md").write_text(ml_card(user, labels, ml_info["test_metrics"], ml_info["threshold"])
                                  + version_note(ml_info), encoding="utf-8")
    return {f"{user}/{DL_REPO}": dl, f"{user}/{ML_REPO}": ml}


def version_note(info: dict) -> str:
    return (f"\n## Version\n\nThis upload is project model version **{info['version']}** "
            f"(created {info['created'][:10]}). Full training details are in `version.json`.\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True, help="your Hugging Face username")
    ap.add_argument("--dry-run", action="store_true", help="only build huggingface/build/, upload nothing")
    ap.add_argument("--private", action="store_true", help="create the repos as private")
    ap.add_argument("--ml-version", help="version to upload (default: production)")
    ap.add_argument("--dl-version", help="version to upload (default: production)")
    args = ap.parse_args()

    repos = build(args.user, args.ml_version, args.dl_version)
    for repo, folder in repos.items():
        size = sum(f.stat().st_size for f in folder.iterdir()) / 1e6
        print(f"Built {folder.relative_to(ROOT)}  ({size:.1f} MB)  ->  {repo}")
    if args.dry_run:
        print("\nDry run: nothing uploaded. Check the README.md files in huggingface/build/.")
        return

    from huggingface_hub import HfApi
    api = HfApi()
    for repo, folder in repos.items():
        api.create_repo(repo, repo_type="model", private=args.private, exist_ok=True)
        version = json.loads((folder / "version.json").read_text(encoding="utf-8"))["version"]
        api.upload_folder(folder_path=str(folder), repo_id=repo, repo_type="model",
                          commit_message=f"Upload model version {version}")
        print(f"Published https://huggingface.co/{repo}")


if __name__ == "__main__":
    main()
