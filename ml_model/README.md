# Model 1: Machine Learning (TF-IDF + Logistic Regression)

A classical machine-learning model that suggests arXiv tags from a paper's title and abstract.

## How it works

1. **TF-IDF features:** the title and abstract become a vector of 50,000 weighted
   words and word pairs (uni- and bi-grams, English stop words removed, sublinear TF).
2. **One-vs-rest Logistic Regression:** one binary classifier per tag (40 tags), each
   giving the probability that the tag applies.
3. **Threshold:** tags with probability ≥ 0.25 (tuned on the validation set) are
   suggested; the top tag is always returned.

Regularisation strength `C` was chosen from {1, 4, 10} on the validation set (best: 4).

## Files

| File | What it is |
|---|---|
| `train.py` | Trains the model, tunes `C` and the threshold, evaluates on the test set, saves a new version |
| `predict.py` | `MLTagger`: loads a version (default: production) and suggests tags |
| `versions/registry.json` | Which version is in production, with a score summary of every version |
| `versions/vN/tfidf_logreg.joblib` | Trained model (vectorizer + 40 classifiers + threshold), 8 MB |
| `versions/vN/version.json` | Settings, `C` trials, validation and test metrics, date, notes |
| `versions/vN/per_tag.csv` | Precision / recall / F1 for each tag |
| `versions/vN/top_terms.txt` | The most indicative words for each tag (explains the model) |

Each training run creates a new version. It becomes production only if its validation
micro-F1 beats the current production version (`--promote always|if-better|never`).

## Test results (5,231 papers)

| Metric | Score |
|---|---:|
| Micro F1 | 0.666 |
| Macro F1 | 0.650 |
| Precision@1 (top tag correct) | 0.820 |
| Recall@3 (true tags in top 3) | 0.849 |
| Hamming loss | 0.031 |

## Usage

From the project root:

```bash
python ml_model/train.py --notes "what changed"   # retrain -> new version (a few minutes on CPU)
python manage_versions.py list ml                    # all versions, * = production
```

```python
from ml_model.predict import MLTagger
tagger = MLTagger()            # production version; MLTagger("v2") for a specific one
tagger.suggest("Deep reinforcement learning for robot grasping",
               "We train a robotic arm to grasp unseen objects ...")
# [{'tag': 'cs.RO', 'name': 'Robotics', 'score': 1.0}, {'tag': 'cs.LG', ...}]
```

## Stack Overflow dataset

The same model is also trained on Stack Overflow question titles (50 tags):
`python ml_model/train.py --dataset stackoverflow`. Versions go to `versions_stackoverflow/`.
For this dataset the tokenizer keeps programming names whole (`c#`, `c++`, `asp.net-mvc`, `node.js`),
which the default TF-IDF tokenizer would drop or split.
