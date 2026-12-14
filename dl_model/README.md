# Model 2: Deep Learning (fine-tuned BERT / MiniLM)

A transformer model, fine-tuned end to end, that suggests arXiv tags from a paper's
title and abstract.

## How it works

1. **Base model:** [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
   a distilled BERT with 6 layers, 384 hidden size and 22M parameters.
2. **Input:** `[CLS] title [SEP] abstract [SEP]`, up to 256 tokens.
3. **Head:** a linear layer on the `[CLS]` representation with one sigmoid output per tag (40 tags).
4. **Training:** all weights fine-tuned with binary cross-entropy, AdamW (lr 5e-5, weight decay 0.01),
   linear warm-up/decay, batch 32, fp16 mixed precision, 4 epochs on an RTX 3050 Laptop GPU (~5 min/epoch).
   The epoch with the best validation micro-F1 is kept.
5. **Threshold:** tags with probability ≥ 0.30 (tuned on the validation set) are suggested;
   the top tag is always returned.

Weights are saved in fp16 (46 MB) and loaded back as fp32, so it runs on any CPU or GPU.

## Files

| File | What it is |
|---|---|
| `train.py` | Fine-tunes the model with per-epoch checkpoints, picks the best epoch and threshold, evaluates on the test set, saves a new version |
| `predict.py` | `BertTagger`: loads a version (default: production) and suggests tags |
| `versions/registry.json` | Which version is in production, with a score summary of every version |
| `versions/vN/model.safetensors` | Fine-tuned weights (fp16), 45 MB |
| `versions/vN/config.json` | Model architecture and tag names |
| `versions/vN/tokenizer.json`, `tokenizer_config.json` | Tokenizer |
| `versions/vN/tagger_config.json` | Tag list, tuned threshold, max length, base model name |
| `versions/vN/version.json` | Hyperparameters, per-epoch history, best epoch, validation and test metrics, date, notes |
| `versions/vN/per_tag.csv` | Precision / recall / F1 for each tag |
| `checkpoints/<run>/` | Training checkpoints, not committed (see below) |

## Checkpoints

After every epoch, training writes to `checkpoints/<run>/`:

- `last.pt`: full training state (model, optimizer, scheduler, AMP scaler, random state, history), used to resume
- `best/`: the model from the epoch with the best validation micro-F1 so far
- `epoch_NN/`: a snapshot of every epoch (only with `--save-every-epoch`)
- `history.json`, `run_config.json`

If training stops, `python dl_model/train.py --resume latest` continues from the last finished
epoch with exactly the same result as an uninterrupted run. `--patience N` stops early after N
epochs without improvement. At the end the best epoch is tested and saved as a new version; it
becomes production only if it beats the current one on validation (`--promote always|if-better|never`).

## Test results (5,231 papers)

| Metric | Score |
|---|---:|
| Micro F1 | 0.627 |
| Macro F1 | 0.528 |
| Precision@1 (top tag correct) | 0.753 |
| Recall@3 (true tags in top 3) | 0.790 |
| Hamming loss | 0.033 |

## Usage

From the project root:

```bash
python dl_model/train.py          # retrain (GPU recommended, ~20 min on an RTX 3050)
python dl_model/train.py --limit 500 --epochs 1   # quick check
python dl_model/train.py --resume latest          # continue an interrupted run
python dl_model/train.py --epochs 10 --patience 2 --notes "longer run"
python manage_versions.py list dl                 # all versions, * = production
```

```python
from dl_model.predict import BertTagger
tagger = BertTagger()          # production version; BertTagger("v2") for a specific one
tagger.suggest("Deep reinforcement learning for robot grasping",
               "We train a robotic arm to grasp unseen objects ...")
# [{'tag': 'cs.RO', 'name': 'Robotics', 'score': 0.66}]
```

## Stack Overflow dataset

The same model is also fine-tuned on Stack Overflow question titles (50 tags). The input is
`[CLS] title [SEP]` (max 64 tokens), and versions go to `versions_stackoverflow/`:

```bash
python dl_model/train.py --dataset stackoverflow --epochs 20 --patience 4 --batch-size 16 --lr 1e-4 --head-lr 1e-3
```

With only ~3,000 training questions, the new classification layer needs a higher learning rate
(`--head-lr`). Otherwise the model stays stuck predicting only the most common tags.
