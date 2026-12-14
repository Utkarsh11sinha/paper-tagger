# Research Paper Tagger

Suggests arXiv subject tags (e.g. `cs.CV` Computer Vision, `stat.ML`, `quant-ph`)
for a paper from its **title + abstract**. It is a multi-label NLP problem: one paper
can get several tags, each with a confidence score.

Use it three ways: a **REST API** (FastAPI), a **web app** (Streamlit), or the **command line**.
Open source under the [MIT license](LICENSE): free to use, modify and share.

Two models are trained on the same data and compared:

| | Model 1: Machine Learning | Model 2: Deep Learning |
|---|---|---|
| Text representation | TF-IDF word uni+bi-grams (50k features) | Contextual embeddings from MiniLM, a distilled BERT (`[CLS] title [SEP] abstract [SEP]`) |
| Classifier | One-vs-rest Logistic Regression (one per tag) | Fine-tuned transformer + linear layer, sigmoid per tag, BCE loss |
| Tuning | `C` grid search + decision threshold on validation | Best epoch + decision threshold on validation |
| Parameters | ~2M weights | 22M |
| Size on disk | 8 MB | 46 MB (fp16) |
| Folder | [`ml_model/`](ml_model/) | [`dl_model/`](dl_model/) |

### Test results (5,231 papers, production version v1 of each model)

| Metric | ML: TF-IDF + LogReg | DL: fine-tuned MiniLM |
|---|---:|---:|
| Micro F1 | **0.666** | 0.627 |
| Macro F1 | **0.650** | 0.528 |
| Precision@1 (top tag correct) | **0.820** | 0.753 |
| Recall@3 (true tags in top 3) | **0.849** | 0.790 |
| Hamming loss (lower is better) | **0.031** | 0.033 |

Full table: [`reports/comparison.md`](reports/comparison.md). Each model folder has its own README with details.

### Second dataset: Stack Overflow questions

The same two models were also trained on **Stack Overflow question titles** → programming tags
(`python`, `c#`, `jquery`, `mysql`, …): 3,847 questions, 50 tags, split 3,079 / 384 / 384.
Choose it with `dataset: "stackoverflow"` in the API, the *Dataset* switch in the web app, or
`--dataset stackoverflow` on the command line.

| Metric (test, 384 questions) | ML: TF-IDF + LogReg | DL: fine-tuned MiniLM |
|---|---:|---:|
| Micro F1 | 0.537 | **0.617** |
| Macro F1 | 0.458 | **0.555** |
| Precision@1 (top tag correct) | 0.625 | **0.716** |
| Recall@3 (true tags in top 3) | 0.657 | **0.750** |
| Hamming loss (lower is better) | 0.025 | **0.022** |

Here BERT wins. Titles are short (about 8 words), so the ML model sees few words it knows
(a 2,362-word vocabulary), while BERT's pretraining helps it understand words it never saw in training.
Full table: [`reports/comparison_stackoverflow.md`](reports/comparison_stackoverflow.md).

**The trained models are included in this repo** (`ml_model/versions/` and `dl_model/versions/`),
so you can use them right after cloning. They run on any computer (Windows, macOS, Linux) without a GPU.

---

## Quick start (any computer, no GPU needed)

Requires Python 3.10 or newer.

**Windows (PowerShell)**
```powershell
git clone https://github.com/Utkarsh11sinha/paper-tagger.git
cd paper-tagger
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux**
```bash
git clone https://github.com/Utkarsh11sinha/paper-tagger.git
cd paper-tagger
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then start whichever you need:

| What | Command | Open |
|---|---|---|
| REST API | `uvicorn api:app --host 0.0.0.0 --port 8000` | http://localhost:8000/docs |
| Web app | `streamlit run app.py` | http://localhost:8501 |
| Command line | `python suggest_tags.py --title "..." --abstract "..."` | prints tags |

### Web app: Single, Batch and Models

Pick **Research paper** or **Programming question** at the top of the page, then:

- **Single** tab: type a title (and an abstract for papers) and press **Enter**, or click one of the
  example buttons. Each model shows its top tag and confidence, tags both models agree on are
  highlighted, and a chart compares the two models' confidence for every tag. Recent searches are kept.
- **Batch** tab: tag up to 2,000 at once. Upload a CSV with a `title` column (optionally `abstract`),
  or paste one title per line, click **Tag all**, then **Download results (CSV)**. If the CSV also has
  the real tags (a `tags` column, or the Stack Overflow export format `post_id, tag_name, title`),
  the app shows how often each model's top tag was correct. Search and filter the results, and see a chart
  of the most common tags. About 20 seconds for 2,000 questions on a CPU.
- **Models** tab: the test-set scores of both models as a chart and a table.

Settings (number of tags, confidence threshold, chart on/off) are in the sidebar, which starts closed:
open it with the **»** button at the top left.

---

## REST API (FastAPI)

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

Interactive documentation (try every endpoint in the browser): **http://localhost:8000/docs**

| Method | Endpoint | What it does |
|---|---|---|
| `POST` | `/predict` | Tags for one paper or question |
| `POST` | `/predict/batch` | Tags for up to 32 papers or questions |
| `GET` | `/datasets` | The two datasets (`arxiv`, `stackoverflow`) and their trained models |
| `GET` | `/tags?dataset=…` | The tags the models know (40 for arxiv, 50 for stackoverflow) |
| `GET` | `/models?dataset=…` | All versions of both models, which is in production, their scores |
| `GET` | `/models/{ml\|dl}/{version}?dataset=…` | Full details of one version (settings, training history, metrics) |
| `GET` | `/health` | Health check and production versions for each dataset |

**Request** (`POST /predict`):

```json
{
  "title": "Deep reinforcement learning for robot grasping",
  "abstract": "We train a robotic arm to grasp unseen objects using deep reinforcement learning ...",
  "model": "both",
  "top_k": 5
}
```

Optional fields: `dataset` (`arxiv` = default, or `stackoverflow`), `model` (`ml`, `dl` or `both`), `top_k` (1–50), `threshold` (0–1, default = each
model's tuned threshold), `ml_version` / `dl_version` (`v1`, `v2`, …, `latest`; default = production).

**Response**:

```json
{
  "dataset": "arxiv",
  "results": {
    "ml": {"model": "TF-IDF + Logistic Regression", "version": "v1", "threshold": 0.25,
           "tags": [{"tag": "cs.RO", "name": "Robotics", "score": 0.97}, {"tag": "cs.LG", "name": "Machine Learning", "score": 0.46}]},
    "dl": {"model": "Fine-tuned all-MiniLM-L6-v2", "version": "v1", "threshold": 0.3,
           "tags": [{"tag": "cs.RO", "name": "Robotics", "score": 0.64}]}
  },
  "agreed_tags": ["cs.RO"]
}
```

**From Python**:

```python
import requests
r = requests.post("http://localhost:8000/predict",
                  json={"title": "Quantum error correction with surface codes", "model": "both"})
print(r.json()["agreed_tags"])   # ['quant-ph']

r = requests.post("http://localhost:8000/predict",
                  json={"title": "How do I parse a JSON string in Python?", "dataset": "stackoverflow"})
print(r.json()["results"]["ml"]["tags"][0]["tag"])   # 'python'
```

**With curl**:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"title": "Quantum error correction with surface codes"}'
```

The API allows requests from any website (CORS), validates input (title ≤ 500 characters,
abstract ≤ 6,000) and keeps the models in memory, so a request takes well under a second on CPU.

### Run with Docker

```bash
docker build -t paper-tagger .
docker run -p 10000:10000 paper-tagger                      # API     -> http://localhost:10000/docs
docker run -p 10000:10000 -e APP=streamlit paper-tagger     # web app -> http://localhost:10000
```

The container listens on `$PORT` (10000 by default; Render, Railway, Cloud Run and Fly.io set it).
Optional settings for small machines:

| Variable | Example | Effect |
|---|---|---|
| `APP` | `streamlit` | Run the web app instead of the API (default `api`) |
| `TAGGER_DATASETS` | `stackoverflow` | Serve only these datasets (default: all) |
| `TAGGER_MODELS` | `ml` | Serve only these models (default: `ml,dl`) |
| `TAGGER_PRELOAD` | `0` | API: load models on first use instead of at startup |

Memory needed: about 200 MB for the ML models only, and about 700 MB for all four models (BERT is the large part).

---

## Deploy on Render

The repo includes [`render.yaml`](render.yaml), which creates two services from the Dockerfile:
**paper-tagger-api** (REST API) and **paper-tagger-app** (web app).

1. Push the repo to GitHub.
2. Go to [dashboard.render.com](https://dashboard.render.com), sign in with GitHub,
   choose **New → Blueprint**, pick the `paper-tagger` repository, then **Apply**.
3. Wait for the build (first time about 5–10 minutes). The URLs look like
   `https://paper-tagger-api.onrender.com/docs` and `https://paper-tagger-app.onrender.com`.

**Free plan limits:**
- **512 MB of memory.** That is enough for the ML models but not BERT, so `render.yaml` sets
  `TAGGER_MODELS=ml`. To serve BERT too, change `plan: free` to `plan: standard` (2 GB) and remove the
  `TAGGER_MODELS` lines.
- **Sleeping.** A free service sleeps after 15 minutes without visitors, and the next visit takes
  about a minute to wake it.

Without the Blueprint, use **New → Web Service**, choose the repo, set **Language: Docker**, add the
environment variables from the table above, and set the **Health Check Path** to `/health`
(API) or `/_stcore/health` (web app).

**Other hosts:** Hugging Face Spaces (SDK **Docker**, 16 GB free, so it fits all models: add
`app_port: 10000` to the Space's README front matter), Google Cloud Run, Railway, and Fly.io all run
the same Dockerfile. Streamlit Community Cloud runs `app.py` directly: [share.streamlit.io](https://share.streamlit.io) →
**Create app** → repository `<your-username>/paper-tagger`, file `app.py`, **Python 3.12**.

---

## Checkpoints and model versions

### Training checkpoints (Model 2)

During training, `dl_model/train.py` saves a checkpoint after **every epoch** in
`dl_model/checkpoints/<run>/` (not committed to git):

| File | What it is |
|---|---|
| `last.pt` | Full training state after the latest epoch: model, optimizer, learning-rate schedule, AMP scaler, random-number state, history. Used to **resume**. |
| `best/` | The model from the epoch with the best validation micro-F1 |
| `epoch_NN/` | A model snapshot of every epoch (only with `--save-every-epoch`, 46 MB each) |
| `history.json` | Train loss and validation score of every epoch |
| `run_config.json` | The settings of the run |

If training stops (crash, power cut, Ctrl+C), continue from the last finished epoch:

```bash
python dl_model/train.py --resume latest
```

Resuming gives exactly the same result as an uninterrupted run. Use `--patience N` to stop early
after N epochs without improvement.

### Model versions (both models)

Every finished training run is saved as a new **version**: `v1`, `v2`, … in `ml_model/versions/`
and `dl_model/versions/`. Each version folder holds the model files, `per_tag.csv` and a
`version.json` with its settings, training history, validation and test scores, date and notes.

A new version becomes the **production** version (the one the API, app and command line use) only
if it beats the current one on validation micro-F1. Older versions are always kept.

```bash
python manage_versions.py list              # all versions, * = production
python manage_versions.py show dl v1        # full details of one version
python manage_versions.py promote dl v1     # switch production (e.g. roll back)
```

Training options: `--promote always|if-better|never` and `--notes "what changed"`.
Any version can also be used directly: API fields `ml_version` / `dl_version`, or
`python suggest_tags.py --dl-version v2 ...`.

---

## Retrain the models yourself

### 1. GPU setup (optional, makes BERT training much faster)

| Your machine | What to do |
|---|---|
| NVIDIA GPU, Windows | `pip install torch --index-url https://download.pytorch.org/whl/cu128` **before** `pip install -r requirements.txt` |
| NVIDIA GPU, Linux | the same `cu128` command, before `pip install -r requirements.txt` |
| Apple Silicon Mac | nothing extra: the Apple GPU (MPS) is used automatically |
| No GPU | works, but BERT training takes hours on CPU; use `--limit 5000` for a smaller run |

Check: `python -c "import torch; print(torch.cuda.is_available())"`.
If `cu128` doesn't match your setup, pick the CUDA build at pytorch.org → Get Started.

### 2. Get the data

```bash
python data_prep/fetch_arxiv.py
python data_prep/prepare_data.py
```

`fetch_arxiv.py` downloads ~2000 recent papers for each of 30 categories (~45–55k papers
after de-duplication) from the free arXiv API. It takes about 5–10 minutes because of
arXiv's rate limit and can be stopped and resumed. Use `--per-category 500` for a
quicker run.

`prepare_data.py` keeps the 40 most frequent tags (each with ≥150 papers), splits the
data 80/10/10 and prints dataset statistics.

*Alternative data:* download the Kaggle dataset "arXiv Paper Abstracts" (`arxiv_data.csv`)
and run `python data_prep/prepare_data.py --kaggle-csv arxiv_data.csv`.

### 3. Train and compare

```bash
python ml_model/train.py      # Model 1: a few minutes on any CPU   -> new ML version
python dl_model/train.py      # Model 2: GPU recommended            -> new DL version
python compare.py             # production versions side by side    -> reports/comparison.md
```

`dl_model/train.py` options:

- Resume an interrupted run: `--resume latest` (or `--resume <run-name>`)
- Early stopping: `--epochs 10 --patience 2`
- CUDA out of memory: `--batch-size 16`, `--max-len 192`, or `--grad-checkpointing`
- Quick check that everything works: `--limit 500 --epochs 1`
- Bigger model: `--model allenai/scibert_scivocab_uncased --batch-size 8 --grad-accum 4 --lr 3e-5`
  (more accurate, but ~220 MB, which is over GitHub's 100 MB file limit)

### 4. Stack Overflow dataset

Put `stackoverflow_posts.csv` (columns `post_id, tag_name, tag_id, tag_position, title`) in
`data/stackoverflow/`, then:

```bash
python data_prep/prepare_stackoverflow.py                     # 3,847 questions, 50 tags, 80/10/10 split
python ml_model/train.py --dataset stackoverflow              # seconds
python dl_model/train.py --dataset stackoverflow --epochs 20 --patience 4 --batch-size 16 --lr 1e-4 --head-lr 1e-3
python compare.py --dataset stackoverflow                     # -> reports/comparison_stackoverflow.md
python manage_versions.py --dataset stackoverflow list
```

`--head-lr` gives the new classification layer a higher learning rate. Without it, BERT stays stuck
predicting only the most common tags on a dataset this small.

### 5. Run the tests

```bash
pip install -r requirements-dev.txt
pytest
```

> Note: `tfidf_logreg.joblib` files are pickles. Only load model files from sources you trust.

---

## Project layout

```
ml_model/                 MODEL 1: TF-IDF + Logistic Regression
  train.py                  training + evaluation -> new version
  predict.py                MLTagger (loads a version, suggests tags)
  versions/                 arXiv: v1/, v2/, ... (tfidf_logreg.joblib, version.json, per_tag.csv, top_terms.txt)
                            registry.json (which version is production)
  versions_stackoverflow/   the same for the Stack Overflow dataset
  README.md

dl_model/                 MODEL 2: fine-tuned BERT (MiniLM)
  train.py                  fine-tuning with per-epoch checkpoints, resume, early stopping -> new version
  predict.py                BertTagger (loads a version, suggests tags)
  versions/                 arXiv: v1/, v2/, ... (model.safetensors, tokenizer, configs, version.json, per_tag.csv)
                            registry.json (which version is production)
  versions_stackoverflow/   the same for the Stack Overflow dataset
  checkpoints/              training checkpoints (not committed); checkpoints/stackoverflow/ for that dataset
  README.md

data_prep/                shared data pipeline
  fetch_arxiv.py            download papers from the arXiv API
  prepare_data.py           arXiv: clean, choose tags, train/val/test split
  prepare_stackoverflow.py  Stack Overflow: one row per tag -> one row per question, choose tags, split

shared/                   code used by both models
  config.py                 datasets, paths, categories, tag names
  common.py                 text cleaning, data loading, device selection
  metrics.py                multi-label metrics, threshold tuning
  registry.py               model version registry

api.py                    REST API (FastAPI)
app.py                    Streamlit web app (both models side by side; Single and Batch tabs)
suggest_tags.py           command-line tag suggestions
manage_versions.py        list / inspect / promote model versions
compare.py                builds reports/comparison.md
tagger.py                 loads models by name and version
huggingface/publish.py    publishes the models to the Hugging Face Hub
tests/                    API and registry tests (pytest)
Dockerfile, requirements.txt, requirements-dev.txt, LICENSE (MIT)
```

## Metrics reported

- **Micro / macro / samples F1**: micro is dominated by frequent tags; macro weights all tags equally (shows rare-tag performance)
- **Precision@1, Precision@3, Recall@3**: quality of the ranked tag suggestions
- **Hamming loss**: fraction of wrong tag decisions (lower is better)
- **Exact match**: the predicted tag set is exactly right
- Per-tag precision / recall / F1 in each version's `per_tag.csv`

Every paper always receives at least one tag (the highest-scoring one), even if no
score passes the threshold.

## Data

Paper metadata comes from the [arXiv API](https://info.arxiv.org/help/api/index.html).
Thank you to arXiv for use of its open access interoperability.
