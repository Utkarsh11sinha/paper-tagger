"""REST API for the Paper / Question Tagger (FastAPI).

Two datasets, each with its own two models:
    arxiv          research paper title + abstract -> arXiv subject categories (default)
    stackoverflow  programming question title      -> Stack Overflow tags

Run locally:
    uvicorn api:app --host 0.0.0.0 --port 8000
Then open http://localhost:8000/docs for interactive documentation.

Environment settings (optional, for small servers):
    TAGGER_DATASETS=stackoverflow   serve only these datasets (comma-separated; default: all)
    TAGGER_MODELS=ml                serve only these models (default: ml,dl)
    TAGGER_PRELOAD=0                load models on first use instead of at startup

Endpoints:
    GET  /                       basic info and links
    GET  /health                 health check + production versions per dataset
    GET  /datasets               the datasets and which models are trained for them
    GET  /tags?dataset=...       the tags the models can suggest
    GET  /models?dataset=...     versions of both models, which one is production, their scores
    GET  /models/{model}/{ver}   full details of one version (?dataset=...)
    POST /predict                tags for one text
    POST /predict/batch          tags for up to 32 texts
"""
from collections import OrderedDict
import os
from contextlib import asynccontextmanager
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, model_validator

from shared.config import (DATASETS, DEFAULT_DATASET, ENABLED_DATASETS, ENABLED_MODELS, MODEL_KEYS,
                           dl_versions_dir, ml_versions_dir, tag_name)
from shared.registry import load_registry, resolve, version_info
from tagger import load_tagger

API_VERSION = "1.1.0"
REPO_URL = "https://github.com/Utkarsh11sinha/paper-tagger"
VERSION_PATTERN = r"^(v\d+|latest|production)$"
MAX_CACHED_MODELS = 4  # extra (non-production) versions kept in memory
DatasetName = Literal[tuple(DATASETS)]
# Default for requests that don't name a dataset: arxiv, unless this server doesn't serve it.
SERVED_DEFAULT = DEFAULT_DATASET if DEFAULT_DATASET in ENABLED_DATASETS else ENABLED_DATASETS[0]
PRELOAD = os.environ.get("TAGGER_PRELOAD", "1") != "0"


def versions_dir(dataset: str, key: str):
    return ml_versions_dir(dataset) if key == "ml" else dl_versions_dir(dataset)


def served(dataset: str, key: str) -> bool:
    return dataset in ENABLED_DATASETS and key in ENABLED_MODELS


def production(dataset: str, key: str):
    """Production version of a model, or None if it isn't trained or this server doesn't serve it."""
    if not served(dataset, key):
        return None
    return load_registry(versions_dir(dataset, key)).get("production")


class ModelCache:
    """Loads model versions on demand and keeps them in memory (thread-safe)."""

    def __init__(self):
        self._models: OrderedDict = OrderedDict()
        self._lock = Lock()

    def get(self, dataset: str, key: str, version: str | None = None):
        if not served(dataset, key):
            raise HTTPException(status_code=404, detail=f"this server does not serve the {key} model for the "
                                f"'{dataset}' dataset (served: {', '.join(ENABLED_DATASETS)} / {', '.join(ENABLED_MODELS)})")
        try:
            name = resolve(versions_dir(dataset, key), version).name
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        cache_key = (dataset, key, name)
        with self._lock:
            if cache_key in self._models:
                self._models.move_to_end(cache_key)
                return self._models[cache_key]
            tagger = load_tagger(key, name, dataset)
            self._models[cache_key] = tagger
            keep = {(d, k, production(d, k)) for d in DATASETS for k in MODEL_KEYS}
            while len(self._models) > MAX_CACHED_MODELS + len(keep):
                oldest = next((k for k in self._models if k not in keep), None)
                if oldest is None:
                    break
                self._models.pop(oldest)
            return tagger

    def loaded(self) -> list:
        return [f"{d}:{k}:{v}" for d, k, v in self._models]


cache = ModelCache()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load the production versions at startup so the first request is fast.
    if PRELOAD:
        for dataset in ENABLED_DATASETS:
            for key in ENABLED_MODELS:
                if production(dataset, key):
                    cache.get(dataset, key)
    yield


app = FastAPI(
    title="Paper & Question Tagger API",
    version=API_VERSION,
    description=(
        "Suggests tags for a text. Two datasets:\n\n"
        "* **arxiv** (default): research paper title + abstract -> arXiv subject categories\n"
        "* **stackoverflow**: programming question title -> Stack Overflow tags\n\n"
        "For each dataset two open-source models answer: **ml** (TF-IDF + Logistic Regression) and "
        "**dl** (fine-tuned BERT / MiniLM). Every trained model is kept as a numbered version; "
        "by default the production version is used.\n\n"
        f"Source code and models: {REPO_URL} (MIT license)."
    ),
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


# ---------- schemas ----------

class Paper(BaseModel):
    title: str = Field("", max_length=500, description="Paper title or question title")
    abstract: str = Field("", max_length=6000, description="Paper abstract (optional for stackoverflow)")

    @model_validator(mode="after")
    def needs_text(self):
        if not (self.title.strip() or self.abstract.strip()):
            raise ValueError("give a title or an abstract (or both)")
        return self


class Options(BaseModel):
    dataset: DatasetName = Field(SERVED_DEFAULT, description="arxiv (papers) or stackoverflow (questions)")
    model: Literal["ml", "dl", "both"] = Field("both", description="Which model(s) to ask")
    top_k: int = Field(5, ge=1, le=50, description="Maximum number of tags per model")
    threshold: float | None = Field(None, ge=0.0, le=1.0,
                                    description="Minimum score; default = each model's tuned threshold")
    ml_version: str | None = Field(None, pattern=VERSION_PATTERN, description="v1, v2, ..., latest; default production")
    dl_version: str | None = Field(None, pattern=VERSION_PATTERN, description="v1, v2, ..., latest; default production")


class PredictRequest(Paper, Options):
    model_config = ConfigDict(json_schema_extra={"examples": [
        {
            "title": "Deep reinforcement learning for robot grasping",
            "abstract": "We train a robotic arm to grasp unseen objects using deep reinforcement learning "
                        "in simulation and transfer the policy to a real robot.",
            "dataset": "arxiv",
            "model": "both",
            "top_k": 5,
        },
        {
            "title": "How do I parse a JSON string in Python?",
            "dataset": "stackoverflow",
            "model": "both",
            "top_k": 5,
        },
    ]})


class BatchRequest(Options):
    papers: list[Paper] = Field(..., min_length=1, max_length=32)


class Tag(BaseModel):
    tag: str
    name: str
    score: float


class ModelResult(BaseModel):
    model: str
    version: str
    threshold: float
    tags: list[Tag]


class PredictResponse(BaseModel):
    dataset: str
    results: dict[str, ModelResult]
    agreed_tags: list[str] | None = Field(None, description="Tags both models suggested (when model='both')")


class BatchResponse(BaseModel):
    results: list[PredictResponse]


# ---------- helpers ----------

def predict_one(paper: Paper, opts: Options) -> PredictResponse:
    keys = list(ENABLED_MODELS) if opts.model == "both" else [opts.model]
    versions = {"ml": opts.ml_version, "dl": opts.dl_version}
    results = {}
    for key in keys:
        tagger = cache.get(opts.dataset, key, versions[key])
        thr = tagger.threshold if opts.threshold is None else opts.threshold
        results[key] = ModelResult(model=tagger.name, version=tagger.version, threshold=thr,
                                   tags=tagger.suggest(paper.title, paper.abstract, opts.top_k, thr))
    agreed = None
    if len(results) == 2:
        agreed = sorted({t.tag for t in results["ml"].tags} & {t.tag for t in results["dl"].tags})
    return PredictResponse(dataset=opts.dataset, results=results, agreed_tags=agreed)


# ---------- endpoints ----------

@app.get("/", tags=["info"])
def root():
    return {"name": "Paper & Question Tagger API", "version": API_VERSION, "docs": "/docs",
            "source": REPO_URL, "license": "MIT", "datasets": list(DATASETS),
            "endpoints": ["/health", "/datasets", "/tags", "/models", "/predict", "/predict/batch"]}


@app.get("/health", tags=["info"])
def health():
    return {"status": "ok",
            "served": {"datasets": list(ENABLED_DATASETS), "models": list(ENABLED_MODELS)},
            "production": {d: {k: production(d, k) for k in MODEL_KEYS} for d in DATASETS},
            "loaded": cache.loaded()}


@app.get("/datasets", tags=["info"])
def datasets():
    return {d: {"title": info["title"], "description": info["description"],
                "input": list(info["text_fields"]),
                "served": d in ENABLED_DATASETS,
                "trained_models": [k for k in MODEL_KEYS if production(d, k)]}
            for d, info in DATASETS.items()}


@app.get("/tags", tags=["info"])
def tags(dataset: DatasetName = Query(SERVED_DEFAULT)):
    key = next((k for k in MODEL_KEYS if production(dataset, k)), None)
    if key is None:
        raise HTTPException(status_code=404, detail=f"no trained model for dataset '{dataset}'")
    return [{"tag": t, "name": tag_name(t)} for t in cache.get(dataset, key).labels]


@app.get("/models", tags=["models"])
def models(dataset: DatasetName = Query(SERVED_DEFAULT)):
    out = {}
    for key in MODEL_KEYS:
        reg = load_registry(versions_dir(dataset, key))
        out[key] = {"production": reg.get("production"), "promotion_metric": reg.get("promotion_metric"),
                    "versions": reg.get("versions", {})}
    return out


@app.get("/models/{model}/{version}", tags=["models"])
def model_version(model: Literal["ml", "dl"], version: str, dataset: DatasetName = Query(SERVED_DEFAULT)):
    try:
        return version_info(versions_dir(dataset, model), version)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/predict", response_model=PredictResponse, tags=["predict"])
def predict(req: PredictRequest):
    return predict_one(req, req)


@app.post("/predict/batch", response_model=BatchResponse, tags=["predict"])
def predict_batch(req: BatchRequest):
    return BatchResponse(results=[predict_one(paper, req) for paper in req.papers])
