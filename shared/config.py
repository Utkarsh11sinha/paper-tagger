"""Shared paths, constants and human-readable names for arXiv tags."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # project root

DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "raw" / "arxiv_papers.jsonl"
PROCESSED_DIR = DATA_DIR / "processed"
LABELS_PATH = PROCESSED_DIR / "labels.json"

# Each model keeps numbered versions (v1, v2, ...) in <model>/versions/, plus a
# registry.json saying which version is in production. See shared/registry.py.

# Model 1: TF-IDF + Logistic Regression
ML_DIR = ROOT / "ml_model"
ML_VERSIONS_DIR = ML_DIR / "versions"
ML_MODEL_FILE = "tfidf_logreg.joblib"

# Model 2: fine-tuned BERT (MiniLM)
DL_DIR = ROOT / "dl_model"
DL_VERSIONS_DIR = DL_DIR / "versions"
# Training checkpoints (full state for resuming, best/last epoch). Large and not committed.
DL_CHECKPOINTS_DIR = DL_DIR / "checkpoints"

# Side-by-side comparison of both models
REPORTS_DIR = ROOT / "reports"

# Datasets. Each dataset has its own processed data, its own versions of both models
# and its own checkpoints. "arxiv" keeps the original paths, so nothing moves.
DATASETS = {
    "arxiv": {
        "title": "arXiv papers",
        "description": "Research paper title + abstract -> arXiv subject categories",
        "text_fields": ("title", "abstract"),
        "strip_math": True,     # remove inline LaTeX ($...$) from paper text
    },
    "stackoverflow": {
        "title": "Stack Overflow questions",
        "description": "Programming question title -> Stack Overflow tags",
        "text_fields": ("title",),
        "strip_math": False,    # "$" is meaningful in code (PHP variables, jQuery, shell)
    },
}
DEFAULT_DATASET = "arxiv"
STACKOVERFLOW_CSV = DATA_DIR / "stackoverflow" / "stackoverflow_posts.csv"


MODEL_KEYS = ("ml", "dl")


def _env_choice(name: str, allowed) -> tuple:
    """Comma-separated environment setting, e.g. TAGGER_DATASETS=stackoverflow. Empty = all."""
    import os
    raw = [v.strip() for v in os.environ.get(name, "").split(",") if v.strip()]
    bad = [v for v in raw if v not in allowed]
    if bad:
        raise SystemExit(f"{name}: unknown value(s) {', '.join(bad)} (allowed: {', '.join(allowed)})")
    return tuple(v for v in allowed if v in raw) if raw else tuple(allowed)


# What a server (API or web app) loads. Lets a small machine, such as a 512 MB
# Render instance, serve just part of the project. Default: everything.
#   TAGGER_DATASETS=stackoverflow      TAGGER_MODELS=ml
ENABLED_DATASETS = _env_choice("TAGGER_DATASETS", tuple(DATASETS))
ENABLED_MODELS = _env_choice("TAGGER_MODELS", MODEL_KEYS)


def check_dataset(dataset: str) -> str:
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset '{dataset}' (use one of: {', '.join(DATASETS)})")
    return dataset


def processed_dir(dataset: str = DEFAULT_DATASET) -> Path:
    check_dataset(dataset)
    return PROCESSED_DIR if dataset == "arxiv" else DATA_DIR / dataset / "processed"


def ml_versions_dir(dataset: str = DEFAULT_DATASET) -> Path:
    check_dataset(dataset)
    return ML_VERSIONS_DIR if dataset == "arxiv" else ML_DIR / f"versions_{dataset}"


def dl_versions_dir(dataset: str = DEFAULT_DATASET) -> Path:
    check_dataset(dataset)
    return DL_VERSIONS_DIR if dataset == "arxiv" else DL_DIR / f"versions_{dataset}"


def dl_checkpoints_dir(dataset: str = DEFAULT_DATASET) -> Path:
    check_dataset(dataset)
    return DL_CHECKPOINTS_DIR if dataset == "arxiv" else DL_CHECKPOINTS_DIR / dataset

SEED = 42

# Categories queried from the arXiv API. Papers are cross-listed, so the final
# tag set also picks up other categories that appear often enough.
DEFAULT_CATEGORIES = [
    "cs.AI", "cs.CL", "cs.CV", "cs.LG", "cs.RO", "cs.CR", "cs.DB", "cs.DC",
    "cs.IR", "cs.NE", "cs.SE", "cs.HC", "cs.SI", "cs.GT", "cs.DS", "cs.NI",
    "stat.ML", "stat.ME", "math.OC", "math.ST", "eess.IV", "eess.SP",
    "eess.AS", "eess.SY", "q-bio.QM", "q-fin.CP", "physics.comp-ph",
    "quant-ph", "econ.EM", "astro-ph.IM",
]

CATEGORY_NAMES = {
    "cs.AI": "Artificial Intelligence",
    "cs.AR": "Hardware Architecture",
    "cs.CC": "Computational Complexity",
    "cs.CE": "Computational Engineering",
    "cs.CG": "Computational Geometry",
    "cs.CL": "Computation and Language (NLP)",
    "cs.CR": "Cryptography and Security",
    "cs.CV": "Computer Vision",
    "cs.CY": "Computers and Society",
    "cs.DB": "Databases",
    "cs.DC": "Distributed and Parallel Computing",
    "cs.DL": "Digital Libraries",
    "cs.DM": "Discrete Mathematics",
    "cs.DS": "Data Structures and Algorithms",
    "cs.ET": "Emerging Technologies",
    "cs.FL": "Formal Languages",
    "cs.GR": "Graphics",
    "cs.GT": "Game Theory",
    "cs.HC": "Human-Computer Interaction",
    "cs.IR": "Information Retrieval",
    "cs.IT": "Information Theory",
    "cs.LG": "Machine Learning",
    "cs.LO": "Logic in Computer Science",
    "cs.MA": "Multiagent Systems",
    "cs.MM": "Multimedia",
    "cs.NE": "Neural and Evolutionary Computing",
    "cs.NI": "Networking and Internet Architecture",
    "cs.PF": "Performance",
    "cs.PL": "Programming Languages",
    "cs.RO": "Robotics",
    "cs.SD": "Sound",
    "cs.SE": "Software Engineering",
    "cs.SI": "Social and Information Networks",
    "cs.SY": "Systems and Control",
    "econ.EM": "Econometrics",
    "econ.GN": "General Economics",
    "eess.AS": "Audio and Speech Processing",
    "eess.IV": "Image and Video Processing",
    "eess.SP": "Signal Processing",
    "eess.SY": "Systems and Control (EESS)",
    "math.IT": "Information Theory (Math)",
    "math.NA": "Numerical Analysis",
    "math.OC": "Optimization and Control",
    "math.PR": "Probability",
    "math.ST": "Statistics Theory",
    "physics.comp-ph": "Computational Physics",
    "physics.data-an": "Data Analysis and Statistics",
    "q-bio.NC": "Neurons and Cognition",
    "q-bio.QM": "Quantitative Methods (Biology)",
    "q-fin.CP": "Computational Finance",
    "q-fin.ST": "Statistical Finance",
    "quant-ph": "Quantum Physics",
    "stat.AP": "Statistics Applications",
    "stat.CO": "Statistical Computation",
    "stat.ME": "Statistical Methodology",
    "stat.ML": "Machine Learning (Statistics)",
    "stat.TH": "Statistics Theory",
    "astro-ph.IM": "Astronomy Instrumentation and Methods",
    "astro-ph.EP": "Earth and Planetary Astrophysics",
    "cond-mat.mtrl-sci": "Materials Science",
    "cs.NA": "Numerical Analysis (CS)",
}


def tag_name(tag: str) -> str:
    return CATEGORY_NAMES.get(tag, tag)
