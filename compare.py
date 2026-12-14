"""Print and save a side-by-side comparison of the production versions' test metrics.

Usage:
    python compare.py                          # arXiv  -> reports/comparison.md
    python compare.py --dataset stackoverflow  #        -> reports/comparison_stackoverflow.md
"""
import argparse

from shared.config import DATASETS, DEFAULT_DATASET, REPORTS_DIR, dl_versions_dir, ml_versions_dir
from shared.registry import version_info

ROWS = [
    ("micro_f1", "Micro F1"), ("macro_f1", "Macro F1"), ("samples_f1", "Samples F1"),
    ("micro_precision", "Micro precision"), ("micro_recall", "Micro recall"),
    ("precision@1", "Precision@1"), ("precision@3", "Precision@3"), ("recall@3", "Recall@3"),
    ("exact_match", "Exact match"), ("hamming_loss", "Hamming loss (lower is better)"),
    ("threshold", "Tuned threshold"),
]


def load(versions_dir):
    try:
        return version_info(versions_dir)
    except FileNotFoundError:
        return None


def comparison_markdown(dataset: str = DEFAULT_DATASET):
    cols = [r for r in (load(ml_versions_dir(dataset)), load(dl_versions_dir(dataset))) if r]
    if not cols:
        return None
    lines = ["| Metric | " + " | ".join(f"{r['model']} ({r['version']})" for r in cols) + " |",
             "|---|" + "---:|" * len(cols)]
    for key, label in ROWS:
        lines.append(f"| {label} | " + " | ".join(f"{r['test_metrics'][key]:.4f}" for r in cols) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=list(DATASETS), default=DEFAULT_DATASET)
    args = ap.parse_args()
    md = comparison_markdown(args.dataset)
    if md is None:
        raise SystemExit("No trained versions found. Train the models first.")
    print(md)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / ("comparison.md" if args.dataset == "arxiv" else f"comparison_{args.dataset}.md")
    title = DATASETS[args.dataset]["title"]
    out.write_text(f"# Test-set comparison: {title} (production versions)\n\n" + md + "\n", encoding="utf-8")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
