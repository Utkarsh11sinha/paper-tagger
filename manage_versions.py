"""List model versions or choose which version is in production.

Usage:
    python manage_versions.py list                 # both models
    python manage_versions.py list dl
    python manage_versions.py show dl v2           # full details of one version
    python manage_versions.py promote dl v1        # make v1 the production version (e.g. roll back)
    python manage_versions.py --dataset stackoverflow list   # the Stack Overflow models
"""
import argparse
import json

from shared.config import DATASETS, DEFAULT_DATASET, dl_versions_dir, ml_versions_dir
from shared.registry import load_registry, set_production, version_info

DIRS = {"ml": ml_versions_dir(), "dl": dl_versions_dir()}   # replaced in main() for --dataset
NAMES = {"ml": "Model 1: TF-IDF + Logistic Regression", "dl": "Model 2: fine-tuned BERT (MiniLM)"}


def show_list(key):
    reg = load_registry(DIRS[key])
    print(f"\n{NAMES[key]}  (production: {reg.get('production') or 'none'})")
    if not reg["versions"]:
        print("  no versions yet")
    for name, v in reg["versions"].items():
        mark = "*" if name == reg.get("production") else " "
        print(f" {mark} {name:<5} {v['created']}  val micro-F1 {v['val_micro_f1']:.4f}  "
              f"test micro-F1 {v['test_micro_f1']:.4f}  {v.get('notes', '')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=list(DATASETS), default=DEFAULT_DATASET)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list")
    ls.add_argument("model", nargs="?", choices=DIRS)
    sh = sub.add_parser("show")
    sh.add_argument("model", choices=DIRS)
    sh.add_argument("version")
    pr = sub.add_parser("promote")
    pr.add_argument("model", choices=DIRS)
    pr.add_argument("version")
    args = ap.parse_args()
    DIRS.update(ml=ml_versions_dir(args.dataset), dl=dl_versions_dir(args.dataset))
    print(f"Dataset: {DATASETS[args.dataset]['title']}")

    if args.cmd == "list":
        for key in [args.model] if args.model else DIRS:
            show_list(key)
    elif args.cmd == "show":
        print(json.dumps(version_info(DIRS[args.model], args.version), indent=2))
    else:
        set_production(DIRS[args.model], args.version)
        print(f"{NAMES[args.model]}: production is now {args.version}. Restart the app/API to load it.")


if __name__ == "__main__":
    main()
