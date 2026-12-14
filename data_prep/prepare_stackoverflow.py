"""Prepare the Stack Overflow dataset: one row per (question, tag) -> one row per question.

Input CSV columns: post_id, tag_name, tag_id, tag_position, title
(each question appears once per tag, in tag_position order).

Steps: group the rows by question, keep the most frequent tags, drop questions that
have none of them, split 80/10/10 and write data/stackoverflow/processed/.

Usage:
    python data_prep/prepare_stackoverflow.py                       # CSV in data/stackoverflow/
    python data_prep/prepare_stackoverflow.py --csv path/to/stackoverflow_posts.csv
    python data_prep/prepare_stackoverflow.py --max-tags 60 --min-tag-count 25
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `python <folder>/<script>.py`

import argparse
import json
from collections import Counter

import numpy as np
import pandas as pd

from shared.common import clean_text
from shared.config import SEED, STACKOVERFLOW_CSV, processed_dir

DATASET = "stackoverflow"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(STACKOVERFLOW_CSV), help="the Stack Overflow posts CSV")
    ap.add_argument("--max-tags", type=int, default=50, help="keep at most this many tags")
    ap.add_argument("--min-tag-count", type=int, default=30, help="drop tags on fewer questions than this")
    ap.add_argument("--val-size", type=float, default=0.1)
    ap.add_argument("--test-size", type=float, default=0.1)
    args = ap.parse_args()

    csv = Path(args.csv)
    if not csv.exists():
        raise SystemExit(f"{csv} not found. Put stackoverflow_posts.csv there or pass --csv <path>.")
    # keep_default_na=False: "null" is a real Stack Overflow tag, not a missing value.
    rows = pd.read_csv(csv, keep_default_na=False, dtype={"tag_name": str, "title": str})
    rows = rows[rows["tag_name"].str.strip() != ""]
    print(f"{len(rows)} rows, {rows['post_id'].nunique()} questions, {rows['tag_name'].nunique()} distinct tags")

    rows = rows.sort_values(["post_id", "tag_position"])
    df = rows.groupby("post_id", sort=True).agg(title=("title", "first"), tags=("tag_name", list)).reset_index()
    df["title"] = df["title"].map(lambda t: clean_text(t, strip_math=False))
    df["abstract"] = ""
    df = df[df["title"] != ""]

    counts = Counter(t for tags in df["tags"] for t in tags)
    labels = [t for t, c in counts.most_common(args.max_tags) if c >= args.min_tag_count]
    keep = set(labels)
    df["tags"] = df["tags"].map(lambda ts: [t for t in ts if t in keep])
    dropped = int((df["tags"].str.len() == 0).sum())
    df = df[df["tags"].str.len() > 0].reset_index(drop=True)
    print(f"Kept {len(labels)} tags (each on >= {args.min_tag_count} questions); "
          f"dropped {dropped} questions with none of them -> {len(df)} questions")

    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(df))
    n_test, n_val = int(len(df) * args.test_size), int(len(df) * args.val_size)
    splits = {"test": df.iloc[order[:n_test]], "val": df.iloc[order[n_test:n_test + n_val]],
              "train": df.iloc[order[n_test + n_val:]]}

    out = processed_dir(DATASET)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["post_id", "title", "abstract", "tags"]
    for name, part in splits.items():
        part[cols].to_json(out / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
    (out / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")

    print(f"train {len(splits['train'])} / val {len(splits['val'])} / test {len(splits['test'])} -> {out}")
    print(f"Tags per question: {df['tags'].str.len().mean():.2f} on average")
    kept_counts = Counter(t for tags in df["tags"] for t in tags)
    print("Tag                 questions")
    for t in labels:
        print(f"  {t:<18} {kept_counts[t]:>6}")


if __name__ == "__main__":
    main()
