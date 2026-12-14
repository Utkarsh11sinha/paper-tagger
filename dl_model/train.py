"""Model 2 (deep learning): fine-tune a BERT-family transformer for multi-label tags.

Default: MiniLM-L6 (sentence-transformers/all-MiniLM-L6-v2), a 22M-parameter
distilled BERT. The [CLS] representation feeds a linear layer with one sigmoid output
per tag, trained with binary cross-entropy. Input: [CLS] title [SEP] abstract [SEP].

Checkpoints (dl_model/checkpoints/<run>/, not committed to git):
    last.pt         full training state after the latest epoch (model, optimizer,
                    LR schedule, AMP scaler, RNG, history), used to RESUME a run
    best/           the model from the epoch with the best validation micro-F1
    epoch_NN/       a model snapshot for every epoch (only with --save-every-epoch)
    history.json    per-epoch train loss and validation scores
    run_config.json the settings of this run

Versions: when training finishes, the best epoch is evaluated on the test set and saved
as the next version (dl_model/versions/vN/). It becomes the production version only if
it beats the current one on validation micro-F1 (see --promote).

Datasets: --dataset arxiv (default, title + abstract) or --dataset stackoverflow
(question title only). Each dataset has its own checkpoints and versions
(dl_model/versions_<dataset>/, dl_model/checkpoints/<dataset>/).

Usage:
    python dl_model/train.py                          # new run
    python dl_model/train.py --dataset stackoverflow --epochs 15 --patience 3
    python dl_model/train.py --resume latest          # continue the most recent run
    python dl_model/train.py --resume run-20261208-2130
    python dl_model/train.py --epochs 8 --patience 2  # stop early after 2 epochs without improvement
    python dl_model/train.py --limit 500 --epochs 1   # quick check
    python dl_model/train.py --model allenai/scibert_scivocab_uncased --batch-size 8 --grad-accum 4 --lr 3e-5
        # bigger and more accurate, but ~220 MB: too large for GitHub (100 MB limit)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `python <folder>/<script>.py`

import argparse
import json
import math
import random
import shutil
import tempfile
import time
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from shared.common import amp_context, binarize, get_device, load_labels, load_split
from shared.config import DATASETS, DEFAULT_DATASET, SEED, dl_checkpoints_dir, dl_versions_dir
from shared.metrics import evaluate, per_tag_table, print_metrics, tune_threshold
from shared.registry import describe_promotion, register

# Settings that define a run; on --resume they are restored from run_config.json.
RUN_SETTINGS = ("dataset", "model", "max_len", "batch_size", "grad_accum", "eval_batch_size", "epochs", "lr", "head_lr",
                "weight_decay", "warmup_ratio", "grad_checkpointing", "no_fp16", "limit", "patience",
                "save_every_epoch")


class PaperDataset(Dataset):
    def __init__(self, df, tokenizer, labels, max_len, pair_input=True):
        # pair_input: [CLS] title [SEP] abstract [SEP]; otherwise [CLS] title [SEP]
        second = list(df["abstract"]) if pair_input else None
        self.enc = tokenizer(list(df["title"]), second, truncation="longest_first", max_length=max_len)
        self.y = binarize(df["tags"], labels)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.y[i]
        return item


def make_collate(tokenizer):
    def collate(batch):
        labels = torch.tensor(np.stack([b.pop("labels") for b in batch]))
        out = tokenizer.pad(batch, return_tensors="pt")
        out["labels"] = labels
        return out
    return collate


@torch.no_grad()
def predict(model, loader, device, use_amp):
    model.eval()
    probs, golds = [], []
    for batch in tqdm(loader, desc="eval", leave=False):
        labels = batch.pop("labels")
        batch = {k: v.to(device) for k, v in batch.items()}
        with amp_context(device, use_amp):
            logits = model(**batch).logits
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        golds.append(labels.numpy())
    return np.concatenate(golds), np.concatenate(probs)


def save_model_dir(model, tokenizer, out_dir: Path, tagger_cfg: dict):
    """Save a ready-to-use model folder (fp16 weights: half the size, same predictions)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, state_dict={k: v.half() for k, v in model.state_dict().items()})
    tokenizer.save_pretrained(out_dir)
    (out_dir / "tagger_config.json").write_text(json.dumps(tagger_cfg, indent=2), encoding="utf-8")


def save_training_state(path: Path, state: dict):
    """Write last.pt atomically so an interruption never leaves a corrupt checkpoint."""
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def find_run(checkpoint_dir: Path, name: str) -> Path:
    if name == "latest":
        runs = sorted((p for p in checkpoint_dir.glob("run-*") if (p / "last.pt").exists()),
                      key=lambda p: p.stat().st_mtime)
        if not runs:
            raise SystemExit(f"No resumable run in {checkpoint_dir}.")
        return runs[-1]
    run = Path(name) if Path(name).is_dir() else checkpoint_dir / name
    if not (run / "last.pt").exists():
        raise SystemExit(f"{run} has no last.pt checkpoint to resume from.")
    return run


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=list(DATASETS), default=DEFAULT_DATASET)
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--max-len", type=int, default=None,
                    help="max tokens (default: 256 for arxiv, 64 for stackoverflow titles)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--head-lr", type=float, default=None,
                    help="learning rate for the new classification layers (default: same as --lr). "
                         "A higher value (e.g. 1e-3) helps on small datasets.")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="use only N train papers (quick tests)")
    ap.add_argument("--patience", type=int, default=0,
                    help="stop after this many epochs without validation improvement (0 = off)")
    ap.add_argument("--save-every-epoch", action="store_true",
                    help="also keep a model snapshot for every epoch (46 MB each)")
    ap.add_argument("--resume", metavar="RUN", help="'latest' or a run folder name to continue")
    ap.add_argument("--run-name", help="name for a new run (default: run-<date>-<time>)")
    ap.add_argument("--checkpoint-dir", help="default: dl_model/checkpoints[/<dataset>]")
    ap.add_argument("--promote", choices=["if-better", "always", "never"], default="if-better",
                    help="when to make the new version the production version")
    ap.add_argument("--notes", default="", help="free-text note stored with the version")
    args = ap.parse_args()
    if args.max_len is None:
        args.max_len = 256 if args.dataset == "arxiv" else 64
    return args


def main():
    args = parse_args()
    checkpoint_dir = Path(args.checkpoint_dir or dl_checkpoints_dir(args.dataset))

    resume_state = None
    if args.resume:
        run_dir = find_run(checkpoint_dir, args.resume)
        saved = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        for key in RUN_SETTINGS:
            setattr(args, key, saved.get(key, DEFAULT_DATASET if key == "dataset" else getattr(args, key)))
        resume_state = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
        print(f"Resuming {run_dir.name} after epoch {resume_state['epoch']}/{args.epochs} "
              f"(best so far: epoch {resume_state['best_epoch']}, val micro-F1 {resume_state['best_f1']:.4f})")
    else:
        run_dir = checkpoint_dir / (args.run_name or datetime.now().strftime("run-%Y%m%d-%H%M%S"))
        if (run_dir / "last.pt").exists():
            raise SystemExit(f"{run_dir} already exists; use --resume {run_dir.name} or another --run-name.")
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run_config.json").write_text(
            json.dumps({k: getattr(args, k) for k in RUN_SETTINGS}, indent=2), encoding="utf-8")
        print(f"New run: {run_dir}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    device = get_device()
    use_amp = device.type == "cuda" and not args.no_fp16
    if device.type == "cuda":
        print(f"Device: cuda ({torch.cuda.get_device_name(0)}), fp16={use_amp}")
    elif device.type == "mps":
        print("Device: Apple Silicon GPU (mps)")
    else:
        print("Device: cpu  -- WARNING: no GPU found, training will be very slow. "
              "Consider a GPU (see README) or a smaller run with --limit 5000")

    dataset, versions_dir = args.dataset, dl_versions_dir(args.dataset)
    pair_input = "abstract" in DATASETS[dataset]["text_fields"]
    print(f"Dataset: {DATASETS[dataset]['title']} (input: {' + '.join(DATASETS[dataset]['text_fields'])})")
    labels = load_labels(dataset)
    train_df, val_df, test_df = (load_split(s, dataset) for s in ("train", "val", "test"))
    if args.limit:
        train_df = train_df.head(args.limit)
        val_df = val_df.head(max(args.limit // 4, 16))
        test_df = test_df.head(max(args.limit // 4, 16))

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(labels),
        problem_type="multi_label_classification",
        id2label=dict(enumerate(labels)),
        label2id={t: i for i, t in enumerate(labels)},
    ).to(device)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()

    print("Tokenizing...")
    collate = make_collate(tokenizer)
    train_ds = PaperDataset(train_df, tokenizer, labels, args.max_len, pair_input)
    val_loader = DataLoader(PaperDataset(val_df, tokenizer, labels, args.max_len, pair_input),
                            batch_size=args.eval_batch_size, collate_fn=collate)
    test_loader = DataLoader(PaperDataset(test_df, tokenizer, labels, args.max_len, pair_input),
                             batch_size=args.eval_batch_size, collate_fn=collate)
    steps_per_epoch = math.ceil(len(train_ds) / args.batch_size)

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    # The classifier (and BERT's pooler, untrained in sentence-transformers checkpoints) start
    # from scratch, so they may get their own, higher learning rate (--head-lr).
    head_lr = args.head_lr or args.lr
    is_head = lambda n: n.startswith(("classifier.", "pre_classifier.")) or ".pooler." in n  # noqa: E731
    params = []
    for head in (False, True):
        for decay in (True, False):
            group = [p for n, p in model.named_parameters()
                     if is_head(n) == head and n.endswith(no_decay) != decay]
            if group:
                params.append({"params": group, "lr": head_lr if head else args.lr,
                               "weight_decay": args.weight_decay if decay else 0.0})
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    total_steps = math.ceil(steps_per_epoch / args.grad_accum) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * args.warmup_ratio), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    start_epoch, best_f1, best_epoch, best_thr, history = 1, -1.0, 0, 0.5, []
    if resume_state:
        model.load_state_dict(resume_state["model"])
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])
        scaler.load_state_dict(resume_state["scaler"])
        restore_rng(resume_state["rng"])
        start_epoch = resume_state["epoch"] + 1
        best_f1, best_epoch, best_thr = resume_state["best_f1"], resume_state["best_epoch"], resume_state["best_thr"]
        history = resume_state["history"]
        del resume_state

    tagger_cfg = lambda thr: {"labels": labels, "threshold": thr, "max_len": args.max_len,  # noqa: E731
                              "base_model": args.model, "dataset": dataset, "pair_input": pair_input}
    t_start, stopped_early = time.time(), False
    for epoch in range(start_epoch, args.epochs + 1):
        # A fixed seed per epoch keeps the shuffling identical whether or not the run was resumed.
        sampler = RandomSampler(train_ds, generator=torch.Generator().manual_seed(SEED + epoch))
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, collate_fn=collate)

        model.train()
        t0, running = time.time(), 0.0
        optimizer.zero_grad(set_to_none=True)
        bar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for step, batch in enumerate(bar, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            y = batch.pop("labels")
            with amp_context(device, use_amp):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), y) / args.grad_accum
            scaler.scale(loss).backward()
            running += loss.item() * args.grad_accum
            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            bar.set_postfix(loss=f"{running / step:.4f}")

        y_val, p_val = predict(model, val_loader, device, use_amp)
        thr = tune_threshold(y_val, p_val)
        val_metrics = evaluate(y_val, p_val, thr)
        improved = val_metrics["micro_f1"] > best_f1
        history.append({"epoch": epoch, "train_loss": round(running / len(train_loader), 4),
                        "val_micro_f1": round(val_metrics["micro_f1"], 4), "val_threshold": thr,
                        "seconds": round(time.time() - t0), "best": improved})
        print(f"epoch {epoch}: train loss {running / len(train_loader):.4f} | "
              f"val micro-F1 {val_metrics['micro_f1']:.4f} (thr {thr}) | {time.time() - t0:.0f}s"
              + ("  <- new best" if improved else ""))

        if improved:
            best_f1, best_epoch, best_thr = val_metrics["micro_f1"], epoch, thr
            save_model_dir(model, tokenizer, run_dir / "best", tagger_cfg(thr))
        if args.save_every_epoch:
            save_model_dir(model, tokenizer, run_dir / f"epoch_{epoch:02d}", tagger_cfg(thr))
        save_training_state(run_dir / "last.pt", {
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "rng": rng_state(),
            "best_f1": best_f1, "best_epoch": best_epoch, "best_thr": best_thr, "history": history,
        })
        (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"  checkpoint saved ({run_dir.name}/last.pt"
              + (f", best = epoch {best_epoch}" if best_epoch else "") + ")")

        if args.patience and epoch - best_epoch >= args.patience:
            print(f"No improvement for {args.patience} epoch(s): stopping early.")
            stopped_early = True
            break

    if not (run_dir / "best").exists():
        raise SystemExit("No best model found in this run.")

    # Final evaluation on the test split with the best epoch's model.
    best_dir = run_dir / "best"
    model = AutoModelForSequenceClassification.from_pretrained(best_dir).float().to(device)
    y_test, p_test = predict(model, test_loader, device, use_amp)
    test_metrics = evaluate(y_test, p_test, best_thr)
    print_metrics(f"{args.model} fine-tuned (test, best epoch {best_epoch})", test_metrics)

    # Save as a new version.
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / "model"
        shutil.copytree(best_dir, staged)
        per_tag_table(y_test, p_test, best_thr, labels).to_csv(staged / "per_tag.csv", index=False, float_format="%.4f")
        info = {
            "model": f"{args.model} (fine-tuned)",
            "dataset": dataset,
            "base_model": args.model,
            "hyperparameters": {k: getattr(args, k) for k in ("epochs", "lr", "head_lr", "batch_size", "grad_accum", "max_len",
                                                              "weight_decay", "warmup_ratio", "patience")}
                               | {"fp16": use_amp},
            "best_epoch": best_epoch,
            "epochs_run": history[-1]["epoch"],
            "stopped_early": stopped_early,
            "history": history,
            "threshold": best_thr,
            "val_metrics": {"micro_f1": best_f1, "threshold": best_thr},
            "test_metrics": {k: float(v) for k, v in test_metrics.items()},
            "data": {"dataset": dataset, "train_papers": len(train_df), "val_papers": len(val_df),
                     "test_papers": len(test_df), "tags": len(labels)},
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else device.type,
            "training_run": run_dir.name,
            "training_minutes": round((time.time() - t_start) / 60, 1),
            "notes": args.notes,
        }
        name, promoted = register(versions_dir, staged, info, promote=args.promote)

    print("\n" + describe_promotion(name, promoted, versions_dir))
    print(f"Version folder: {versions_dir / name}")
    print(f"Checkpoints:    {run_dir}  (delete it when you no longer need to resume)")
    size = sum(f.stat().st_size for f in (versions_dir / name).iterdir()) / 1e6
    if size > 100:
        print(f"WARNING: the version folder is {size:.0f} MB; files over 100 MB can't be pushed to GitHub.")


if __name__ == "__main__":
    main()
