"""Train the Paperweight char-level model on CPU.

Everything is logged to train/runs/<run>/metrics.jsonl so the numbers in
STATUS.md can be traced to a run rather than remembered.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import Config, TinyGPT

ROOT = Path(__file__).resolve().parent.parent
TOK = ROOT / "data" / "tokenized"


def get_batch(data: np.ndarray, batch: int, ctx: int, gen: np.random.Generator):
    ix = gen.integers(0, len(data) - ctx - 1, size=batch)
    x = np.stack([data[i:i + ctx] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + 1 + ctx] for i in ix]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def evaluate(model: TinyGPT, data: np.ndarray, ctx: int, batches: int, batch: int,
             gen: np.random.Generator) -> dict:
    model.eval()
    losses, correct, total, skipped = [], 0, 0, 0
    for _ in range(batches):
        x, y = get_batch(data, batch, ctx, gen)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        # Rare tokens can drive a single window's logits to infinity, and one such window makes
        # the mean loss NaN while top-1 stays perfectly meaningful. Averaging over the finite
        # batches and reporting how many were dropped is honest; reporting NaN is not.
        if not torch.isfinite(loss):
            skipped += 1
            continue
        losses.append(loss.item())
        correct += (logits.argmax(-1) == y).sum().item()
        total += y.numel()
    model.train()
    if not losses:
        return {"val_loss": float("nan"), "val_ppl": float("nan"), "val_top1": 0.0,
                "skipped": skipped}
    mean = sum(losses) / len(losses)
    return {"val_loss": mean, "val_ppl": math.exp(mean), "val_top1": correct / total,
            "skipped": skipped}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=time.strftime("run-%Y%m%d-%H%M%S"))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--n-layer", type=int, default=3)
    ap.add_argument("--n-head", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--data-dir", default="data/tokenized",
                    help="token directory: data/tokenized (char) or data/tokenized_word")
    ap.add_argument("--resume", action="store_true",
                    help="continue from train/runs/<run>/model.pt instead of starting over")
    ap.add_argument("--ckpt-every", type=int, default=250,
                    help="save a rolling checkpoint every N steps, not just on improvement")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    gen = np.random.default_rng(args.seed)

    tok_dir = ROOT / args.data_dir
    train_ids = np.load(tok_dir / "train.npy")
    val_ids = np.load(tok_dir / "val.npy")
    vocab = json.loads((tok_dir / "vocab.json").read_text())
    cfg = Config(vocab_size=len(vocab["itos"]), n_layer=args.n_layer, n_head=args.n_head,
                 d_model=args.d_model, ctx=args.ctx)
    model = TinyGPT(cfg)
    n_params = model.n_params()

    run_dir = ROOT / "train" / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)

    # Resume before the log is opened, so a resumed run appends rather than
    # overwriting the history it is continuing from.
    start_step, best = 0, float("inf")
    # Prefer the rolling checkpoint over the best-only one: after a crash the
    # rolling file is the closest thing to where the run actually stopped.
    for name in ("last.pt", "model.pt"):
        resume_path = run_dir / name
        if args.resume and resume_path.exists():
            ck = torch.load(resume_path, map_location="cpu", weights_only=False)
            # A rolling checkpoint is the first thing a diverged run poisons: every tensor goes
            # NaN while the metadata still reports the last good val_loss. Check the weights, not
            # the label, or resume continues the wreckage and looks like it is working.
            if not all(torch.isfinite(v).all() for v in ck["state"].values()
                       if hasattr(v, "numel")):
                print(json.dumps({"skipping_checkpoint": str(resume_path),
                                  "reason": "non-finite weights"}))
                continue
            if ck["cfg"]["d_model"] != cfg.d_model or ck["cfg"]["n_layer"] != cfg.n_layer:
                raise SystemExit(
                    f"cannot resume: {name} is d={ck['cfg']['d_model']} "
                    f"L={ck['cfg']['n_layer']}, args are d={cfg.d_model} L={cfg.n_layer}")
            model.load_state_dict(ck["state"])
            start_step = int(ck["step"])
            best = float(ck["val_loss"])
            print(json.dumps({"resumed_from": str(resume_path), "step": start_step,
                              "val_loss": round(best, 4)}))
            break
    else:
        if args.resume:
            print(json.dumps({"resume_requested": True, "found": False,
                              "note": "starting fresh"}))

    log = (run_dir / "metrics.jsonl").open("a" if start_step else "w", encoding="utf-8")
    meta = {"args": vars(args), "n_params": n_params, "cfg": cfg.__dict__,
            "train_tokens": int(len(train_ids)), "val_tokens": int(len(val_ids)),
            "torch": torch.__version__, "threads": torch.get_num_threads(),
            "start_step": start_step}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({"n_params": n_params, "run_dir": str(run_dir),
                      "start_step": start_step}))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99),
                            weight_decay=0.01)
    # `best` was set during resume and must not be reset here.
    t_start = time.time()
    ema = None
    nan_streak = 0
    for step in range(start_step + 1, args.steps + 1):
        lr = args.lr * min(step / max(args.warmup, 1), 1.0) if step <= args.warmup else \
            args.lr * 0.5 * (1 + math.cos(math.pi * (step - args.warmup) /
                                          max(args.steps - args.warmup, 1)))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = get_batch(train_ids, args.batch, args.ctx, gen)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

        # One bad batch used to be permanent. clip_grad_norm_ computes the total norm of the
        # gradients, and if any of them is NaN the clip scale is NaN, which multiplies every
        # gradient by NaN. From then on the weights are NaN, the loss is NaN, and the run keeps
        # going while looking busy. So: skip the batch, and only give up if it happens three
        # steps running, which means a real divergence rather than one pathological sample.
        if not torch.isfinite(loss):
            nan_streak += 1
            print(json.dumps({"step": step, "skipped": "non-finite loss",
                              "streak": nan_streak}), flush=True)
            if nan_streak >= 3:
                raise SystemExit("aborting: loss non-finite for 3 consecutive steps")
            continue

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gnorm):
            nan_streak += 1
            print(json.dumps({"step": step, "skipped": "non-finite gradient",
                              "streak": nan_streak}), flush=True)
            opt.zero_grad(set_to_none=True)
            if nan_streak >= 3:
                raise SystemExit("aborting: gradients non-finite for 3 consecutive steps")
            continue
        nan_streak = 0
        opt.step()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()

        if step % 25 == 0:
            rec = {"step": step, "train_loss": round(ema, 4), "lr": lr,
                   "elapsed_s": round(time.time() - t_start, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)

        # Rolling checkpoint, separate from the best-only one below. Without this
        # a power cut loses everything since the last improvement, which is exactly
        # what happened: 4 hours of wall clock, back to step zero.
        if args.ckpt_every and step % args.ckpt_every == 0 and step != start_step:
            torch.save({
                "state": model.state_dict(),
                "cfg": cfg.__dict__,
                "vocab": vocab["itos"],
                "is_word": vocab.get("is_word"),
                "step": step,
                "val_loss": best if best != float("inf") else float(ema),
                "n_params": n_params,
                "rolling": True,
            }, run_dir / "last.pt")

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(model, val_ids, args.ctx, args.eval_batches, args.batch, gen)
            ev.update({"step": step, "kind": "eval",
                       "elapsed_s": round(time.time() - t_start, 1),
                       "train_loss": round(ema, 4)})
            log.write(json.dumps(ev) + "\n")
            log.flush()
            print(json.dumps(ev), flush=True)
            if ev["val_loss"] < best:
                best = ev["val_loss"]
                torch.save({
                    "state": model.state_dict(),
                    "cfg": cfg.__dict__,
                    "vocab": vocab["itos"],
                    "is_word": vocab.get("is_word"),
                    "step": step,
                    "val_loss": best,
                    "n_params": n_params,
                }, run_dir / "model.pt")

    total_s = time.time() - t_start
    final = evaluate(model, val_ids, args.ctx, 60, args.batch, gen)
    summary = {"run": args.run, "tag": args.tag, "n_params": n_params,
               "steps": args.steps, "batch": args.batch, "ctx": args.ctx,
               "wall_s": round(total_s, 1),
               "tokens_seen": args.steps * args.batch * args.ctx,
               "best_val_loss": round(best, 4), "best_val_ppl": round(math.exp(best), 3),
               "final": {k: round(v, 4) for k, v in final.items()},
               "checkpoint": str(run_dir / "model.pt")}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    log.close()
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
