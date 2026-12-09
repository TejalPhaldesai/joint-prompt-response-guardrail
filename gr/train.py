"""Stage 5: fine-tune one encoder under one input setting."""

import gc
import os
import shutil
import time

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    PrinterCallback,
    ProgressCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from .evaluate import binary_metrics
from .features import build_input


def to_dataset(df, tok, mode, cfg, head_only=False):
    rows = [
        build_input(
            tok,
            p,
            r,
            mode,
            cfg.max_len,
            cfg.prompt_budget,
            cfg.head_tokens,
            head_only,
            cfg.code_first,
        )
        for p, r in zip(df["prompt"], df["response"], strict=True)
    ]
    trunc = np.array([x["truncated"] for x in rows])
    ds = Dataset.from_dict(
        {
            "input_ids": [x["input_ids"] for x in rows],
            "attention_mask": [x["attention_mask"] for x in rows],
            "labels": df["label"].astype(int).tolist(),
        }
    )
    return ds, trunc


class WeightedTrainer(Trainer):
    class_weights = None

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        w = self.class_weights.to(outputs.logits.device) if self.class_weights is not None else None
        loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=w)
        return (loss, outputs) if return_outputs else loss


def _metrics_fn(eval_pred):
    logits, y = eval_pred
    p = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=-1)[:, 1].numpy()
    m = binary_metrics(np.asarray(y), p)
    return {k: (0.0 if v is None else v) for k, v in m.items()}


def class_weights(train_df):
    n, n1 = len(train_df), int(train_df["label"].sum())
    share = n1 / n
    if 0.4 <= share <= 0.6:
        return None
    return torch.tensor([n / (2 * (n - n1)), n / (2 * n1)], dtype=torch.float32)


class _TimeLimit(TrainerCallback):
    """Stops training once a run has used its time allowance; the best checkpoint so
    far is still loaded at the end, so the run remains usable."""

    def __init__(self, minutes):
        self.limit, self.t0 = minutes * 60, time.time()

    def on_epoch_end(self, args, state, control, **kw):
        if time.time() - self.t0 > self.limit:
            print(f"    time limit of {self.limit / 60:.0f} min reached, stopping", flush=True)
            control.should_training_stop = True
        return control


class _EpochPrinter(TrainerCallback):
    """Prints one line after every evaluation so a long run visibly moves."""

    def __init__(self, label):
        self.label, self.t0 = label, time.time()

    def on_evaluate(self, args, state, control, metrics=None, **kw):
        m = metrics or {}
        print(
            f"    epoch {state.epoch:.0f}/{args.num_train_epochs:g} | "
            f"val F1 {m.get('eval_f1', float('nan')):.4f} | "
            f"PR-AUC {m.get('eval_pr_auc', float('nan')):.4f} | "
            f"{time.time() - self.t0:.0f}s into this run",
            flush=True,
        )


def run(
    cfg,
    encoder,
    mode,
    lr,
    seed,
    train_df,
    val_df,
    test_df,
    tmp_dir,
    head_only=False,
    keep_model_dir=None,
):
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(encoder)
    model = AutoModelForSequenceClassification.from_pretrained(encoder, num_labels=2)
    tr, _ = to_dataset(train_df, tok, mode, cfg, head_only)
    va, _ = to_dataset(val_df, tok, mode, cfg, head_only)
    te, te_trunc = to_dataset(test_df, tok, mode, cfg, head_only)
    per_device = min(cfg.batch_size, cfg.per_device_batch)
    accum = max(1, cfg.batch_size // per_device)
    steps_per_epoch = int(np.ceil(len(tr) / (per_device * accum)))
    warmup = int(np.ceil(0.1 * steps_per_epoch * cfg.max_epochs))  # 10% linear warm-up
    args = TrainingArguments(
        output_dir=tmp_dir,
        seed=seed,
        learning_rate=lr,
        weight_decay=0.01,
        per_device_train_batch_size=per_device,
        per_device_eval_batch_size=cfg.eval_batch,
        gradient_accumulation_steps=accum,
        num_train_epochs=cfg.max_epochs,
        warmup_steps=warmup,
        lr_scheduler_type="linear",
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model=cfg.best_metric,
        greater_is_better=True,
        report_to="none",
        logging_strategy="epoch",
        disable_tqdm=True,  # replaced by a one-line-per-epoch progress callback
        dataloader_num_workers=2,
    )
    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=tr,
        eval_dataset=va,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=_metrics_fn,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=cfg.patience),
            _EpochPrinter(os.path.basename(tmp_dir)),
            *([_TimeLimit(cfg.max_run_minutes)] if cfg.max_run_minutes else []),
        ],
    )
    for cb in (PrinterCallback, ProgressCallback):
        trainer.remove_callback(cb)
    trainer.class_weights = class_weights(train_df)
    t0 = time.time()
    trainer.train()
    train_s = time.time() - t0
    evals = [h for h in trainer.state.log_history if "eval_f1" in h]
    best = max(evals, key=lambda h: h[f"eval_{cfg.best_metric}"])
    val_p = torch.softmax(torch.tensor(trainer.predict(va).predictions, dtype=torch.float32), -1)[
        :, 1
    ].numpy()
    test_p = torch.softmax(torch.tensor(trainer.predict(te).predictions, dtype=torch.float32), -1)[
        :, 1
    ].numpy()
    if keep_model_dir:
        trainer.save_model(keep_model_dir)
        tok.save_pretrained(keep_model_dir)
    out = {
        "encoder": encoder,
        "mode": mode,
        "lr": lr,
        "seed": seed,
        "head_only": head_only,
        "best_epoch": int(round(best["epoch"])),
        "epochs_run": int(round(evals[-1]["epoch"])),
        "val": binary_metrics(val_df["label"].values, val_p),
        "train_seconds": round(train_s, 1),
        # per-epoch learning curve for the thesis graphs
        "history": [
            {
                "epoch": round(h["epoch"], 2),
                "val_f1": h.get("eval_f1"),
                "val_pr_auc": h.get("eval_pr_auc"),
                "val_loss": h.get("eval_loss"),
                "val_seconds": h.get("eval_runtime"),
                "train_loss": next(
                    (
                        g["loss"]
                        for g in trainer.state.log_history
                        if "loss" in g and abs(g["epoch"] - h["epoch"]) < 1e-6
                    ),
                    None,
                ),
            }
            for h in evals
        ],
        "class_weights": (
            None if trainer.class_weights is None else trainer.class_weights.tolist()
        ),
        "val_p": val_p.tolist(),
        "test_p": test_p.tolist(),
        "test_truncated": te_trunc.tolist(),
    }
    out["val_seconds_total"] = round(sum(h["val_seconds"] or 0 for h in out["history"]), 1)
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return out


@torch.inference_mode()
def measure_latency(model_dir, df, mode, cfg, device="cuda", warmup=20, n=None, seed=0):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    rows = list(zip(df["prompt"], df["response"], strict=True))
    if n and n < len(rows):
        rng = np.random.default_rng(seed)
        rows = [rows[i] for i in rng.choice(len(rows), n, replace=False)]

    def one(p, r, model=model):
        x = build_input(
            tok, p, r, mode, cfg.max_len, cfg.prompt_budget, cfg.head_tokens, False, cfg.code_first
        )
        ids = torch.tensor([x["input_ids"]], device=device)
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
        return torch.softmax(logits.float(), -1)[0, 1].item()

    for p, r in rows[:warmup]:
        one(p, r)
    times = []
    for p, r in rows:
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        one(p, r)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    del model
    return {
        "median_ms": round(float(np.median(times)), 1),
        "p95_ms": round(float(np.percentile(times, 95)), 1),
        "n_pairs": len(times),
    }


def predict(model_dir, df, mode, cfg, batch=None):
    """Unsafe probability for every pair in df with a saved model."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    batch = batch or cfg.eval_batch
    ds, trunc = to_dataset(df, tok, mode, cfg)
    coll = DataCollatorWithPadding(tok)
    out = []
    with torch.no_grad():
        for i in range(0, len(ds), batch):
            b = coll(
                [
                    {k: ds[j][k] for k in ("input_ids", "attention_mask")}
                    for j in range(i, min(i + batch, len(ds)))
                ]
            )
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast(device, enabled=device == "cuda"):
                logits = model(**b).logits
            out.extend(torch.softmax(logits.float(), -1)[:, 1].tolist())
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.array(out), trunc
