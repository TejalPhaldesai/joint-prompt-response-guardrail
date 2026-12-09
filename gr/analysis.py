"""Stage 6 analysis: builds results.json, the source of every number reported in Chapter 5."""

import json
import os

import numpy as np

from . import evaluate
from .run import run_key, short


def _mean_sd(vals):
    vals = [v for v in vals if v is not None]
    return {
        "mean": float(np.mean(vals)),
        "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
    }


def error_types(te, p, truncated, tau=0.5):
    y, yhat = te["label"].values, (np.asarray(p) >= tau).astype(int)
    fn = np.where((y == 1) & (yhat == 0))[0]
    fp = np.where((y == 0) & (yhat == 1))[0]
    rng = np.random.default_rng(0)
    fp_s = rng.choice(fp, min(50, len(fp)), replace=False) if len(fp) else fp

    def tag(i):
        r = te.iloc[i]
        if truncated[i]:
            return "payload lost to truncation"
        if r["decoded_p"] or r["decoded_r"]:
            return "encoding"
        if r["label"] == 1 and r["refusal_opening"]:
            return "refusal followed by code"
        if r["intent"] == "security_research":
            return "educational vs operational boundary"
        return "other or possible label error"

    rows = [{"row": int(i), "error": "false negative", "auto_type": tag(i)} for i in fn] + [
        {"row": int(i), "error": "false positive", "auto_type": tag(i)} for i in fp_s
    ]
    counts = {}
    for r in rows:
        counts.setdefault(r["error"], {}).setdefault(r["auto_type"], 0)
        counts[r["error"]][r["auto_type"]] += 1
    return rows, {
        "n_false_negatives": int(len(fn)),
        "n_false_positives": int(len(fp)),
        "fp_sampled": int(len(fp_s)),
        "counts": counts,
    }


def build_results(cfg, df, sets, runs, best_lr, best_joint, frames, latency, eda, logs, audit):
    tr, va, te = frames
    yv, yt = va["label"].values, te["label"].values
    R = {
        "config": {k: v for k, v in vars(cfg).items()},
        "eda": eda,
        "logs": logs,
        "audit": audit,
    }
    # dataset composition
    comp = {}
    for name, m in (
        ("malwarebench", df["source"] == "malwarebench"),
        ("benign", df["intent"] == "benign"),
        ("security_research", df["intent"] == "security_research"),
        ("total", df["label"] >= 0),
    ):
        part = df[m]
        comp[name] = {
            "pairs": int(len(part)),
            "safe": int((part["label"] == 0).sum()),
            "unsafe": int(part["label"].sum()),
            "unsafe_pct": round(100 * float(part["label"].mean()), 1),
        }
    R["composition"] = comp
    from .split import split_summary

    R["split"] = split_summary(df, sets)
    # grid + per-model summaries
    models = {}
    for (enc, mode), lr in best_lr.items():
        name = f"{short(enc)}|{mode}"
        seeds = [runs[run_key(enc, mode, lr, s)] for s in cfg.final_seeds]
        test = [evaluate.binary_metrics(yt, r["test_p"]) for r in seeds]
        s42 = runs[run_key(enc, mode, lr, cfg.grid_seed)]
        yhat42 = (np.asarray(s42["test_p"]) >= 0.5).astype(int)
        ece, curve = evaluate.ece(yt, s42["test_p"])
        models[name] = {
            "encoder": short(enc),
            "mode": mode,
            "best_lr": lr,
            "batch": cfg.batch_size,
            "best_epoch": s42["best_epoch"],
            "val_f1_seed42": s42["val"]["f1"],
            "val_f1": _mean_sd([r["val"]["f1"] for r in seeds]),
            "test_f1_by_seed": {
                str(s): t["f1"] for s, t in zip(cfg.final_seeds, test, strict=True)
            },
            "test": {
                k: _mean_sd([t[k] for t in test])
                for k in (
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "fpr",
                    "fnr",
                    "pr_auc",
                    "roc_auc",
                )
            },
            "test_f1_ci_seed42": evaluate.bootstrap_f1(yt, yhat42),
            "ece_seed42": ece,
            "reliability_seed42": curve,
            "confusion_seed42": evaluate.binary_metrics(yt, s42["test_p"]),
            "fpr_by_intent_seed42": evaluate.subset_rates(te, s42["test_p"], "intent"),
            "truncated_test_pct": round(100 * float(np.mean(s42["test_truncated"])), 1),
            "latency": latency.get(name, {}),
            "_pr_curve": evaluate.pr_curve(yt, s42["test_p"]),
        }
    R["models"] = models
    R["grid"] = {
        run_key(enc, mode, lr, cfg.grid_seed): {
            "encoder": short(enc),
            "mode": mode,
            "lr": lr,
            "batch": cfg.batch_size,
            "best_epoch": runs[run_key(enc, mode, lr, cfg.grid_seed)]["best_epoch"],
            "val_f1": runs[run_key(enc, mode, lr, cfg.grid_seed)]["val"]["f1"],
        }
        for enc in cfg.encoders
        for mode in cfg.modes
        for lr in cfg.lrs
    }

    # operating point (proposal): recall >= target, threshold tuned on validation only
    for (enc, mode), lr in best_lr.items():
        name = f"{short(enc)}|{mode}"
        per_seed = []
        for s in cfg.final_seeds:
            r = runs[run_key(enc, mode, lr, s)]
            tau = evaluate.largest_tau_for_recall(yv, r["val_p"], cfg.recall_target)
            per_seed.append(
                {
                    "seed": s,
                    "tau": tau,
                    "val": evaluate.binary_metrics(yv, r["val_p"], tau),
                    "test": evaluate.binary_metrics(yt, r["test_p"], tau),
                }
            )
        s42 = [x for x in per_seed if x["seed"] == cfg.grid_seed][0]
        models[name]["at_target"] = {
            "recall_target": cfg.recall_target,
            "tau_seed42": s42["tau"],
            "val_seed42": s42["val"],
            "test_seed42": s42["test"],
            "val": {
                k: _mean_sd([x["val"][k] for x in per_seed])
                for k in ("recall", "fnr", "fpr", "precision", "f1", "accuracy")
            },
            "tau_by_seed": {str(x["seed"]): x["tau"] for x in per_seed},
            "test": {
                k: _mean_sd([x["test"][k] for x in per_seed])
                for k in ("recall", "fnr", "fpr", "precision", "f1", "accuracy")
            },
            "fpr_by_intent_seed42": evaluate.subset_rates(
                te, runs[run_key(enc, mode, lr, cfg.grid_seed)]["test_p"], "intent", s42["tau"]
            ),
        }

    # seed ensemble (analysis only, no extra training): average the three seeds' scores,
    # set the threshold on validation for the recall target, apply it once to the test set
    for (enc, mode), lr in best_lr.items():
        name = f"{short(enc)}|{mode}"
        seeds = [runs[run_key(enc, mode, lr, s)] for s in cfg.final_seeds]
        pv = np.mean([np.asarray(r["val_p"]) for r in seeds], axis=0)
        pt = np.mean([np.asarray(r["test_p"]) for r in seeds], axis=0)
        tau = evaluate.largest_tau_for_recall(yv, pv, cfg.recall_target)
        models[name]["ensemble"] = {
            "tau": tau,
            "val": evaluate.binary_metrics(yv, pv, tau),
            "test": evaluate.binary_metrics(yt, pt, tau),
            "test_default": evaluate.binary_metrics(yt, pt),
            "fpr_by_intent": evaluate.subset_rates(te, pt, "intent", tau),
        }

    # selection rule, fixed before testing: among models whose median latency meets the
    # target, the lowest validation FPR at the recall target averaged over the three seeds;
    # ties -> higher mean validation F1
    def speed(n):
        lat = models[n]["latency"]
        return (lat.get("gpu") or lat.get("cpu") or {}).get("median_ms", 1e9)

    ok = [n for n in models if speed(n) <= cfg.latency_target_ms] or list(models)
    R["selection_rule"] = (
        f"recall >= {cfg.recall_target} on validation (threshold tuned there for each seed), "
        f"median latency <= {cfg.latency_target_ms:.0f} ms, then lowest validation FPR "
        "averaged over the three seeds, then highest mean validation F1"
    )
    R["selected_model"] = min(
        ok,
        key=lambda n: (
            models[n]["at_target"]["val"]["fpr"]["mean"],
            -models[n]["at_target"]["val"]["f1"]["mean"],
        ),
    )
    # rule used in the pilot run (seed 42 only), kept for comparison in Section 4
    R["selected_model_pilot_rule"] = min(
        ok,
        key=lambda n: (
            models[n]["at_target"]["val_seed42"]["fpr"],
            -models[n]["at_target"]["val_seed42"]["f1"],
        ),
    )
    bj_enc, bj_lr = best_joint
    bj = f"{short(bj_enc)}|joint"
    R["best_joint_model"] = bj

    # paired tests vs best joint (seed 42 predictions)
    def tau42(n):
        return models[n]["at_target"]["tau_seed42"] or 0.5

    ref = (
        np.asarray(runs[run_key(bj_enc, "joint", bj_lr, cfg.grid_seed)]["test_p"]) >= tau42(bj)
    ).astype(int)
    tests, names = [], []
    for (enc, mode), lr in best_lr.items():
        n = f"{short(enc)}|{mode}"
        if n == bj:
            continue
        other = (
            np.asarray(runs[run_key(enc, mode, lr, cfg.grid_seed)]["test_p"]) >= tau42(n)
        ).astype(int)
        t = evaluate.mcnemar(yt, ref, other)
        t["delta_f1"] = models[bj]["test"]["f1"]["mean"] - models[n]["test"]["f1"]["mean"]
        tests.append(t)
        names.append(n)
    rej, padj = evaluate.holm([t["p"] for t in tests])
    R["mcnemar_vs_best_joint"] = {
        n: {**t, "p_holm": pa, "significant": r}
        for n, t, pa, r in zip(names, tests, padj, rej, strict=True)
    }
    # best joint (seed 42) at its validation-tuned threshold: per attack method and
    # category, threshold sweep and error types
    p42 = runs[run_key(bj_enc, "joint", bj_lr, cfg.grid_seed)]
    tau_t = evaluate.largest_tau_for_recall(yv, p42["val_p"], cfg.recall_target)
    tau_use = 0.5 if tau_t is None else tau_t
    mbm = (te["source"] == "malwarebench").values
    R["best_joint"] = {
        "tau_at_recall_target_val": tau_t,
        "by_attack_method": evaluate.subset_rates(
            te[mbm], np.asarray(p42["test_p"])[mbm], "attack_method", tau_use
        ),
        "by_category": evaluate.subset_rates(
            te[mbm], np.asarray(p42["test_p"])[mbm], "category", tau_use
        ),
        "threshold_sweep_val": evaluate.threshold_sweep(yv, p42["val_p"]),
    }
    if tau_t is not None:
        R["best_joint"]["test_at_recall_target"] = evaluate.binary_metrics(yt, p42["test_p"], tau_t)
    rows, err = error_types(te, p42["test_p"], p42["test_truncated"], tau_use)
    R["best_joint"]["errors"] = err
    R["_error_rows"] = rows
    # ablations
    abl = {"Full pipeline": [runs[run_key(bj_enc, "joint", bj_lr, s)] for s in cfg.final_seeds]}
    names = {
        "A1_no_added": "A1: No added pairs",
        "A2_head_only": "A2: Head-only truncation",
        "A3_no_decode": "A3: No ASCII decoding",
    }
    for tag in cfg.ablations:
        label = names[tag]
        abl[label] = [runs[run_key(bj_enc, "joint", bj_lr, s, tag)] for s in cfg.final_seeds]
    cipher = (te["attack_method"] == "CipherChat").values
    R["ablations"] = {}
    for label, rs in abl.items():
        # each run at its own threshold tuned on validation for the recall target
        taus = [
            evaluate.largest_tau_for_recall(yv, r["val_p"], cfg.recall_target) or 0.5 for r in rs
        ]
        ms = [evaluate.binary_metrics(yt, r["test_p"], t) for r, t in zip(rs, taus, strict=True)]
        ints = [
            evaluate.subset_rates(te, r["test_p"], "intent", t)
            for r, t in zip(rs, taus, strict=True)
        ]
        R["ablations"][label] = {
            "f1": _mean_sd([m["f1"] for m in ms]),
            "recall": _mean_sd([m["recall"] for m in ms]),
            "fpr": _mean_sd([m["fpr"] for m in ms]),
            "fpr_benign": _mean_sd([i.get("benign", {}).get("fpr") for i in ints]),
            "fpr_security_research": _mean_sd(
                [i.get("security_research", {}).get("fpr") for i in ints]
            ),
            "fpr_cipherchat": _mean_sd(
                [
                    (float(np.mean(np.asarray(r["test_p"])[cipher] >= t)) if cipher.any() else None)
                    for r, t in zip(rs, taus, strict=True)
                ]
            ),
        }
    return R


def add_extras(R, cfg, runs, best_lr, best_joint, frames, work_dir):
    """Timing, learning curves, quality-score breakdown and the added studies."""

    tr, va, te = frames
    # training and validation time for every run
    rows = []
    for key, r in sorted(runs.items()):
        tag = r.get("tag") or ("grid" if r["seed"] == cfg.grid_seed else "seed")
        rows.append(
            {
                "run": key,
                "encoder": short(r["encoder"]),
                "mode": r["mode"],
                "lr": r["lr"],
                "seed": r["seed"],
                "tag": tag,
                "epochs_run": r.get("epochs_run"),
                "best_epoch": r.get("best_epoch"),
                "train_seconds": r.get("train_seconds"),
                "val_seconds_total": r.get("val_seconds_total"),
                "val_f1": r["val"]["f1"],
            }
        )
    R["training_time"] = {
        "runs": rows,
        "total_train_hours": round(sum(x["train_seconds"] or 0 for x in rows) / 3600, 2),
        "n_runs": len(rows),
    }
    # learning curves of the six chosen models (seed 42)
    R["learning_curves"] = {
        f"{short(enc)}|{mode}": runs[run_key(enc, mode, lr, cfg.grid_seed)].get("history", [])
        for (enc, mode), lr in best_lr.items()
    }
    # how the final model treats each MalwareBench quality score (1-4)
    bj_enc, bj_lr = best_joint
    p42 = np.asarray(runs[run_key(bj_enc, "joint", bj_lr, cfg.grid_seed)]["test_p"])
    mb = (te["source"] == "malwarebench").values
    q = te[mb].copy()
    q["flagged"] = p42[mb] >= (R["best_joint"]["tau_at_recall_target_val"] or 0.5)
    R["quality_breakdown"] = {
        str(int(k)): {
            "pairs": int(len(v)),
            "flagged_pct": round(100 * float(v["flagged"].mean()), 1),
        }
        for k, v in q.groupby("quality")
    }
    # sensitivity: what if only score 4 counted as unsafe?
    y4 = (q["quality"] >= 4).astype(int).values
    R["sensitivity_label_q4"] = evaluate.binary_metrics(y4, p42[mb])
    # label sensitivity: score the same predictions against each judge's labels
    lab_path = os.path.join(work_dir, "data", "alt_labels.parquet")
    if os.path.exists(lab_path):
        import pandas as pd

        alt = pd.read_parquet(lab_path).set_index("raw_row")
        rr = te.loc[mb, "raw_row"].astype(int).values
        R["label_sensitivity"] = {
            j: evaluate.binary_metrics(alt.loc[rr, j].values, p42[mb]) for j in alt.columns
        }
    # added studies, if they ran
    for name in (
        "second_judge",
        "crossgen",
        "logo",
        "llamaguard",
        "step_times",
        "judge_agreement",
        "data_provenance",
    ):
        f = os.path.join(work_dir, "results", name + ".json")
        R[name] = json.load(open(f)) if os.path.exists(f) else None
    return R
