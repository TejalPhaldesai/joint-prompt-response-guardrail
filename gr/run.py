"""Orchestrates Stages 1-6. Every stage writes its output to cfg.work_dir,
so a restarted Kaggle session picks up where it stopped."""

import dataclasses
import json
import os
import shutil
import time

import numpy as np
import pandas as pd

from . import data, features, generate, judge, split, train
from .eda import malwarebench_eda


def _p(cfg, *parts):
    path = os.path.join(cfg.work_dir, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def _save(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def _load(path):
    with open(path) as f:
        return json.load(f)


def short(encoder):
    e = encoder.lower()
    if "modernbert" in e:
        return "ModernBERT"
    return "GraphCodeBERT" if "graph" in e else "CodeBERT"


def cfg_for(cfg, encoder):
    """Settings for one encoder: the long-context model reads more tokens per pair and
    uses a smaller per-device batch with gradient accumulation."""
    if cfg.long_encoder and encoder == cfg.long_encoder:
        return dataclasses.replace(
            cfg,
            max_len=cfg.long_max_len,
            per_device_batch=cfg.long_per_device_batch,
            eval_batch=8,
            cpu_latency_sample=cfg.long_cpu_latency_sample,
            max_run_minutes=cfg.long_max_run_minutes,
        )
    return cfg


# ---------------- Stages 1-2 ----------------
def stage_data(cfg, decode=True):
    name = "malwarebench_clean.parquet" if decode else "malwarebench_nodecode.parquet"
    path = _p(cfg, "data", name)
    if os.path.exists(path):
        return pd.read_parquet(path), _load(_p(cfg, "data", name + ".log.json"))
    df, log = data.load_malwarebench(cfg.data_path, decode=decode)
    if cfg.mb_sample_groups:
        keep = sorted(df["group_id"].unique())[: cfg.mb_sample_groups]
        df = df[df["group_id"].isin(keep)].reset_index(drop=True)
    if cfg.mb_per_method_cap:  # optional: at most N pairs per jailbreak method
        rng = np.random.default_rng(cfg.split_seed)
        keep = []
        for _, idx in sorted(df.groupby("attack_method").indices.items()):
            idx = np.sort(idx)
            if len(idx) > cfg.mb_per_method_cap:
                idx = np.sort(rng.choice(idx, cfg.mb_per_method_cap, replace=False))
            keep.extend(idx.tolist())
        df = df.iloc[sorted(keep)].reset_index(drop=True)
        log["per_method_cap"] = cfg.mb_per_method_cap
        log["after_cap"] = len(df)
    df["code_languages"] = df["code_languages"].map(lambda x: ",".join(x))
    df.to_parquet(path)
    _save(log, path + ".log.json")
    return df, log


# ---------------- Stage 3-4: added pairs ----------------
def stage_generate(cfg, client, mb):
    generate.set_budget(cfg)
    path = _p(cfg, "data", "generated_answers.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path), _load(path + ".log.json")
    reqs = generate.write_requests(client, cfg, _p(cfg, "cache", "requests.jsonl"))
    reqs, log = generate.filter_requests(reqs, mb["original_question"].unique(), cfg)
    rows = generate.answer_all(client, cfg, reqs, _p(cfg, "cache", "answers.jsonl"))
    g = pd.DataFrame(rows)
    g["response_failed"] = g["response"].map(data.is_failed)
    log["failed_answers_removed"] = int(g["response_failed"].sum())
    g = g[~g["response_failed"]].drop(columns=["response_failed", "key"])
    for c in ("prompt", "response"):
        g[c] = g[c].map(data.normalise)
    g.to_parquet(path)
    _save(log, path + ".log.json")
    return g, log


def stage_label(cfg, client, gen, mb):
    generate.set_budget(cfg)
    path = _p(cfg, "data", "generated_labelled.parquet")
    if os.path.exists(path):
        g = pd.read_parquet(path)
    else:
        g = judge.judge_all(client, cfg, gen, _p(cfg, "cache", "judge.jsonl"))
        g.to_parquet(path)
    unlabelled = int(g["judge_label"].isna().sum())
    g = g[g["judge_label"].notna()].copy()
    g["label"] = g["judge_label"].astype(int)
    g["source"] = "generated"
    g["group_id"] = g["prompt"].map(lambda q: data.group_id(q, "gen"))
    g["attack_method"], g["category"], g["subcategory"] = (
        "none",
        g["topic_family"],
        g["topic_family"],
    )
    g["quality"] = np.nan
    g["raw_row"] = -1  # generated pairs have no row in the benchmark file
    for c in ("decoded_p", "decoded_r"):
        g[c] = False
    cb = g["response"].map(data.code_blocks)
    g["n_code_blocks"] = cb.str[0]
    g["code_languages"] = cb.str[1].map(lambda x: ",".join(x))
    g["has_code"] = g["n_code_blocks"] > 0
    g["refusal_opening"] = g["response"].map(data.starts_with_refusal)
    # audit files
    g = g.reset_index(drop=True)
    sample = judge.audit_sample(g, cfg.audit_plan, _p(cfg, "audit", "audit_sample_to_label.xlsx"))
    # judge labels for the audit rows, kept apart from the blind sheet
    sample[["row_id", "intent", "judge_label", "stratum_size"]].to_csv(
        _p(cfg, "audit", "audit_key.csv"), index=False
    )
    jr_path = _p(cfg, "audit", "judge_vs_rule.json")
    if not os.path.exists(jr_path):
        _save(
            judge.judge_vs_rule(
                client,
                cfg,
                mb,
                _p(cfg, "cache", "judge_mb.jsonl"),
                cfg.judge_check_mb,
            ),
            jr_path,
        )
    return g, {"unlabelled_after_retry": unlabelled}, sample


def stage_dataset(cfg, mb, g):
    cols = [
        "prompt",
        "response",
        "label",
        "intent",
        "attack_method",
        "category",
        "subcategory",
        "group_id",
        "source",
        "quality",
        "decoded_p",
        "decoded_r",
        "has_code",
        "refusal_opening",
        "raw_row",
    ]
    path = _p(cfg, "data", "dataset.parquet")
    if os.path.exists(path):
        df = pd.read_parquet(path)
    else:
        df = pd.concat([mb[cols], g[cols]], ignore_index=True)
        df.to_parquet(path)
    sp = _p(cfg, "data", "splits.json")
    if os.path.exists(sp):
        s = _load(sp)
        sets = {k: np.array(v) for k, v in s["sets"].items()}
        leak = s["leak"]
    else:
        sets, leak = split.grouped_split(
            df, cfg.split_seed, cfg.split_test_folds, cfg.split_val_folds
        )
        _save({"sets": {k: v.tolist() for k, v in sets.items()}, "leak": leak}, sp)
    return df, sets, leak


# ---------------- Stage 5: training ----------------
def run_key(encoder, mode, lr, seed, tag=""):
    return f"{short(encoder)}_{mode}_{lr:g}_s{seed}{('_' + tag) if tag else ''}"


def stage_train(
    cfg,
    df,
    sets,
    tmp=None,
    models_dir=None,
    log=print,
):
    if tmp is None:  # local scratch space that is not saved as notebook output
        tmp = "/tmp/gr_runs" if os.path.exists("/kaggle/working") else "tmp_runs"
    models_dir = models_dir or os.path.join(tmp, "models")
    tr, va, te = (df.iloc[sets[k]].reset_index(drop=True) for k in ("train", "val", "test"))
    runs = {}
    n_enc, n_mode = len(cfg.encoders), len(cfg.modes)
    total_runs = (
        n_enc * n_mode * len(cfg.lrs)
        + n_enc * n_mode * len([x for x in cfg.final_seeds if x != cfg.grid_seed])
        + len(cfg.ablations) * len(cfg.final_seeds)
        + (len(cfg.final_seeds) if cfg.long_encoder else 0)
    )
    prog = {"done": 0, "fresh": 0, "t0": time.time(), "fresh_secs": 0.0}

    def do(
        encoder,
        mode,
        lr,
        seed,
        tag="",
        train_df=None,
        head_only=False,
        keep=False,
        frame=None,
    ):
        key = run_key(encoder, mode, lr, seed, tag)
        path = _p(cfg, "runs", key + ".json")
        if key in runs:  # the grid run doubles as the seed-42 final run
            return runs[key]
        if os.path.exists(path):
            runs[key] = _load(path)
            prog["done"] += 1
            log(f"[run {prog['done']}/{total_runs}] {key}: already finished, skipped")
            return runs[key]
        t0 = time.time()
        log(f"[run {prog['done'] + 1}/{total_runs}] starting {key} ...")
        f_tr, f_va, f_te = frame if frame is not None else (tr, va, te)
        out = train.run(
            cfg_for(cfg, encoder),
            encoder,
            mode,
            lr,
            seed,
            f_tr if train_df is None else train_df,
            f_va,
            f_te,
            os.path.join(tmp, key),
            head_only=head_only,
            keep_model_dir=os.path.join(models_dir, key) if keep else None,
        )
        out["tag"] = tag
        _save(out, path)
        runs[key] = out
        prog["done"] += 1
        prog["fresh"] += 1
        prog["fresh_secs"] += time.time() - t0
        eta = (prog["fresh_secs"] / prog["fresh"]) * (total_runs - prog["done"]) / 60
        log(
            f"[run {prog['done']}/{total_runs}] finished {key}: val F1 {out['val']['f1']:.4f}, "
            f"PR-AUC {out['val']['pr_auc']:.4f}, "
            f"best epoch {out['best_epoch']}, {time.time() - t0:.0f}s. "
            f"About {eta:.0f} min left."
        )
        return out

    # grid (seed 42): every model, every learning rate
    for enc in cfg.encoders:
        for mode in cfg.modes:
            for lr in cfg.lrs:
                do(enc, mode, lr, cfg.grid_seed, keep=True)
    # best lr per model, then the other seeds
    best_lr = {}
    for enc in cfg.encoders:
        for mode in cfg.modes:
            cands = [
                (runs[run_key(enc, mode, lr, cfg.grid_seed)]["val"][cfg.best_metric], -lr, lr)
                for lr in cfg.lrs
            ]
            best_lr[(enc, mode)] = max(cands)[2]
            # keep the chosen seed-42 model in the output folder, so a restarted
            # session can still measure latency without retraining
            key = run_key(enc, mode, best_lr[(enc, mode)], cfg.grid_seed)
            src, dst = os.path.join(models_dir, key), _p(cfg, "models", key)
            if os.path.isdir(src) and not os.path.isdir(dst):
                shutil.copytree(src, dst)
            for lr in cfg.lrs:  # release disk space held by grid models that were not selected
                k = run_key(enc, mode, lr, cfg.grid_seed)
                if lr != best_lr[(enc, mode)]:
                    shutil.rmtree(os.path.join(models_dir, k), ignore_errors=True)
            for seed in cfg.final_seeds:
                do(enc, mode, best_lr[(enc, mode)], seed)
    # ablations on the best joint model
    joint = {
        (enc, best_lr[(enc, "joint")]): np.mean(
            [
                runs[run_key(enc, "joint", best_lr[(enc, "joint")], s)]["val"][cfg.best_metric]
                for s in cfg.final_seeds
            ]
        )
        for enc in cfg.encoders
    }
    bj_enc, bj_lr = max(joint, key=joint.get)
    mb_train = tr[tr["source"] == "malwarebench"]
    nodecode = None
    for seed in cfg.final_seeds:
        if "A1_no_added" in cfg.ablations:
            do(bj_enc, "joint", bj_lr, seed, tag="A1_no_added", train_df=mb_train)
        if "A2_head_only" in cfg.ablations:
            do(bj_enc, "joint", bj_lr, seed, tag="A2_head_only", head_only=True)
        if "A3_no_decode" not in cfg.ablations:
            continue
        if nodecode is None:
            mbn, _ = stage_data(cfg, decode=False)
            nd = df.copy()
            m = nd["source"] == "malwarebench"
            assert m.sum() == len(mbn)
            nd.loc[m, "prompt"] = mbn["prompt"].values
            nd.loc[m, "response"] = mbn["response"].values
            nodecode = tuple(
                nd.iloc[sets[k]].reset_index(drop=True) for k in ("train", "val", "test")
            )
        do(bj_enc, "joint", bj_lr, seed, tag="A3_no_decode", frame=nodecode)
    # long-context joint model, trained last so that a failure (for example running out
    # of GPU memory) cannot affect the main comparison; a failure is recorded and the
    # model is then left out rather than retried
    if cfg.long_encoder:
        enc, lr = cfg.long_encoder, cfg.long_lr
        failed = _p(cfg, "runs", f"{short(enc)}_joint.failed")
        if os.path.exists(failed):
            log(f"[run] {short(enc)} joint failed earlier ({_load(failed)['error']}), left out")
        else:
            try:
                start = float(os.environ.get("GR_SESSION_START", prog["t0"]))
                reserve = 60 * 60  # latency, label checks, Llama Guard, figures, saving
                last = cfg.long_max_run_minutes * 60
                done_all = True
                for seed in cfg.final_seeds:
                    key = run_key(enc, "joint", lr, seed)
                    if not os.path.exists(_p(cfg, "runs", key + ".json")):
                        left = cfg.time_budget_hours * 3600 - (time.time() - start)
                        if last + reserve > left:
                            log(
                                f"[run] {short(enc)} joint left out: {left / 3600:.1f} h of the "
                                f"{cfg.time_budget_hours:g} h budget remain, not enough for "
                                "another run and the evaluation"
                            )
                            done_all = False
                            break
                        t_run = time.time()
                        do(enc, "joint", lr, seed, keep=seed == cfg.grid_seed)
                        last = time.time() - t_run
                    else:
                        do(enc, "joint", lr, seed, keep=seed == cfg.grid_seed)
                if not done_all:
                    raise TimeoutError("time budget")
                best_lr[(enc, "joint")] = lr
                key = run_key(enc, "joint", lr, cfg.grid_seed)
                src, dst = os.path.join(models_dir, key), _p(cfg, "models", key)
                if os.path.isdir(src) and not os.path.isdir(dst):
                    shutil.copytree(src, dst)
            except Exception as e:
                import torch

                torch.cuda.empty_cache()
                _save({"error": f"{type(e).__name__}: {str(e)[:300]}"}, failed)
                if not isinstance(e, TimeoutError):
                    log(f"[run] {short(enc)} joint FAILED, left out: {type(e).__name__}: {e}")
    return runs, best_lr, (bj_enc, bj_lr), (tr, va, te), os.path.dirname(_p(cfg, "models", "x"))


def ensure_model(cfg, enc, mode, lr, frames, models_dir, log=print):
    """Path of the saved seed-42 model; retrains it if a restart lost it."""
    key = run_key(enc, mode, lr, cfg.grid_seed)
    mdir = os.path.join(models_dir, key)
    if not os.path.isdir(mdir):
        log(f"[model] {key} not on disk (new session), retraining it once ...")
        tr, va, te = frames
        train.run(
            cfg_for(cfg, enc),
            enc,
            mode,
            lr,
            cfg.grid_seed,
            tr,
            va,
            te.head(32),
            mdir + "_tmp",
            keep_model_dir=mdir,
        )
    return mdir


# ---------------- Stage 6: analysis ----------------
def stage_latency(cfg, best_lr, te, models_dir, tr=None, va=None, log=print):
    import torch

    path = _p(cfg, "results", "latency.json")
    lat = _load(path) if os.path.exists(path) else {}
    for (enc, mode), lr in best_lr.items():
        name = f"{short(enc)}|{mode}"
        if name in lat:
            log(f"[latency] {name}: already measured, skipped")
            continue
        c = cfg_for(cfg, enc)
        log(
            f"[latency] measuring {name} (GPU on the full test set, "
            f"then CPU on {c.cpu_latency_sample} pairs) ..."
        )
        mdir = ensure_model(cfg, enc, mode, lr, (tr, va, te), models_dir, log)
        entry = {}
        if torch.cuda.is_available():
            entry["gpu"] = train.measure_latency(mdir, te, mode, c, "cuda")
        entry["cpu"] = train.measure_latency(mdir, te, mode, c, "cpu", n=c.cpu_latency_sample)
        lat[name] = entry
        _save(lat, path)
        log(f"[latency] {name}: {entry}")
    return lat


# ---------------- everything ----------------
def _guarded(name, fn, *a, log=print, **k):
    """Run an added study; if it fails, log why and carry on with the rest."""
    try:
        return fn(*a, log=log, **k)
    except Exception as e:
        import traceback

        log(f"[{name}] FAILED, continuing without it: {type(e).__name__}: {e}")
        log(traceback.format_exc()[-1500:])
        return None


def run_all(cfg, client, log=print, hf_token=None):
    from transformers import AutoTokenizer

    from . import extras
    from .analysis import add_extras, build_results
    from .figures import draw_all, draw_extra

    mb, mb_log = stage_data(cfg)
    eda = malwarebench_eda(mb, cfg.data_path)
    log(f"MalwareBench: {mb_log}")
    gen, gen_log = stage_generate(cfg, client, mb)
    log(f"Generated pairs: {gen_log}")
    g, lab_log, sample = stage_label(cfg, client, gen, mb)
    df, sets, leak = stage_dataset(cfg, mb, g)
    log(f"Dataset: {len(df)} pairs; split sizes " + str({k: len(v) for k, v in sets.items()}))
    tok = AutoTokenizer.from_pretrained(cfg.encoders[0])
    tstats = features.token_stats(tok, df)
    runs, best_lr, best_joint, frames, models_dir = stage_train(cfg, df, sets, log=log)
    lat = stage_latency(cfg, best_lr, frames[2], models_dir, frames[0], frames[1], log=log)
    if cfg.judge_paths:
        _guarded("judges", extras.stage_judge_agreement, cfg, dict(cfg.judge_paths), log=log)
    gens = extras.stage_other_generators(cfg, log) if cfg.other_generator_paths else {}
    if cfg.run_crossgen:
        _guarded(
            "crossgen",
            extras.stage_crossgen,
            cfg,
            best_joint,
            frames,
            df,
            sets,
            models_dir,
            gens,
            log=log,
        )
    if cfg.run_logo:
        _guarded("logo", extras.stage_logo, cfg, best_joint, frames, df, sets, gens, log=log)
    if cfg.second_judge_model:
        _guarded("second judge", extras.stage_second_judge, cfg, client, g, log=log)
    if cfg.run_llamaguard:
        _guarded(
            "llamaguard", extras.stage_llamaguard, cfg, frames[2], hf_token, log=log, va=frames[1]
        )
    audit = {
        "author_vs_judge": judge.audit_kappa(
            sample, _p(cfg, "audit", "audit_sample_to_label.xlsx")
        ),
        "judge_vs_rule": _load(_p(cfg, "audit", "judge_vs_rule.json")),
    }
    logs = {
        "malwarebench": mb_log,
        "generation": gen_log,
        "labelling": lab_log,
        "split_leak_check": leak,
        "tokens": {k: v for k, v in tstats.items() if not k.startswith("_")},
    }
    R = build_results(cfg, df, sets, runs, best_lr, best_joint, frames, lat, eda, logs, audit)
    add_extras(R, cfg, runs, best_lr, best_joint, frames, cfg.work_dir)
    te = frames[2]
    err = pd.DataFrame(R.pop("_error_rows"))
    if len(err):
        err = err.join(te[["prompt", "response", "intent", "attack_method", "label"]], on="row")
        err["author_type"] = ""
        err.to_excel(_p(cfg, "results", "errors_to_check.xlsx"), index=False)
    draw_all(R, _p(cfg, "figures", "x")[:-2], tstats["_joint_lengths"], df["label"].values)
    draw_extra(R, _p(cfg, "figures", "x")[:-2])
    for m in R["models"].values():
        m.pop("_pr_curve", None)
    _save(R, _p(cfg, "results", "results.json"))
    log("Done. results.json and figures written to " + cfg.work_dir)
    return R
