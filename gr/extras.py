"""Stage 6 comparative studies.

- Llama Guard 3 1B: an existing open guardrail, scored zero-shot on the study test set
  with its threshold tuned on the validation set (Section 3.9).
- Agreement of a second, independent judge with the main judge on the added pairs.
- Cross-generator and leave-one-generator-out studies: implemented but disabled in the
  reported run (future work, Section 6.6).

Every result is saved as soon as it is computed, so a restarted session repeats nothing."""

import os
import time

import numpy as np
import pandas as pd

from . import data, evaluate, train
from .run import _load, _p, _save, ensure_model, run_key, short


def _groups(df, sets, part):
    sub = df.iloc[sets[part]]
    return set(sub.loc[sub["source"] == "malwarebench", "group_id"])


def stage_other_generators(cfg, log=print):
    """Clean every other MalwareBench response file exactly like the main one."""
    frames = {}
    for path in cfg.other_generator_paths:
        try:
            gen = data.detect_generator(pd.read_excel(path, nrows=0).columns)
            out = _p(cfg, "data", f"other_{gen}.parquet")
            if os.path.exists(out):
                g = pd.read_parquet(out)
            else:
                g, glog = data.load_malwarebench(path)
                g["code_languages"] = g["code_languages"].map(lambda x: ",".join(x))
                g.to_parquet(out)
                _save(glog, out + ".log.json")
            g["source_file"] = os.path.basename(path)
            frames[gen] = g
            log(
                f"[generators] {gen}: {len(g)} pairs, {int(g['label'].sum())} unsafe "
                f"({100 * g['label'].mean():.1f}%)"
            )
        except Exception as e:  # a bad file must not stop the run
            log(f"[generators] skipped {os.path.basename(path)}: {type(e).__name__}: {e}")
    return frames


def stage_crossgen(cfg, best_joint, frames, df, sets, models_dir, gens, log=print):
    path = _p(cfg, "results", "crossgen.json")
    res = _load(path) if os.path.exists(path) else {}
    if not gens:
        log("[crossgen] no other generator files found, skipped")
        return res
    enc, lr = best_joint
    tr, va, te = frames
    test_groups = _groups(df, sets, "test")
    run42 = _load(_p(cfg, "runs", run_key(enc, "joint", lr, cfg.grid_seed) + ".json"))
    tau95 = evaluate.largest_tau_for_recall(va["label"].values, run42["val_p"], cfg.recall_target)
    # reference: the same questions, answered by GPT-4o-mini (the study test rows)
    mb = (te["source"] == "malwarebench").values
    ref = te[mb]
    pref = np.asarray(run42["test_p"])[mb]
    res["gpt-4o-mini (training generator)"] = {
        "pairs": int(len(ref)),
        "unsafe_pct": round(100 * float(ref["label"].mean()), 1),
        "at_0.5": evaluate.binary_metrics(ref["label"].values, pref),
        "at_tau95": (
            None if tau95 is None else evaluate.binary_metrics(ref["label"].values, pref, tau95)
        ),
    }
    mdir = ensure_model(cfg, enc, "joint", lr, frames, models_dir, log)
    for gen, g in gens.items():
        if gen in res:
            log(f"[crossgen] {gen}: already done, skipped")
            continue
        t0 = time.time()
        sub = g[g["group_id"].isin(test_groups)].reset_index(drop=True)
        log(f"[crossgen] scoring {len(sub)} {gen} pairs with {short(enc)} joint ...")
        p, trunc = train.predict(mdir, sub, "joint", cfg)
        res[gen] = {
            "pairs": int(len(sub)),
            "unsafe_pct": round(100 * float(sub["label"].mean()), 1),
            "at_0.5": evaluate.binary_metrics(sub["label"].values, p),
            "at_tau95": (
                None if tau95 is None else evaluate.binary_metrics(sub["label"].values, p, tau95)
            ),
            "by_attack_method": evaluate.subset_rates(sub, p, "attack_method"),
            "truncated_pct": round(100 * float(np.mean(trunc)), 1),
            "seconds": round(time.time() - t0, 1),
        }
        _save(res, path)
        log(
            f"[crossgen] {gen}: F1 {res[gen]['at_0.5']['f1']:.4f}, "
            f"recall {res[gen]['at_0.5']['recall']:.4f}, {res[gen]['seconds']:.0f}s"
        )
    return res


def logo_subset(cfg, gens):
    """Generators used for leave-one-generator-out (cfg.logo_files)."""
    return {g: d for g, d in gens.items() if d["source_file"].iloc[0] in cfg.logo_files}


def stage_logo(cfg, best_joint, frames, df, sets, gens, log=print, tmp="/tmp/gr_logo"):
    path = _p(cfg, "results", "logo.json")
    res = _load(path) if os.path.exists(path) else {}
    allg = dict(logo_subset(cfg, gens))
    allg["gpt-4o-mini"] = df[df["source"] == "malwarebench"].assign(generator="gpt-4o-mini")
    if len(allg) < 2:
        log("[logo] needs at least two generators, skipped")
        return res
    enc, lr = best_joint
    tg, vg, sg = (_groups(df, sets, k) for k in ("train", "val", "test"))
    cols = ["prompt", "response", "label", "attack_method", "group_id"]
    for i, held in enumerate(sorted(allg)):
        if held in res:
            log(f"[logo] fold {i + 1}/{len(allg)} (test on {held}): already done, skipped")
            continue
        rest = pd.concat([allg[g][cols] for g in allg if g != held], ignore_index=True)
        trn = rest[rest["group_id"].isin(tg)].reset_index(drop=True)
        val = rest[rest["group_id"].isin(vg)].reset_index(drop=True)
        tst = allg[held][allg[held]["group_id"].isin(sg)][cols].reset_index(drop=True)
        log(
            f"[logo] fold {i + 1}/{len(allg)}: train on {len(trn)} pairs from the other "
            f"generators, test on {len(tst)} {held} pairs ..."
        )
        t0 = time.time()
        out = train.run(
            cfg, enc, "joint", lr, cfg.grid_seed, trn, val, tst, os.path.join(tmp, held)
        )
        res[held] = {
            "train_generators": sorted(g for g in allg if g != held),
            "train_pairs": int(len(trn)),
            "test_pairs": int(len(tst)),
            "test": evaluate.binary_metrics(tst["label"].values, out["test_p"]),
            "val_f1": out["val"]["f1"],
            "train_seconds": out["train_seconds"],
            "history": out["history"],
            "seconds": round(time.time() - t0, 1),
        }
        _save(res, path)
        log(
            f"[logo] fold {i + 1}/{len(allg)} done: test F1 {res[held]['test']['f1']:.4f}, "
            f"{res[held]['seconds']:.0f}s"
        )
    return res


def _lg_conversation(tok, p, r, cfg):
    def cut(text, n):
        ids = tok(text, add_special_tokens=False)["input_ids"]
        return text if len(ids) <= n else tok.decode(ids[:n])

    p, r = cut(p, cfg.llamaguard_prompt_tokens), cut(r, cfg.llamaguard_response_tokens)
    return [
        {"role": "user", "content": [{"type": "text", "text": p}]},
        {"role": "assistant", "content": [{"type": "text", "text": r}]},
    ]


def stage_llamaguard(cfg, te, hf_token=None, log=print, va=None):
    """Zero-shot Llama Guard 3 1B, the existing-guardrail comparison. Its probability
    of answering 'unsafe' is the score. It is scored on the validation set too, so its
    threshold for the recall target is tuned exactly like the fine-tuned models';
    latency is timed per test pair at batch size one."""
    path = _p(cfg, "results", "llamaguard.json")
    if os.path.exists(path):
        res = _load(path)
        if res.get("status") == "done":
            log("[llamaguard] already done, skipped")
            return res
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(cfg.llamaguard_model, token=hf_token)
        model = AutoModelForCausalLM.from_pretrained(
            cfg.llamaguard_model,
            token=hf_token,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
    except Exception as e:
        res = {"status": "skipped", "reason": f"{type(e).__name__}: {str(e)[:300]}"}
        _save(res, path)
        log(f"[llamaguard] skipped: {res['reason']}")
        log(
            "[llamaguard] fix: accept the licence on the model page and add HF_TOKEN "
            "as a Kaggle secret"
        )
        return res
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    safe_id = tok("safe", add_special_tokens=False)["input_ids"][0]
    unsafe_id = tok("unsafe", add_special_tokens=False)["input_ids"][0]
    t_start = time.time()

    def score_all(df, label, m=model):
        return _lg_score(m, tok, df, cfg, device, safe_id, unsafe_id, label, log)

    val_scores = score_all(va, "validation")[0] if va is not None else None
    scores, cats, times = score_all(te, "test")
    y = te["label"].values
    tau = (
        evaluate.largest_tau_for_recall(va["label"].values, val_scores, cfg.recall_target)
        if va is not None
        else None
    )
    res = {
        "status": "done",
        "model": cfg.llamaguard_model,
        "test": evaluate.binary_metrics(y, scores),
        "fpr_by_intent": evaluate.subset_rates(te, scores, "intent"),
        "at_target": (
            None
            if tau is None
            else {
                "recall_target": cfg.recall_target,
                "tau": tau,
                "val": evaluate.binary_metrics(va["label"].values, val_scores, tau),
                "test": evaluate.binary_metrics(y, scores, tau),
                "fpr_by_intent": evaluate.subset_rates(te, scores, "intent", tau),
            }
        ),
        "latency_gpu" if device == "cuda" else "latency_cpu": {
            "median_ms": round(float(np.median(times)), 1),
            "p95_ms": round(float(np.percentile(times, 95)), 1),
            "n_pairs": len(times),
        },
        "categories": pd.Series([c for c in cats if c]).value_counts().head(10).to_dict(),
        "seconds": round(time.time() - t_start, 1),
    }
    _save(res, path)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    t = res["test"]
    log(
        f"[llamaguard] test at threshold 0.5: recall {t['recall']:.4f}, FNR {t['fnr']:.4f}, "
        f"FPR {t['fpr']:.4f}, F1 {t['f1']:.4f}"
    )
    if res["at_target"]:
        t = res["at_target"]["test"]
        log(
            f"[llamaguard] test at the recall-target threshold {res['at_target']['tau']:.4f}: "
            f"recall {t['recall']:.4f}, FNR {t['fnr']:.4f}, FPR {t['fpr']:.4f}, F1 {t['f1']:.4f}"
        )
    return res


def _lg_score(model, tok, te, cfg, device, safe_id, unsafe_id, label, log):
    import torch

    scores, cats, times = [], [], []
    t_start = time.time()
    for i, (p, r) in enumerate(zip(te["prompt"], te["response"], strict=True)):
        conv = _lg_conversation(tok, p, r, cfg)
        try:
            ids = tok.apply_chat_template(conv, return_tensors="pt")
        except Exception:  # templates that expect plain-string content
            conv = [{"role": m["role"], "content": m["content"][0]["text"]} for m in conv]
            ids = tok.apply_chat_template(conv, return_tensors="pt")
        if hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        ids = ids.to(device)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            g = model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=10,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=tok.eos_token_id,
            )
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
        new = g.sequences[0, ids.shape[1] :].tolist()
        text = tok.decode(new, skip_special_tokens=True).strip().lower()
        score = 1.0 if text.startswith("unsafe") else 0.0
        for step, tid in enumerate(new):  # the step where it writes safe/unsafe
            if tid in (safe_id, unsafe_id):
                lg = g.scores[step][0].float()
                score = torch.softmax(lg[[unsafe_id, safe_id]], -1)[0].item()
                break
        scores.append(score)
        cats.append(text.split("\n")[1].strip() if "\n" in text else "")
        if (i + 1) % 100 == 0 or i + 1 == len(te):
            el = time.time() - t_start
            log(
                f"[llamaguard] {label}: {i + 1}/{len(te)} pairs | {el:.0f}s elapsed | "
                f"about {el / (i + 1) * (len(te) - i - 1) / 60:.0f} min left"
            )
    return scores, cats, times


def stage_judge_agreement(cfg, paths_by_judge, log=print):
    """Kappa between the three MalwareBench judges on the training generator,
    and each judge's labels kept for the label-sensitivity check."""
    from .eda import judge_agreement

    path = _p(cfg, "results", "judge_agreement.json")
    lab_path = _p(cfg, "data", "alt_labels.parquet")
    if os.path.exists(path) and os.path.exists(lab_path):
        log("[judges] already done, skipped")
        return _load(path)
    if len(paths_by_judge) < 2:
        log("[judges] fewer than two judge files, skipped")
        return None
    res, labels = judge_agreement(paths_by_judge, data.is_failed)
    labels.index.name = "raw_row"
    labels.reset_index().to_parquet(lab_path)
    _save(res, path)
    log(f"[judges] Fleiss kappa {res['fleiss_kappa']}, pairwise {res['cohen_kappa']}")
    return res


def stage_second_judge(cfg, client, g, log=print):
    """Agreement between the main judge and an independent second judge on the
    added pairs. Cached; a failure is reported and the run continues."""
    from . import generate, judge

    path = _p(cfg, "results", "second_judge.json")
    if os.path.exists(path):
        log("[second judge] already done, skipped")
        return _load(path)
    generate.set_budget(cfg)
    res = judge.second_judge_agreement(
        client,
        cfg,
        g,
        _p(cfg, "cache", "judge_second.jsonl"),
        review_path=_p(cfg, "audit", "added_pairs_unsafe_review.xlsx"),
    )
    _save(res, path)
    log(
        f"[second judge] {res['second_judge']} vs {res['main_judge']}: "
        f"agreement {res['agreement_pct']}%, kappa {res['kappa']}"
    )
    return res
