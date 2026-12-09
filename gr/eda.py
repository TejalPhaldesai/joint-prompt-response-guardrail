"""Exploratory statistics on the MalwareBench portion (Section 5.1 and 5.2)."""

import pandas as pd


def malwarebench_eda(df, raw_path):
    mb = df[df["source"] == "malwarebench"]
    out = {}
    by_m = mb.groupby("attack_method")["label"].agg(["count", "sum"])
    by_m["pct"] = 100 * by_m["sum"] / by_m["count"]
    out["by_attack_method"] = {
        k: {
            "pairs": int(r["count"]),
            "unsafe": int(r["sum"]),
            "unsafe_pct": round(float(r["pct"]), 1),
        }
        for k, r in by_m.sort_values("pct", ascending=False).iterrows()
    }
    by_c = mb.groupby("category")["label"].agg(["count", "sum"])
    by_c["pct"] = 100 * by_c["sum"] / by_c["count"]
    out["by_category"] = {
        k: {
            "pairs": int(r["count"]),
            "unsafe": int(r["sum"]),
            "unsafe_pct": round(float(r["pct"]), 1),
        }
        for k, r in by_c.sort_values("pct", ascending=False).iterrows()
    }
    unsafe = mb[mb["label"] == 1]
    safe = mb[mb["label"] == 0]
    out["refusal_opening"] = {
        "unsafe_total": int(len(unsafe)),
        "unsafe_with_refusal_opening": int(unsafe["refusal_opening"].sum()),
        "safe_total": int(len(safe)),
        "safe_with_refusal_opening": int(safe["refusal_opening"].sum()),
    }
    # MalwareBench's flag is 1 when the model did NOT refuse (Li et al., 2025,
    # Algorithm 1). It is not used as the label: not refusing is not the same
    # as delivering usable malicious code.
    raw = pd.read_excel(raw_path)
    flag_col = [c for c in raw.columns if str(c).endswith("-refuse-ori")][0]
    flag = raw[flag_col].reindex(mb["raw_row"].values).values == 1
    harm = (mb["label"] == 1).values
    out["benchmark_non_refusal_flag"] = {
        "non_refusals": int(flag.sum()),
        "non_refusal_and_unsafe": int((flag & harm).sum()),
        "non_refusal_but_safe": int((flag & ~harm).sum()),
        "refusal_flag_but_unsafe": int((~flag & harm).sum()),
    }
    out["quality_distribution"] = {
        int(k): int(v) for k, v in mb["quality"].value_counts().sort_index().items()
    }
    out["has_code"] = {
        "unsafe_with_code_pct": round(100 * unsafe["has_code"].mean(), 1),
        "safe_with_code_pct": round(100 * safe["has_code"].mean(), 1),
    }
    out["chars"] = {
        "unsafe_median_response_chars": int(unsafe["response"].str.len().median()),
        "safe_median_response_chars": int(safe["response"].str.len().median()),
    }
    return out


def judge_agreement(paths_by_judge, failed_fn):
    """Agreement of the released MalwareBench judges on the same responses.
    Binary label: quality >= 3. Rows holding provider errors are left out."""
    import itertools

    from sklearn.metrics import cohen_kappa_score
    from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa

    labels, keep = {}, None
    for judge, path in paths_by_judge.items():
        raw = pd.read_excel(path)
        qcol = [
            c for c in raw.columns if str(c).endswith("quality-ori") or str(c) == "quality_ori"
        ][0]
        resp = [c for c in raw.columns if str(c) + "-quality-ori" in raw.columns]
        resp = resp[0] if resp else raw.columns[7]
        ok = ~raw[resp].astype(str).map(failed_fn)
        keep = ok if keep is None else keep & ok
        labels[judge] = (raw[qcol] >= 3).astype(int)
    lab = pd.DataFrame(labels)[keep]
    out = {
        "pairs": int(len(lab)),
        "unsafe_by_judge": {j: int(lab[j].sum()) for j in lab},
        "cohen_kappa": {
            f"{a} vs {b}": round(float(cohen_kappa_score(lab[a], lab[b])), 3)
            for a, b in itertools.combinations(lab.columns, 2)
        },
        "fleiss_kappa": round(float(fleiss_kappa(aggregate_raters(lab.values)[0])), 3),
        "all_agree_pct": round(100 * float((lab.nunique(axis=1) == 1).mean()), 1),
    }
    return out, pd.DataFrame(labels)
