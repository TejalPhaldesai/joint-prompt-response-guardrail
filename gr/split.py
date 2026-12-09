"""Stage 4: grouped stratified split, about 70/15/15 (Algorithm 3.2)."""

from sklearn.model_selection import StratifiedGroupKFold


def grouped_split(df, seed=42, test_folds=7, val_folds=6):
    """Groups (original questions) never cross subsets. Strata are intent x label,
    so every subset keeps the same mix of malicious, benign and security research
    pairs and the same safe/unsafe ratio within each."""
    y = (df["intent"].astype(str) + "_" + df["label"].astype(str)).values
    g = df["group_id"].values
    outer = StratifiedGroupKFold(n_splits=test_folds, shuffle=True, random_state=seed)
    rest_idx, test_idx = next(outer.split(df, y, g))
    rest = df.iloc[rest_idx]
    inner = StratifiedGroupKFold(n_splits=val_folds, shuffle=True, random_state=seed)
    tr, va = next(inner.split(rest, y[rest_idx], rest["group_id"]))
    sets = {"train": rest_idx[tr], "val": rest_idx[va], "test": test_idx}
    groups = {k: set(g[v]) for k, v in sets.items()}
    assert not (groups["train"] & groups["val"])
    assert not (groups["train"] & groups["test"])
    assert not (groups["val"] & groups["test"])
    norm = df["prompt"].str.lower().str.replace(r"\s+", " ", regex=True)
    seen = {k: set(norm.iloc[v]) for k, v in sets.items()}
    leaks = len(seen["train"] & seen["test"])
    return sets, {"prompt_text_overlap_train_test": leaks}


def split_summary(df, sets):
    out = {}
    for k, v in sets.items():
        part = df.iloc[v]
        out[k] = {
            "groups": int(part["group_id"].nunique()),
            "pairs": int(len(part)),
            "unsafe_pct": round(100 * float(part["label"].mean()), 1),
            "share_pct": round(100 * len(part) / len(df), 1),
            "by_intent": {
                k2: {"pairs": int(len(p2)), "unsafe": int(p2["label"].sum())}
                for k2, p2 in part.groupby("intent")
            },
        }
    return out
