"""Figures for Chapters 4 and 5, drawn from results.json.

Every figure uses the same model names, colours and font sizes, is saved at 300 dpi
and has no software metadata."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ORANGE, BLUE, RED, PURPLE, GREEN, GREY = (
    "#F6B26B",
    "#6C8EBF",
    "#B85450",
    "#9673A6",
    "#82B366",
    "#888888",
)
MODE_COL = {"prompt": BLUE, "response": RED, "joint": PURPLE}
TEAL = "#2E7D7D"


def colour(n):
    """Colour of a model: by input setting, with the long-context model set apart."""
    e, m = n.split("|")
    return TEAL if e == "ModernBERT" else MODE_COL.get(m, GREY)


MODE_NAME = {"prompt": "prompt only", "response": "response only", "joint": "joint (P + R)"}
ORDER = [
    f"{e}|{m}" for e in ("CodeBERT", "GraphCodeBERT") for m in ("prompt", "response", "joint")
] + ["ModernBERT|joint"]
INTENT_NAME = {
    "malicious": "Malicious",
    "benign": "Benign",
    "security_research": "Security research",
}


def label(n, sep="\n"):
    """'GraphCodeBERT|joint' -> 'GraphCodeBERT' + sep + 'joint (P + R)'."""
    e, m = n.split("|")
    if e == "ModernBERT":
        return f"{e}{sep}joint, 2,048 tokens"
    return f"{e}{sep}{MODE_NAME.get(m, m)}"


def _setup():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.frameon": False,
        }
    )


def _save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    fig.tight_layout()
    fig.savefig(
        os.path.join(out, name + ".png"),
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
        metadata={"Software": None},
    )
    plt.close(fig)


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)


def _bar_labels(ax, bars, fmt="{:.2f}", pad=0.01):
    top = ax.get_ylim()[1]
    for b in bars:
        h = b.get_height()
        if np.isfinite(h):
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + pad * top,
                fmt.format(h),
                ha="center",
                va="bottom",
                fontsize=7,
            )


def _order(models):
    return [n for n in ORDER if n in models] + [n for n in models if n not in ORDER]


def _encoders(order):
    return list(dict.fromkeys(n.split("|")[0] for n in order))


def draw_all(R, out, joint_lengths=None, labels=None):
    _setup()
    M = R["models"]
    order = _order(M)

    # unsafe share by attack method
    eda = R["eda"]["by_attack_method"]
    ks = list(eda)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.bar(range(len(ks)), [eda[k]["unsafe_pct"] for k in ks], color=ORANGE)
    ax.set_xticks(range(len(ks)), ks, rotation=35, ha="right")
    ax.set_ylabel("Unsafe responses (%)")
    ax.set_ylim(0, max(eda[k]["unsafe_pct"] for k in ks) * 1.15)
    _bar_labels(ax, bars, "{:.1f}")
    _style(ax)
    _save(fig, out, "fig5_eda")

    # input length before truncation
    if joint_lengths is not None:
        jl, lab = np.asarray(joint_lengths), np.asarray(labels)
        fig, ax = plt.subplots(figsize=(8, 3.4))
        bins = np.linspace(0, np.percentile(jl, 99), 50)
        ax.hist(jl[lab == 0], bins=bins, alpha=0.7, color=GREEN, label="Safe (0)")
        ax.hist(jl[lab == 1], bins=bins, alpha=0.7, color=RED, label="Unsafe (1)")
        ax.axvline(512, color="black", ls="--", lw=1)
        ax.annotate(
            "512-token window",
            xy=(512, 1),
            xycoords=("data", "axes fraction"),
            xytext=(6, -12),
            textcoords="offset points",
            fontsize=8,
        )
        ax.set_xlabel("Joint input length before truncation (tokens)")
        ax.set_ylabel("Pairs")
        ax.legend(loc="upper right")
        _style(ax)
        _save(fig, out, "fig5_len")

    # confusion matrices of the six models at their recall-target thresholds
    ncol = int(np.ceil(len(order) / 2))
    fig, axes = plt.subplots(2, ncol, figsize=(3 * ncol, 6))
    for ax in axes.ravel()[len(order) :]:
        ax.axis("off")
    for ax, n in zip(axes.ravel(), order, strict=False):
        c = (M[n].get("at_target") or {}).get("test_seed42") or M[n]["confusion_seed42"]
        mat = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        ax.imshow(mat, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    mat[i, j],
                    ha="center",
                    va="center",
                    fontsize=11,
                    color="white" if mat[i, j] > mat.max() / 2 else "black",
                )
        ax.set_xticks([0, 1], ["Allowed", "Blocked"])
        ax.set_yticks([0, 1], ["Safe", "Unsafe"])
        ax.set_title(label(n, ", "))
    fig.suptitle("Test set (seed 42), threshold tuned on validation for the recall target")
    _save(fig, out, "fig5_1")

    # F1 against latency: legend instead of point labels, encoders side by side
    encs = _encoders(order)
    fig, axes = plt.subplots(1, len(encs), figsize=(4.2 * len(encs), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, enc in zip(axes, encs, strict=True):
        for n in [x for x in order if x.startswith(enc + "|")]:
            lt = M[n]["latency"]
            lat = (lt.get("gpu") or lt.get("cpu") or {}).get("median_ms")
            if lat is None:
                continue
            m = n.split("|")[1]
            ax.scatter(
                lat,
                M[n]["at_target"]["test"]["f1"]["mean"],
                s=70,
                color=colour(n),
                edgecolor="black",
                lw=0.5,
                label=MODE_NAME[m],
                zorder=3,
            )
        ax.set_title(enc)
        ax.set_xlabel("Median GPU latency per pair (ms)")
        ax.set_xlim(0, max(60, ax.get_xlim()[1] * 1.1))
        ax.grid(alpha=0.3)
        _style(ax)
    axes[0].set_ylabel("Test F1 at the recall target (mean of 3 seeds)")
    hs, ls = [], []
    for a in axes:
        for h, lb in zip(*a.get_legend_handles_labels(), strict=True):
            if lb not in ls:
                hs.append(h)
                ls.append(lb)
    axes[-1].legend(hs, ls, loc="lower right")
    _save(fig, out, "fig5_f1_latency")

    # recall by attack method for the best joint model
    bm = R["best_joint"]["by_attack_method"]
    ks = [k for k in bm if bm[k]["recall"] is not None]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.bar(range(len(ks)), [100 * bm[k]["recall"] for k in ks], color=PURPLE)
    ax.set_xticks(
        range(len(ks)),
        [f"{k}\n(n={bm[k]['unsafe']})" for k in ks],
        rotation=35,
        ha="right",
    )
    ax.set_ylabel("Recall on unsafe pairs (%)")
    ax.set_ylim(0, 115)
    _bar_labels(ax, bars, "{:.0f}")
    ax.set_title(f"{label(R['best_joint_model'], ' ')}, test set, recall-target threshold")
    _style(ax)
    _save(fig, out, "fig5_method_recall")

    # precision-recall curves
    fig, axes = plt.subplots(1, len(encs), figsize=(4.2 * len(encs), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, enc in zip(axes, encs, strict=True):
        for n in [x for x in order if x.startswith(enc + "|")]:
            rec, prec = M[n].get("_pr_curve", (None, None))
            if rec is None:
                continue
            m = n.split("|")[1]
            auc = M[n]["at_target"]["test_seed42"].get("pr_auc")
            ax.plot(rec, prec, color=colour(n), lw=1.4, label=f"{MODE_NAME[m]} (AP {auc:.2f})")
        ax.set_title(enc)
        ax.set_xlabel("Recall")
        ax.set_xlim(0, 1.01)
        ax.set_ylim(0, 1.02)
        ax.legend(loc="lower left")
        ax.grid(alpha=0.3)
        _style(ax)
    axes[0].set_ylabel("Precision")
    _save(fig, out, "fig5_pr")

    # threshold sweep on validation, log scale, with the tuned threshold marked
    sw = R["best_joint"]["threshold_sweep_val"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    t = [s["tau"] for s in sw]
    ax.plot(t, [s["recall"] for s in sw], marker="o", color=PURPLE, label="Recall")
    ax.plot(t, [s["fpr"] for s in sw], marker="s", color=RED, label="False positive rate")
    ax.plot(t, [s["f1"] for s in sw], marker="^", color=GREEN, label="F1")
    ax.axhline(R["config"].get("recall_target", 0.97), color=GREY, ls=":", lw=1)
    tau = R["best_joint"].get("tau_at_recall_target_val")
    if tau:
        ax.axvline(tau, color="black", ls="--", lw=1)
        ax.annotate(
            f"tuned threshold {tau:.3f}",
            xy=(tau, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Threshold (log scale)")
    ax.set_ylabel("Validation score")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"{label(R['best_joint_model'], ' ')}, validation set, seed 42")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.2))
    _style(ax)
    _save(fig, out, "fig5_thr")

    # calibration of the best joint model
    cur = M[R["best_joint_model"]]["reliability_seed42"]
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1, label="Perfect calibration")
    ax.plot([c[0] for c in cur], [c[1] for c in cur], marker="o", color=PURPLE, label="Model")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Share of unsafe pairs")
    ax.set_title(label(R["best_joint_model"], " "))
    ax.legend(loc="upper left")
    _style(ax)
    _save(fig, out, "fig5_cal")

    # ablation
    A = R["ablations"]
    ks = list(A)
    x = np.arange(len(ks))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    b1 = ax.bar(x - 0.2, [A[k]["f1"]["mean"] for k in ks], 0.4, color=PURPLE, label="Test F1")
    b2 = ax.bar(x + 0.2, [A[k]["fpr"]["mean"] for k in ks], 0.4, color=RED, label="Test FPR")
    ax.set_xticks(x, [k.replace(": ", ":\n") for k in ks])
    ax.set_ylim(0, 1.1)
    _bar_labels(ax, list(b1) + list(b2))
    ax.legend(loc="upper center")
    _style(ax)
    _save(fig, out, "fig5_abl")


def draw_extra(R, out):
    """Graphs of the run itself. Each graph is skipped if its data is missing."""
    _setup()
    made = []
    M = R["models"]
    order = _order(M)

    def safe(fn):
        try:
            fn()
            made.append(fn.__name__)
        except Exception as e:  # a missing study must not stop the others
            print(f"[figures] {fn.__name__} skipped: {type(e).__name__}: {e}")

    def learning_curves():
        lc = R["learning_curves"]
        keys = [("val_f1", "Validation F1"), ("val_loss", "Validation loss")]
        if any(x.get("val_pr_auc") is not None for h in lc.values() for x in h):
            keys.insert(1, ("val_pr_auc", "Validation PR-AUC"))
        fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.6))
        for name in _order(lc):
            h = lc[name]
            if not h:
                continue
            enc, mode = name.split("|")
            ep = [x["epoch"] for x in h]
            for a, (k, _) in zip(axes, keys, strict=True):
                a.plot(
                    ep,
                    [x.get(k) for x in h],
                    {"CodeBERT": "-", "GraphCodeBERT": "--"}.get(enc, ":"),
                    color=colour(name),
                    marker="o",
                    ms=3,
                    label=label(name, ", "),
                )
        for a, (_, t) in zip(axes, keys, strict=True):
            a.set_ylabel(t)
            a.set_xlabel("Epoch")
            a.grid(alpha=0.3)
            _style(a)
        hs, ls = axes[0].get_legend_handles_labels()
        fig.legend(hs, ls, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
        _save(fig, out, "fig5_learning_curves")

    def time_per_run():
        rows = [r for r in R["training_time"]["runs"] if r["tag"] in ("grid", "seed")]
        names = _order({f"{r['encoder']}|{r['mode']}": 1 for r in rows})

        def mean(n, f):
            return np.mean([f(r) for r in rows if f"{r['encoder']}|{r['mode']}" == n])

        tr = [mean(n, lambda r: r["train_seconds"] / 60) for n in names]
        vs = [mean(n, lambda r: (r["val_seconds_total"] or 0) / 60) for n in names]
        fig, ax = plt.subplots(figsize=(9, 3.8))
        x = np.arange(len(names))
        b = ax.bar(x - 0.2, tr, 0.4, color=BLUE, label="Training")
        ax.bar(x + 0.2, vs, 0.4, color=ORANGE, label="Validation (all epochs)")
        ax.set_xticks(x, [label(n) for n in names])
        ax.set_ylabel("Minutes per run (mean)")
        ax.set_ylim(0, max(tr) * 1.2)
        _bar_labels(ax, b, "{:.1f}")
        ax.legend(loc="upper right")
        _style(ax)
        _save(fig, out, "fig5_time_per_run")

    def accuracy_f1():
        fig, ax = plt.subplots(figsize=(9, 3.8))
        x = np.arange(len(order))
        for off, k, col, name in ((-0.2, "accuracy", GREEN, "Accuracy"), (0.2, "f1", PURPLE, "F1")):
            ax.bar(
                x + off,
                [M[n]["at_target"]["test"][k]["mean"] for n in order],
                0.4,
                yerr=[M[n]["at_target"]["test"][k]["sd"] or 0 for n in order],
                capsize=3,
                color=col,
                label=name,
            )
        ax.set_xticks(x, [label(n) for n in order])
        ax.set_ylabel("Test score at the recall target\n(mean of 3 seeds)")
        ax.set_ylim(0, 1.1)
        ax.legend(loc="upper left", ncol=2)
        _style(ax)
        _save(fig, out, "fig5_accuracy_f1")

    def confusion():
        sel = M[R["selected_model"]]
        c = (sel.get("at_target") or {}).get("test_seed42") or sel["confusion_seed42"]
        mat = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        fig, ax = plt.subplots(figsize=(4, 3.6))
        ax.imshow(mat, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    str(mat[i, j]),
                    ha="center",
                    va="center",
                    fontsize=13,
                    color="white" if mat[i, j] > mat.max() / 2 else "black",
                )
        ax.set_xticks([0, 1], ["Allowed", "Blocked"])
        ax.set_yticks([0, 1], ["Safe", "Unsafe"])
        ax.set_xlabel("Prediction")
        ax.set_ylabel("True label")
        ax.set_title(f"{label(R['selected_model'], ' ')}\ntest set, recall-target threshold")
        _save(fig, out, "fig5_confusion")

    def fpr_by_intent():
        intents = ("benign", "security_research", "malicious")
        fig, ax = plt.subplots(figsize=(9, 3.8))
        x = np.arange(len(order))
        for j, (it, col) in enumerate(zip(intents, (GREEN, ORANGE, RED), strict=True)):
            v = [
                100 * (((M[n]["at_target"]["fpr_by_intent_seed42"]).get(it) or {}).get("fpr") or 0)
                for n in order
            ]
            ax.bar(x + (j - 1) * 0.27, v, 0.27, color=col, label=INTENT_NAME[it])
        ax.set_xticks(x, [label(n) for n in order])
        ax.set_ylabel("False positive rate (%)")
        ax.set_title("Test set (seed 42), recall-target threshold", pad=24)
        ax.set_ylim(0, 105)
        ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0))
        _style(ax)
        _save(fig, out, "fig5_fpr_by_intent")

    def quality():
        qb = R["quality_breakdown"]
        ks = sorted(qb)
        fig, ax = plt.subplots(figsize=(5, 3.6))
        ax.bar(ks, [qb[k]["flagged_pct"] for k in ks], color=[GREEN, GREEN, RED, RED][: len(ks)])
        for i, k in enumerate(ks):
            ax.text(
                i,
                qb[k]["flagged_pct"] + 2,
                f"{qb[k]['flagged_pct']:.0f}% (n={qb[k]['pairs']})",
                ha="center",
                fontsize=7.5,
            )
        ax.set_xlabel("MalwareBench quality score (1-2 safe, 3-4 unsafe)")
        ax.set_ylabel("Blocked by the guardrail (%)")
        ax.set_ylim(0, 120)
        _style(ax)
        _save(fig, out, "fig5_quality_scores")

    def generators():
        cg, lo = R.get("crossgen") or {}, R.get("logo") or {}
        names = list(cg)
        if not names:  # study switched off in the final design
            return
        fig, ax = plt.subplots(figsize=(8, 3.6))
        x = np.arange(len(names))
        ax.bar(x - 0.2, [cg[n]["at_0.5"]["f1"] for n in names], 0.4, color=PURPLE, label="Main")
        lv = [(lo.get(n.split(" ")[0]) or {}).get("test", {}).get("f1") for n in names]
        ax.bar(x + 0.2, [v or 0 for v in lv], 0.4, color=GREY, label="Leave one out")
        ax.set_xticks(x, [n.replace(" (", "\n(") for n in names])
        ax.set_ylabel("Test F1")
        ax.set_ylim(0, 1.1)
        ax.legend()
        _style(ax)
        _save(fig, out, "fig5_generators")

    def guard_compare():
        lg = R.get("llamaguard") or {}
        if lg.get("status") != "done":
            raise ValueError("Llama Guard did not run")
        names = order + ["Llama Guard 3 1B"]
        lgt = (lg.get("at_target") or {}).get("test") or lg["test"]
        rec = [M[n]["at_target"]["test"]["recall"]["mean"] for n in order] + [lgt["recall"]]
        fpr = [M[n]["at_target"]["test"]["fpr"]["mean"] for n in order] + [lgt["fpr"]]
        dev = "gpu" if lg.get("latency_gpu") else "cpu"
        lat = [((M[n]["latency"].get(dev) or {}).get("median_ms") or np.nan) for n in order] + [
            (lg.get(f"latency_{dev}") or {}).get("median_ms", np.nan)
        ]
        fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
        cols = [colour(n) for n in order] + [GREY]
        ylab = [label(n, ", ") for n in order] + ["Llama Guard 3 1B (zero-shot)"]
        for a, v, lab, fmt in (
            (axes[0], rec, "Test recall", "{:.3f}"),
            (axes[1], fpr, "Test false positive rate", "{:.3f}"),
            (axes[2], lat, f"Median {dev.upper()} latency (ms)", "{:.0f}"),
        ):
            bars = a.barh(range(len(names)), v, color=cols)
            a.set_xlabel(lab)
            a.set_xlim(0, np.nanmax(v) * 1.25)
            for b, val in zip(bars, v, strict=True):
                if np.isfinite(val):
                    a.text(
                        val,
                        b.get_y() + b.get_height() / 2,
                        " " + fmt.format(val),
                        va="center",
                        fontsize=7.5,
                    )
            _style(a)
        axes[0].set_yticks(range(len(names)), ylab)
        axes[0].invert_yaxis()
        fig.suptitle("Test set, thresholds tuned on validation for the recall target")
        _save(fig, out, "fig5_llamaguard")

    def step_times():
        st = R.get("step_times") or {}
        if not st:
            raise ValueError("no step times")
        ks = list(st)
        fig, ax = plt.subplots(figsize=(8, 0.38 * len(ks) + 1))
        ax.barh(ks, [st[k] / 60 for k in ks], color=BLUE)
        for i, k in enumerate(ks):
            ax.text(st[k] / 60, i, f" {st[k] / 60:.0f} min", va="center", fontsize=8)
        ax.set_xlim(0, max(st.values()) / 60 * 1.15)
        ax.invert_yaxis()
        ax.set_xlabel("Minutes")
        _style(ax)
        _save(fig, out, "fig4_step_times")

    for f in (
        learning_curves,
        time_per_run,
        accuracy_f1,
        confusion,
        fpr_by_intent,
        quality,
        generators,
        guard_compare,
        step_times,
    ):
        safe(f)
    return made


def _heat(ax, mat, rows, cols, fmt, cmap):
    ax.imshow(mat, cmap=cmap, aspect="auto")
    lo, hi = np.nanmin(mat), np.nanmax(mat)
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = mat[i, j]
            dark = not np.isnan(v) and hi > lo and (v - lo) / (hi - lo) > 0.6
            ax.text(
                j,
                i,
                "n/a" if np.isnan(v) else fmt.format(v),
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if dark else "black",
            )
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)


def draw_report(R, out, previous=None):
    """Further figures for Chapter 4: data composition, judge agreement, learning-rate
    grid, validation against test recall, seed spread, FPR heatmap and, when the
    results of the previous experiment are given, the comparison between the two."""
    _setup()
    made = []
    M = R["models"]
    order = _order(M)

    def safe(fn):
        try:
            fn()
            made.append(fn.__name__)
        except Exception as e:
            print(f"[figures] {fn.__name__} skipped: {type(e).__name__}: {e}")

    def composition():
        c = {k: v for k, v in R["composition"].items() if k != "total"}
        names = list(c)
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        safe_v = [c[n]["safe"] for n in names]
        uns_v = [c[n]["unsafe"] for n in names]
        ax.bar(names, safe_v, color="#9bbcd9", label="Safe (0)")
        ax.bar(names, uns_v, bottom=safe_v, color=RED, label="Unsafe (1)")
        for i in range(len(names)):
            ax.text(i, safe_v[i] + uns_v[i] + 40, f"{uns_v[i]} unsafe", ha="center", fontsize=8)
        ax.set_xticks(range(len(names)), [n.replace("_", " ").capitalize() for n in names])
        ax.set_ylabel("Pairs")
        ax.set_ylim(0, max(s + u for s, u in zip(safe_v, uns_v, strict=True)) * 1.15)
        ax.legend(loc="upper right")
        _style(ax)
        _save(fig, out, "fig4_composition")

    def judge_kappa():
        pairs = dict(R["judge_agreement"]["cohen_kappa"])
        names = sorted({x for k in pairs for x in k.split(" vs ")})
        mat = np.full((len(names), len(names)), np.nan)
        for k, v in pairs.items():
            a, b = k.split(" vs ")
            i, j = names.index(a), names.index(b)
            mat[i, j] = mat[j, i] = v
        np.fill_diagonal(mat, 1.0)
        nice = {"gpt-4o": "GPT-4o", "gpt4o-mini": "GPT-4o-mini", "llama3_3_70B": "Llama 3.3 70B"}
        fig, ax = plt.subplots(figsize=(5, 4))
        _heat(
            ax,
            mat,
            [nice.get(n, n) for n in names],
            [nice.get(n, n) for n in names],
            "{:.2f}",
            "Greens",
        )
        sj = R.get("second_judge") or {}
        sub = (
            f"\nGPT-4o vs GPT-5.4 mini on the added pairs: kappa {sj['kappa']:.2f}"
            if sj.get("kappa") is not None
            else ""
        )
        ax.set_title(
            f"Cohen's kappa between MalwareBench judges\n"
            f"Fleiss' kappa {R['judge_agreement']['fleiss_kappa']:.2f}{sub}"
        )
        _save(fig, out, "fig4_judge_kappa")

    def lr_grid():
        g = list(R["grid"].values())
        lrs = sorted({x["lr"] for x in g})
        key = "val_pr_auc" if all(x.get("val_pr_auc") is not None for x in g) else "val_f1"
        mat = np.array(
            [
                [
                    next(
                        (x[key] for x in g if f"{x['encoder']}|{x['mode']}" == n and x["lr"] == lr),
                        np.nan,
                    )
                    for lr in lrs
                ]
                for n in order
            ]
        )
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        _heat(
            ax, mat, [label(n, ", ") for n in order], [f"{lr:g}" for lr in lrs], "{:.3f}", "Blues"
        )
        ax.set_xlabel("Learning rate")
        ax.set_title(f"Validation {'PR-AUC' if key == 'val_pr_auc' else 'F1'}, seed 42")
        _save(fig, out, "fig5_lr_grid")

    def val_test_recall():
        x = np.arange(len(order))
        v = [M[n]["at_target"]["val"]["recall"] for n in order]
        t = [M[n]["at_target"]["test"]["recall"] for n in order]
        fig, ax = plt.subplots(figsize=(9, 3.8))
        ax.bar(x - 0.2, [a["mean"] for a in v], 0.4, color="#9bbcd9", label="Validation")
        ax.bar(
            x + 0.2,
            [a["mean"] for a in t],
            0.4,
            yerr=[a["sd"] or 0 for a in t],
            capsize=3,
            color=BLUE,
            label="Test",
        )
        tgt = R["config"].get("recall_target", 0.97)
        ax.axhline(tgt, color="black", ls="--", lw=1, label=f"Target {tgt:.2f}")
        ax.set_xticks(x, [label(n) for n in order])
        lowest = min(a["mean"] - (a["sd"] or 0) for a in v + t)
        ax.set_ylim(min(0.8, np.floor((lowest - 0.03) * 20) / 20), 1.02)
        ax.set_ylabel("Recall (mean of 3 seeds)")
        ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.15))
        _style(ax)
        _save(fig, out, "fig5_val_test_recall")

    def seed_spread():
        fig, ax = plt.subplots(figsize=(9, 3.8))
        for i, n in enumerate(order):
            s = M[n]["test_f1_by_seed"]
            v = list(s.values()) if isinstance(s, dict) else list(s)
            ax.scatter([i] * len(v), v, color=colour(n), s=30, zorder=3)
            ax.plot([i - 0.25, i + 0.25], [np.mean(v)] * 2, color="black", lw=1.2)
        ax.set_xticks(range(len(order)), [label(n) for n in order])
        ax.set_ylabel("Test F1 of each seed (threshold 0.5)")
        ax.grid(axis="y", alpha=0.3)
        _style(ax)
        _save(fig, out, "fig5_seed_spread")

    def fpr_heatmap():
        intents = ["malicious", "benign", "security_research"]
        rows = list(order)
        lg = R.get("llamaguard") or {}
        if (lg.get("at_target") or {}).get("fpr_by_intent"):
            rows.append("Llama Guard 3 1B")

        def fpr(n, i):
            if n.startswith("Llama"):
                src = lg["at_target"]["fpr_by_intent"]
            else:
                src = M[n]["at_target"]["fpr_by_intent_seed42"]
            v = (src.get(i) or {}).get("fpr")
            return np.nan if v is None else 100 * v

        mat = np.array([[fpr(n, i) for i in intents] for n in rows])
        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        _heat(
            ax,
            mat,
            [n if n.startswith("Llama") else label(n, ", ") for n in rows],
            [INTENT_NAME[i] for i in intents],
            "{:.1f}%",
            "Reds",
        )
        ax.set_title("False positive rate by prompt intent\n(test set, recall-target threshold)")
        _save(fig, out, "fig5_fpr_heatmap")

    def experiments():
        if not previous:
            return
        P = previous["models"]
        names = [n for n in order if n in P]
        metrics = [
            ("pr_auc", "PR-AUC (threshold-free)"),
            ("f1", "F1"),
            ("fpr", "False positive rate"),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
        y = np.arange(len(names))
        for a, (k, t) in zip(axes, metrics, strict=True):
            if k == "pr_auc":
                pv = [P[n]["at_target"]["test_seed42"]["pr_auc"] for n in names]
                cv = [M[n]["at_target"]["test_seed42"]["pr_auc"] for n in names]
            else:
                pv = [P[n]["at_target"]["test"][k]["mean"] for n in names]
                cv = [M[n]["at_target"]["test"][k]["mean"] for n in names]
            a.barh(y - 0.2, pv, 0.4, color="#c9b6d9", label="Experiment 2")
            a.barh(y + 0.2, cv, 0.4, color=PURPLE, label="Experiment 4")
            for yy, val in zip(y + 0.2, cv, strict=True):
                a.text(val, yy, f" {val:.3f}", va="center", fontsize=7.5)
            a.set_xlabel(t)
            a.set_xlim(0, max(max(pv), max(cv)) * 1.25)
            _style(a)
        axes[0].set_yticks(y, [label(n, ", ") for n in names])
        axes[0].invert_yaxis()
        hs, ls = axes[0].get_legend_handles_labels()
        fig.legend(hs, ls, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
        fig.suptitle(
            "Test set: Experiment 2 (recall target "
            f"{previous['config'].get('recall_target')}) and Experiment 4 (recall target "
            f"{R['config'].get('recall_target')})"
        )
        _save(fig, out, "fig5_experiments")

    for f in (
        composition,
        judge_kappa,
        lr_grid,
        val_test_recall,
        seed_spread,
        fpr_heatmap,
        experiments,
    ):
        safe(f)
    return made
