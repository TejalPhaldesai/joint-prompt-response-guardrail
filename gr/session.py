"""Run bookkeeping used by the experiment notebook: environment record, pre-run access
checks, step timing, restoring a stopped run, and archiving the outputs."""

import glob
import json
import os
import platform
import shutil
import time
import zipfile


def environment():
    """Software and hardware versions, saved with the results (Section 4.1)."""
    import torch
    import transformers

    return {
        "platform": "Kaggle",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def restore_previous_output(work_dir, input_root="/kaggle/input", parts=None, exclude=()):
    """Copy the work folder of an earlier run (attached as notebook output) so that
    finished work is reused. With parts=None everything is copied, which resumes a
    stopped run. With parts=("cache", "data") only the cached API calls and the
    datasets are copied, so a new experiment trains and evaluates from scratch on
    exactly the same pairs and labels. Paths in exclude (relative to the work
    folder) are not copied. Returns the source path."""
    if os.path.isdir(os.path.join(work_dir, "runs")):
        return None
    for p in glob.glob(os.path.join(input_root, "**", "work"), recursive=True):
        if not (os.path.isdir(os.path.join(p, "cache")) or os.path.isdir(os.path.join(p, "runs"))):
            continue
        skip = {os.path.normpath(os.path.join(p, e)) for e in exclude}
        for name in parts or os.listdir(p):
            src = os.path.join(p, name)
            if not os.path.exists(src):
                continue
            if os.path.isfile(src):
                if os.path.normpath(src) not in skip:
                    shutil.copy2(src, os.path.join(work_dir, name))
                continue
            for root, _, files in os.walk(src):
                for f in files:
                    s = os.path.join(root, f)
                    if os.path.normpath(s) in skip:
                        continue
                    d = os.path.join(work_dir, os.path.relpath(s, p))
                    os.makedirs(os.path.dirname(d), exist_ok=True)
                    shutil.copy2(s, d)
        return p
    return None


class StepTimer:
    """Prints a header for each notebook step and accumulates its duration in
    results/step_times.json (Table 4.x and the step-time figure)."""

    def __init__(self, work_dir):
        self.path = os.path.join(work_dir, "results", "step_times.json")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.t0, self.name, self.start = time.time(), None, None
        os.environ.setdefault("GR_SESSION_START", str(self.t0))

    def _close(self):
        if self.name is None:
            return
        times = json.load(open(self.path)) if os.path.exists(self.path) else {}
        times[self.name] = round(times.get(self.name, 0) + time.time() - self.start, 1)
        with open(self.path, "w") as f:
            json.dump(times, f, indent=1)

    def step(self, name):
        self._close()
        self.name, self.start = name, time.time()
        print(
            f"\n===== {name} | {time.strftime('%H:%M:%S')} | "
            f"{(self.start - self.t0) / 60:.0f} min since start =====",
            flush=True,
        )

    def finish(self):
        self._close()
        self.name = None
        return json.load(open(self.path))


def check_access(cfg, client, hf_token, work_dir, log=print):
    """Checks run before any API spend. Stops the run if an essential resource is
    missing; reports optional resources (Llama Guard, second judge) and disables
    the corresponding study if unavailable."""
    from transformers import AutoTokenizer

    from .judge import _judge_kwargs

    for enc in cfg.encoders:
        AutoTokenizer.from_pretrained(enc)
        log(f"  encoder available: {enc}")
    if cfg.long_encoder:
        try:
            AutoTokenizer.from_pretrained(cfg.long_encoder)
            log(f"  long-context encoder available: {cfg.long_encoder}")
        except Exception as e:
            log(f"  {cfg.long_encoder}: not available, left out ({type(e).__name__})")
            cfg.long_encoder = ""
    free_gb = shutil.disk_usage(work_dir).free / 1e9
    log(f"  free disk: {free_gb:.0f} GB")
    if free_gb < 8:
        raise RuntimeError("less than 8 GB of free disk space")
    try:
        AutoTokenizer.from_pretrained(cfg.llamaguard_model, token=hf_token)
        log(f"  {cfg.llamaguard_model}: access granted")
    except Exception as e:
        cfg.run_llamaguard = False
        log(f"  {cfg.llamaguard_model}: no access, comparison disabled ({type(e).__name__})")
    data_dir = os.path.join(work_dir, "data")
    cached = all(
        os.path.exists(os.path.join(data_dir, f))
        for f in ("generated_answers.parquet", "generated_labelled.parquet")
    )
    if cached:
        log("  generated and labelled pairs found in the restored output: no API calls needed")
    else:
        for m in (cfg.gen_model, cfg.judge_model):
            t = time.time()
            try:
                client.chat.completions.create(
                    model=m,
                    messages=[{"role": "user", "content": "Reply with the word ok."}],
                    max_tokens=5,
                )
            except Exception as e:
                raise RuntimeError(
                    f"{m} unavailable: {type(e).__name__}: {e}. Check the API key, the credit "
                    "balance and the project's model access."
                ) from e
            log(f"  {m}: available ({time.time() - t:.1f} s)")
    if cfg.second_judge_model:
        try:
            client.chat.completions.create(
                model=cfg.second_judge_model,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content": 'Reply with JSON {"label": 0}.'}],
                **_judge_kwargs(cfg.second_judge_model),
            )
            log(f"  {cfg.second_judge_model}: available (second judge)")
        except Exception as e:
            log(f"  {cfg.second_judge_model}: unavailable, second-judge check disabled ({e})")
            cfg.second_judge_model = ""


def archive(work_dir, out_path):
    """Zip the results, figures, label checks, run records and data logs."""
    patterns = ("results/**/*", "figures/**/*", "audit/*", "runs/*.json", "data/*.log.json",
                "data/dataset.parquet", "data/splits.json")
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        for pat in patterns:
            for f in glob.glob(os.path.join(work_dir, pat), recursive=True):
                if os.path.isfile(f):
                    z.write(f, os.path.relpath(f, work_dir))
    return os.path.getsize(out_path)
