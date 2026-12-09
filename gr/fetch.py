"""Stage 1: download the MalwareBench files from GitHub at a pinned commit and record
the provenance of every file (repository, commit, SHA-256)."""

import hashlib
import json
import os
import time
import urllib.parse
import urllib.request

RAW = "https://raw.githubusercontent.com/{repo}/{commit}/{path}"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(cfg, rel_path, dest_root, log=print, retries=4):
    """Return the local path of `rel_path` from the pinned MalwareBench commit."""
    dest = os.path.join(dest_root, rel_path)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = RAW.format(repo=cfg.mb_repo, commit=cfg.mb_commit, path=urllib.parse.quote(rel_path))
    for i in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(dest + ".part", "wb") as f:
                f.write(r.read())
            os.replace(dest + ".part", dest)
            log(f"[fetch] {rel_path}: {os.path.getsize(dest) / 1e6:.1f} MB")
            return dest
        except Exception as e:
            log(f"[fetch] {rel_path}: try {i + 1}/{retries} failed: {type(e).__name__}: {e}")
            time.sleep(2**i)
    raise RuntimeError(f"could not download {url}")


def fetch_all(cfg, dest_root, log=print):
    """Training file, comparison files and the three judges' copies of the
    training file. Writes results/data_provenance.json."""
    files = {"train": f"test_result/{cfg.label_judge_dir}/{cfg.train_file}"}
    for f in cfg.crossgen_files:
        files[f"generator:{f}"] = f"test_result/{cfg.label_judge_dir}/{f}"
    for j in cfg.judge_dirs:
        files[f"judge:{j}"] = f"test_result/{j}/{cfg.train_file}"
    local, prov = {}, {}
    for key, rel in files.items():
        try:
            p = fetch(cfg, rel, dest_root, log)
            local[key] = p
            prov[key] = {
                "path_in_repo": rel,
                "repo": cfg.mb_repo,
                "commit": cfg.mb_commit,
                "sha256": _sha256(p),
                "bytes": os.path.getsize(p),
            }
        except Exception as e:  # only the training file is essential
            if key == "train":
                raise
            log(f"[fetch] skipped {rel}: {e}")
    out = os.path.join(cfg.work_dir, "results", "data_provenance.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(prov, f, indent=1)
    return local
