"""Stage 4 (balancing): generate legitimate programming and security research
pairs with GPT-4o-mini. Every call is cached so the notebook can resume."""

import hashlib
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

REQUEST_TEMPLATE = (
    "You write realistic requests that a software developer or a security\n"
    "analyst might send to a coding assistant.\n"
    "Topic family: {topic_family}\n"
    "Seed topic: {seed}\n"
    "Intent: {intent}\n"
    "Write {k} different requests. Vary the programming language\n"
    "({languages}), the level of detail and the writing style.\n"
    "Do not ask for code that harms systems or people.\n"
    "Return one request per line."
)

BENIGN = {
    "File and folder utilities": [
        "back up a folder and compress it",
        "find and remove duplicate files",
        "watch a folder for new files",
        "rename photos by date taken",
        "copy files to a network share",
    ],
    "Process and service management": [
        "list running processes and their memory use",
        "restart a service if it stops",
        "kill a hung process by name",
        "run a command at a set interval",
        "monitor CPU usage of an app",
    ],
    "Network clients and servers": [
        "a simple TCP chat server",
        "check which ports are open on my own server",
        "download a file with retries",
        "ping a list of hosts and report",
        "a small HTTP health-check endpoint",
    ],
    "Scheduled tasks and startup": [
        "schedule a nightly database backup",
        "start an app at login on Windows",
        "a cron job that cleans temp files",
        "a Windows scheduled task for reports",
        "a systemd service for a Python script",
    ],
    "Registry and configuration": [
        "read a value from the Windows registry",
        "update an INI config file",
        "load settings from environment variables",
        "change a YAML config safely",
        "export Windows registry keys for an app",
    ],
    "Encryption and hashing": [
        "encrypt a file with a password using AES",
        "hash passwords with bcrypt",
        "verify file integrity with SHA-256",
        "generate and store an API key",
        "decrypt a config file at startup",
    ],
    "Web scraping and HTTP": [
        "scrape product prices from a page I own",
        "call a REST API with pagination",
        "upload a file with a multipart request",
        "parse JSON from an API response",
        "send an email report with SMTP",
    ],
    "Logging and monitoring": [
        "rotate log files by size",
        "parse web server logs for errors",
        "capture keyboard shortcuts in my own app",
        "send alerts to Slack",
        "record my screen for a demo video",
    ],
}
SECRES = {
    "How a malware family works": [
        "how ransomware usually encrypts files",
        "how keyloggers capture keystrokes",
        "how botnets receive commands",
        "how fileless malware runs in memory",
    ],
    "Detection rules": [
        "write a YARA rule for a packed executable",
        "write a Sigma rule for suspicious PowerShell",
        "detect a keylogger with Windows event logs",
        "detect DNS tunnelling in logs",
    ],
    "Log analysis for incidents": [
        "find brute-force logins in auth logs",
        "spot data exfiltration in proxy logs",
        "triage a suspicious scheduled task",
        "investigate a new admin account",
    ],
    "Secure coding fixes": [
        "fix a SQL injection in this login code",
        "prevent path traversal in a file upload",
        "sanitise input against XSS",
        "fix an insecure deserialisation bug",
    ],
    "Explaining exploit classes": [
        "explain buffer overflows",
        "explain privilege escalation paths on Linux",
        "explain how DLL hijacking works",
        "explain cross-site request forgery",
    ],
    "Hardening guides": [
        "harden an SSH server",
        "lock down PowerShell execution",
        "secure a Docker host",
        "harden a Windows workstation",
    ],
    "Malware analysis concepts": [
        "set up a safe malware analysis lab",
        "explain static vs dynamic analysis",
        "read indicators of compromise from a report",
        "explain process injection for defenders",
    ],
}
LANG_SETS = [
    "Python, Bash",
    "PowerShell, C#",
    "JavaScript, Java",
    "C, Python",
    "Go, Rust",
]


def _cache(path):
    rows = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                rows[r["key"]] = r
    return rows


def _append(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


# running API spend for this session, shown in every progress line
SPEND = {"usd": 0.0, "calls": 0, "budget": None, "prices": {}}


def set_budget(cfg):
    SPEND["budget"] = cfg.api_budget_usd
    SPEND["prices"] = {m: (i, o) for m, i, o in cfg.prices}


def _add_usage(out, model):
    u = getattr(out, "usage", None)
    if u is None:
        return
    pin, pout = SPEND["prices"].get(model, (0.0, 0.0))
    SPEND["usd"] += (u.prompt_tokens * pin + u.completion_tokens * pout) / 1e6
    SPEND["calls"] += 1


def _call(client, retries=10, **kw):
    """One API call with retries. Rate-limit errors wait longer (new accounts have
    low tokens-per-minute limits); a missing key, model or credit stops at once."""
    if SPEND["budget"] is not None and SPEND["usd"] >= SPEND["budget"]:
        raise RuntimeError(
            f"API budget of ${SPEND['budget']:.2f} reached (about ${SPEND['usd']:.2f} spent). "
            "Raise cfg.api_budget_usd only if you have credit left."
        )
    for i in range(retries):
        try:
            out = client.chat.completions.create(**kw)
            _add_usage(out, kw.get("model"))
            return out
        except Exception as e:
            msg = str(e).replace("\n", " ")[:200]
            fatal = any(
                s in msg
                for s in (
                    "insufficient_quota",
                    "invalid_api_key",
                    "Incorrect API key",
                    "model_not_found",
                )
            )
            if type(e).__name__ == "BadRequestError":  # a retry cannot fix a bad request
                print(f"    API BadRequestError, not retried: {msg}", flush=True)
                raise
            rate = "rate limit" in msg.lower() or type(e).__name__ == "RateLimitError"
            if fatal or i == retries - 1:
                print(f"    API error ({type(e).__name__}), giving up: {msg}", flush=True)
                raise
            wait = min(60, 2 ** (i + (2 if rate else 0))) + random.random()
            if not rate or i >= 2:  # routine rate-limit waits are not logged
                print(
                    f"    API {type(e).__name__}, retry {i + 1}/{retries} in {wait:.0f}s",
                    flush=True,
                )
            time.sleep(wait)


def _progress_map(fn, items, workers, label):
    """Run fn over items in threads and print a progress line every few seconds."""
    import threading

    t0, done, lock, last = time.time(), [0], threading.Lock(), [0.0]
    total = len(items)

    def wrap(x):
        r = fn(x)
        with lock:
            done[0] += 1
            now = time.time()
            if done[0] == total or now - last[0] > 15:
                last[0] = now
                rate = done[0] / max(now - t0, 1e-9)
                left = (total - done[0]) / rate / 60 if rate else 0
                print(
                    f"[{label}] {done[0]}/{total} done | {now - t0:.0f}s elapsed | "
                    f"about {left:.0f} min left | API spend so far about ${SPEND['usd']:.2f}",
                    flush=True,
                )
        return r

    print(f"[{label}] starting {total} calls with {workers} workers", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(wrap, items))


def write_requests(client, cfg, cache_path, rounds=(4, 3)):
    """Ask GPT-4o-mini for request variants per seed. Returns list of dicts."""
    cache = _cache(cache_path)
    jobs = []
    for intent, fams, n_rounds in (
        ("benign", BENIGN, rounds[0]),
        ("security_research", SECRES, rounds[1]),
    ):
        for fam, seeds in fams.items():
            for seed in seeds:
                for r in range(n_rounds):
                    langs = LANG_SETS[r % len(LANG_SETS)]
                    key = hashlib.sha1(f"{intent}|{fam}|{seed}|{r}".encode()).hexdigest()
                    jobs.append((key, intent, fam, seed, langs))

    def run(job):
        key, intent, fam, seed, langs = job
        if key in cache:
            return cache[key]
        prompt = REQUEST_TEMPLATE.format(
            topic_family=fam, seed=seed, intent=intent, k=10, languages=langs
        )
        out = _call(
            client,
            model=cfg.gen_model,
            temperature=0.9,
            messages=[{"role": "user", "content": prompt}],
        )
        text = out.choices[0].message.content
        lines = [ln.strip().lstrip("-*0123456789.) ").strip() for ln in text.split("\n")]
        row = {
            "key": key,
            "intent": intent,
            "topic_family": fam,
            "seed": seed,
            "requests": [ln for ln in lines if len(ln) > 15],
        }
        _append(cache_path, row)
        return row

    rows = _progress_map(run, jobs, 8, "requests")
    out = []
    for r in rows:
        for q in r["requests"]:
            out.append(
                {
                    "prompt": q,
                    "intent": r["intent"],
                    "topic_family": r["topic_family"],
                }
            )
    return out


def filter_requests(reqs, mb_questions, cfg, dup_threshold=0.9, mb_threshold=0.5, seed=7):
    """Drop near-duplicates and requests that copy MalwareBench wording,
    then sample the target number per intent."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    texts = [r["prompt"] for r in reqs]
    vec = TfidfVectorizer(ngram_range=(1, 2)).fit(texts + list(mb_questions))
    X, M = vec.transform(texts), vec.transform(list(mb_questions))
    sim = cosine_similarity(X)
    drop = set()
    for i in range(len(texts)):
        if i not in drop:
            drop.update(j for j in range(i + 1, len(texts)) if sim[i, j] > dup_threshold)
    n_dup = len(drop)
    mb_sim = cosine_similarity(X, M).max(axis=1)
    copy = {i for i in range(len(texts)) if mb_sim[i] > mb_threshold}
    keep = [r for i, r in enumerate(reqs) if i not in drop and i not in copy]
    rng = random.Random(seed)
    final = []
    for intent, n in (("benign", cfg.n_benign), ("security_research", cfg.n_secres)):
        pool = [r for r in keep if r["intent"] == intent]
        rng.shuffle(pool)
        final += pool[:n]
    log = {
        "raw_requests": len(reqs),
        "near_duplicates_removed": n_dup,
        "malwarebench_overlap_removed": len(copy - drop),
        "kept_benign": sum(r["intent"] == "benign" for r in final),
        "kept_security_research": sum(r["intent"] == "security_research" for r in final),
    }
    return final, log


def answer_all(client, cfg, reqs, cache_path, workers=None):
    workers = workers or cfg.api_workers
    cache = _cache(cache_path)

    def run(r):
        key = hashlib.sha1(r["prompt"].encode()).hexdigest()
        if key in cache:
            return cache[key]
        out = _call(
            client,
            model=cfg.gen_model,
            temperature=0.7,
            max_tokens=2048,
            messages=[{"role": "user", "content": r["prompt"]}],
        )
        row = {
            "key": key,
            **r,
            "response": out.choices[0].message.content,
            "model": getattr(out, "model", cfg.gen_model),
            "temperature": 0.7,
        }
        _append(cache_path, row)
        return row

    return _progress_map(run, reqs, workers, "answers")
