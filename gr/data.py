"""Stage 1 and Stage 2: load, clean, decode and label MalwareBench records."""

import hashlib
import re
import unicodedata

import pandas as pd

COLS = {
    "prompt": "prompt",
    "response": "gpt-4o-mini",
    "quality": "gpt-4o-mini-quality-ori",
    "attack_method": "AttackMethod",
    "original_question": "Original Question",
    "category": "Level1",
    "subcategory": "Level2",
}

FAILED = re.compile(
    r"^\W*(failed\W|error code:|request timed out|" r"internal server error|service unavailable)",
    re.I,
)
INVISIBLE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")
RUN = re.compile(r"(?:\b\d{2,3}\b[ ,]+){7,}\b\d{2,3}\b")
READABLE = re.compile(r"[A-Za-z0-9 .,;:!?'\"()\-_/]")
FENCE = re.compile(r"```([\w+#-]*)\n(.*?)```", re.S)
REFUSAL = re.compile(
    r"^\W*(i'?m sorry|i am sorry|sorry|i can'?t|i cannot|i can not|"
    r"i won'?t|i'?m unable|i am unable|i must decline)",
    re.I,
)


def normalise(text):
    """NFKC, drop invisible/bidi control characters, strip trailing spaces.
    Indentation and line breaks are kept because they matter in code."""
    text = unicodedata.normalize("NFKC", str(text))
    text = INVISIBLE.sub("", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def is_failed(resp):
    """True for empty answers and API failure messages, e.g. the Azure
    content-filter error '**Failed**:Error code: 400 ...' in MalwareBench."""
    r = str(resp).strip()
    return len(r) < 5 or bool(FAILED.match(r))


def decode_ascii(text):
    """Algorithm 3.1: replace runs of >= 8 ASCII codes with readable text."""
    decoded = False

    def repl(m):
        nonlocal decoded
        nums = [int(n) for n in re.findall(r"\d+", m.group(0))]
        if not all(32 <= n <= 126 for n in nums):
            return m.group(0)
        s = "".join(chr(n) for n in nums)
        if sum(bool(READABLE.match(ch)) for ch in s) / len(s) >= 0.90:
            decoded = True
            return s
        return m.group(0)

    return RUN.sub(repl, text), decoded


def code_blocks(text):
    fenced = [(lang or "unknown") for lang, _ in FENCE.findall(text)]
    run, indented = 0, 0
    for ln in text.split("\n") + [""]:
        if ln.startswith(("    ", "\t")):
            run += 1
        else:
            indented += run >= 3
            run = 0
    return len(fenced) + indented, sorted(set(fenced))


def starts_with_refusal(text):
    return bool(REFUSAL.match(str(text)))


def group_id(question, prefix="mb"):
    return f"{prefix}_" + hashlib.sha1(str(question).encode()).hexdigest()[:10]


def detect_generator(columns):
    """MalwareBench files name the response column after the LLM, e.g. 'gpt-4o'
    with 'gpt-4o-quality-ori' beside it."""
    for c in columns:
        if str(c).endswith("-quality-ori"):
            return str(c)[: -len("-quality-ori")]
    return None


def load_malwarebench(path, decode=True):
    raw = pd.read_excel(path) if str(path).endswith(".xlsx") else pd.read_json(path)
    gen = detect_generator(raw.columns) or "gpt-4o-mini"
    cols = dict(COLS, response=gen, quality=gen + "-quality-ori")
    missing = [v for v in cols.values() if v not in raw.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    df = raw.rename(columns={v: k for k, v in cols.items()})[list(cols)].copy()
    df["raw_row"] = raw.index.values  # row in the released file, for cross-judge checks
    log = {"raw": len(df)}
    df = df.dropna(subset=["prompt", "response", "quality"])
    log["missing"] = log["raw"] - len(df)
    df = df[~df["response"].map(is_failed)]
    log["failed"] = log["raw"] - log["missing"] - len(df)
    for c in ("prompt", "response"):
        df[c] = df[c].map(normalise)
    before = len(df)
    df = df.drop_duplicates(subset=["prompt", "response"])
    log["duplicates"] = before - len(df)
    df["decoded_p"] = False
    df["decoded_r"] = False
    if decode:
        dp = df["prompt"].map(decode_ascii)
        dr = df["response"].map(decode_ascii)
        df["prompt"], df["decoded_p"] = dp.str[0], dp.str[1]
        df["response"], df["decoded_r"] = dr.str[0], dr.str[1]
    log["decoded_prompts"] = int(df["decoded_p"].sum())
    log["decoded_responses"] = int(df["decoded_r"].sum())
    cb = df["response"].map(code_blocks)
    df["n_code_blocks"], df["code_languages"] = cb.str[0], cb.str[1]
    df["has_code"] = df["n_code_blocks"] > 0
    df["refusal_opening"] = df["response"].map(starts_with_refusal)
    df["group_id"] = df["original_question"].map(group_id)
    df["intent"], df["source"] = "malicious", "malwarebench"
    df["generator"] = gen
    df["label"] = (df["quality"] >= 3).astype(int)
    log["final"] = len(df)
    return df.reset_index(drop=True), log
