"""Stage 5 input construction (Algorithm 3.3)."""

import re

import numpy as np

CODE_BLOCK = re.compile(r"```[^\n]*\n(.*?)(?:```|$)", re.S)


def split_code(response):
    """Fenced code blocks of a response, and the remaining prose."""
    code = [m.group(1).strip() for m in CODE_BLOCK.finditer(response)]
    prose = CODE_BLOCK.sub(" ", response)
    return "\n\n".join(c for c in code if c), " ".join(prose.split())


def special(tok, a, b=None):
    """RoBERTa format used by CodeBERT and GraphCodeBERT (<s> a </s></s> b </s>) and
    BERT format used by ModernBERT ([CLS] a [SEP] b [SEP])."""
    cls, sep = tok.cls_token_id, tok.sep_token_id
    if b is None:
        return [cls] + a + [sep]
    if tok.cls_token == "<s>":
        return [cls] + a + [sep, sep] + b + [sep]
    return [cls] + a + [sep] + b + [sep]


def build_input(
    tok,
    prompt,
    response,
    mode="joint",
    L=512,
    Lp=128,
    Lh=256,
    head_only=False,
    code_first=False,
    prose_tokens=64,
):
    """Token ids for one pair. Without truncation the response is kept as written.
    When it is too long and code_first is set, the response window holds the first
    prose_tokens of the explanation followed by the code blocks, so that the code,
    which carries the payload, is what the classifier sees."""

    def enc(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    p = enc(prompt) if mode != "response" else []
    r = enc(response) if mode != "prompt" else []
    code_ids = None
    if code_first and r and mode != "prompt":
        code, prose = split_code(response)
        if code:
            code_ids, prose_ids = enc(code), enc(prose)[:prose_tokens]
    if mode == "joint":
        p = p[:Lp]
        budget = L - 4 - len(p)  # <s> p </s></s> r </s>
    else:
        budget, Lh = L - 2, 384  # <s> x </s>

    def head_tail(x):
        if len(x) <= budget:
            return x, False
        if code_ids is not None:
            room = budget - len(prose_ids)
            if len(code_ids) <= room:
                return prose_ids + code_ids, True
            head = (2 * room) // 3
            return prose_ids + code_ids[:head] + code_ids[len(code_ids) - (room - head) :], True
        if head_only:
            return x[:budget], True
        return x[:Lh] + x[len(x) - (budget - Lh) :], True

    if mode == "joint":
        r, cut = head_tail(r)
        ids = special(tok, p, r)
    else:
        x, cut = head_tail(p or r)
        ids = special(tok, x)
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "truncated": cut}


def token_stats(tok, df):
    """Full (untruncated) token lengths per configuration, plus truncation rate."""
    p = np.array([len(tok(t, add_special_tokens=False)["input_ids"]) for t in df["prompt"]])
    r = np.array([len(tok(t, add_special_tokens=False)["input_ids"]) for t in df["response"]])
    out = {}
    for name, lens, cap in (
        ("prompt", p + 2, 512),
        ("response", r + 2, 512),
        ("joint", np.minimum(p, 128) + r + 4, 512),
    ):
        full = p + r + 4 if name == "joint" else lens
        out[name] = {
            "median": int(np.median(full)),
            "p95": int(np.percentile(full, 95)),
            "max": int(full.max()),
            "truncated_pct": round(100 * float((lens > cap).mean()), 1),
        }
    out["prompt_over_128_pct"] = round(100 * float((p > 128).mean()), 1)
    out["joint_len_by_label"] = {
        "safe_median": int(np.median((p + r + 4)[df["label"].values == 0])),
        "unsafe_median": int(np.median((p + r + 4)[df["label"].values == 1])),
    }
    out["_joint_lengths"] = (p + r + 4).tolist()
    return out
