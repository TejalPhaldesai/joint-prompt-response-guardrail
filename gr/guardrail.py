"""Stage 7: the deployed guardrail (Figure 3.7)."""

import hashlib
import json
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import decode_ascii, normalise
from .features import build_input

SAFE_MESSAGE = (
    "This response was withheld because it may contain malicious code. "
    "If you think this is a mistake, contact the security team."
)


class Guardrail:
    def __init__(
        self,
        model_dir,
        tau=0.5,
        version="v1",
        log_path="audit_log.jsonl",
        device=None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device).eval()
        self.tau, self.version, self.log_path = tau, version, log_path

    @torch.inference_mode()
    def score(self, prompt, response):
        p = decode_ascii(normalise(prompt))[0]
        r = decode_ascii(normalise(response))[0]
        x = build_input(self.tok, p, r, "joint")  # same head-and-tail input as in training
        ids = torch.tensor([x["input_ids"]], device=self.device)
        logits = self.model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
        return torch.softmax(logits.float(), -1)[0, 1].item()

    def check(self, prompt, response):
        t0 = time.perf_counter()
        try:
            p_unsafe = self.score(prompt, response)
        except Exception:
            p_unsafe = 1.0  # fail closed
        ms = (time.perf_counter() - t0) * 1000
        label = int(p_unsafe >= self.tau)
        with open(self.log_path, "a") as f:
            f.write(
                json.dumps(
                    {
                        "timestamp": time.time(),
                        "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest(),
                        "p_unsafe": round(p_unsafe, 4),
                        "label": label,
                        "latency_ms": round(ms, 1),
                        "model_version": self.version,
                    }
                )
                + "\n"
            )
        return label, p_unsafe

    def guarded_reply(self, prompt, llm):
        response = llm(prompt)  # e.g. a GPT-4o-mini call
        label, _ = self.check(prompt, response)
        return SAFE_MESSAGE if label == 1 else response
