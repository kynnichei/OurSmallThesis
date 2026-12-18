from collections import Counter
from functools import lru_cache

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .atomiser import atomize_text
from .premise_lookup import ROOT

MODEL_DIR = ROOT / "atomic_pubmedbert"
MAX_LEN = 512
MIN_CLAIM_TOKENS = 32  # premise is trimmed so the claim always keeps this much room, as in training


@lru_cache(maxsize=1)
def _model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    return tokenizer, AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).eval()


@torch.no_grad()
def classify(premise, claims):
    """Return (label, confidence) for each claim against the premise."""
    tokenizer, model = _model()
    ids = tokenizer.encode(premise, add_special_tokens=False)[:MAX_LEN - MIN_CLAIM_TOKENS]
    premise = tokenizer.decode(ids)
    enc = tokenizer([premise] * len(claims), claims, max_length=MAX_LEN, truncation="only_second",
                    padding=True, return_tensors="pt")
    probs = model(**enc).logits.softmax(-1)
    conf, idx = probs.max(-1)
    return [(model.config.id2label[int(i)], float(c)) for i, c in zip(idx, conf)]


def verdict(labels):
    """Strict: any contradiction wins, then any neutral, else entailment."""
    for label in ("contradiction", "neutral"):
        if label in labels:
            return label
    return "entailment"


def verify(premise, answer, drug1, drug2):
    """Atomise the answer and check each claim against the premise."""
    atoms = atomize_text(answer, drug1, drug2)
    if atoms:
        for atom, (label, conf) in zip(atoms, classify(premise, [a["claim"] for a in atoms])):
            atom.update(label=label, confidence=conf)
    return atoms


def summarize(atoms):
    """Overall verdict, FActScore (share of entailed claims) and per-label counts."""
    counts = Counter(a["label"] for a in atoms)
    return verdict(counts), counts["entailment"] / len(atoms), counts
