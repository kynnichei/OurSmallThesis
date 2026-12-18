import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MIN_PAIRS = 3  # interacting pairs a drug needs to appear in the Drug 1 list (drops spelling variants)
TAG = re.compile(r"^\s*\[(?:DRUGBANK|MEDLINE)\]\s*", re.IGNORECASE)


def _norm(name):
    return " ".join(str(name).lower().split())


def _key(a, b):
    return tuple(sorted((_norm(a), _norm(b))))


@lru_cache(maxsize=1)
def manifest():
    files = [ROOT / f"{split}_raw_manifest.csv" for split in ("train", "val", "test")]
    cols = ["e1_text", "e2_text", "premise", "interaction_type"]
    rows = pd.concat([pd.read_csv(f, usecols=cols) for f in files], ignore_index=True)
    rows = rows.dropna(subset=cols[:3])
    rows[cols[:3]] = rows[cols[:3]].astype(str)
    return rows


@lru_cache(maxsize=1)
def _index():
    rows = manifest()
    rows = rows[rows["interaction_type"].astype(str).str.lower() != "none"]
    premises, display, partners = {}, {}, defaultdict(set)
    for e1, e2, premise in zip(rows["e1_text"], rows["e2_text"], rows["premise"]):
        e1, e2 = e1.strip(), e2.strip()
        a, b = _norm(e1), _norm(e2)
        if a == b:
            continue
        premises.setdefault(_key(e1, e2), TAG.sub("", premise).strip())  # first sentence wins
        display.setdefault(a, e1)
        display.setdefault(b, e2)
        partners[a].add(b)
        partners[b].add(a)
    return premises, display, partners


def drug_choices():
    _, display, partners = _index()
    return sorted((display[d] for d, p in partners.items() if len(p) >= MIN_PAIRS), key=str.lower)


def partners_of(drug):
    _, display, partners = _index()
    return sorted((display[p] for p in partners.get(_norm(drug), ())), key=str.lower)


def get_premise(drug1, drug2):
    return _index()[0].get(_key(drug1, drug2))
