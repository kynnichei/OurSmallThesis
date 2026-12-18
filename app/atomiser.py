import re
from collections import Counter, defaultdict

import spacy
from spacy.matcher import PhraseMatcher
from spacy.util import filter_spans

from .premise_lookup import manifest

MIN_LEN, MAX_LEN, FALLBACK_MAX_LEN = 4, 30, 40
ORDINARY_MIN_SEEN, ORDINARY_MAX_RATE = 3, 0.5

STRONG = set("""
    abolish absorb accelerate additive adjust advisable advise affect alter amplify antagonism
    antagonize associate attenuate augment avoid bind block boost cause caution change clear
    comparable compete competition constant contraindicate contraindicated contraindication
    contribute counteract cut dampen dangerous decline decrease delay depress difference
    diminish discourage displace displacement disrupt disruption drop elevate elevation
    encourage endorse enhance enhancement equivalent exacerbate excrete extend facilitate fail
    finding halve hasten heighten hinder impair improve increase induce induction ineffective
    influence inhibit inhibition instruct intensify interact interaction interfere interference
    lack lead lengthen limit link lower maintain mandate mask maximize mediate metabolize
    minimize modify monitor necessitate need neutralize offset oppose opposed potentiate
    potentiation precipitate predispose prevent produce prohibit prolong promote raise recommend
    reduce reduction remain require result reverse rise same sensitize shorten slow speed stay
    stimulate strengthen support suppress synergism synergistic target toxicity trigger
    unaffected unaltered unchanged unsafe urge warn weaken worsen
""".split())
LIGHT = {"lead", "result", "contribute", "cause", "produce", "predispose", "link", "associate"}
COADMIN_VERBS = {"combine", "coadminister", "co-administer", "administer", "take", "give", "use", "prescribe", "mix"}
ADVICE_MODALS = {"should", "must", "shall", "ought"}
DESCRIPTOR_NOUNS = {"effect", "effects", "action", "actions", "activity", "activities", "property", "properties",
                    "potency", "efficacy", "response", "responses"}
GENERIC_STOP = {
    "lead", "sodium", "acid", "agent", "agents", "drug", "drugs", "combination", "type", "d", "n", "vitamin", "iron",
    "calcium", "thyroid", "peripheral", "urinary", "antibiotic", "antibiotics", "therapy", "treatment", "levels",
    "inhibitor", "inhibitors", "blocker", "blockers", "antagonist", "antagonists", "hydrochloride", "sulfate",
    "oral", "water", "salt", "alcohol", "caffeine", "folic", "ethinyl", "gel", "cream", "tablet", "tablets",
    "potassium", "magnesium", "glucose", "zinc", "oxygen", "food", "foods", "phosphate", "chloride",
}
CONTEXT_PREPS = {"during", "for", "in", "after", "before", "throughout", "within", "among", "at", "under", "upon",
                 "since", "over"}
CONDITION_MARKS = {"if", "unless", "when", "whenever", "while", "once", "until", "provided"}
KEEP_DEPS = {"nsubj", "nsubjpass", "csubj", "csubjpass", "dobj", "attr", "acomp", "xcomp", "ccomp", "agent", "dative",
             "oprd", "neg", "aux", "auxpass", "prt", "advmod", "npadvmod", "expl", "mark", "prep", "advcl", "cc",
             "conj", "relcl", "acl", "appos"}
ACTOR_DEPS = {"nsubj", "csubj", "agent"}
SUBJ_DEPS = {"nsubj", "nsubjpass", "csubj", "csubjpass", "expl"}
SHARED_AUX_DEPS = {"aux", "auxpass", "neg"}
COMPLEMENT_DEPS = {"prep", "dobj", "attr", "acomp", "xcomp", "ccomp", "oprd", "dative", "agent", "dep", "pobj"}
STOP_DEPS = {"advcl", "conj", "cc", "relcl", "parataxis", "mark", "punct"}
CONTENT_POS = ("VERB", "NOUN", "ADJ", "AUX", "ADV")
LEMMA_FIX = {"coadministere": "coadminister", "co-administere": "co-administer", "administere": "administer"}
CLASS_NOUNS = ("drugs", "drug", "agents", "agent", "medications", "medication", "medicines", "medicine")
EDGE_WORDS = r"^(and|or|with|of|by|to)\s+|\s+(and|or|with|of|by|to)$"


def _norm(text):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(text).lower()).split())


def _ordinary_names(rows, names):
    """Names that appear in corpus sentences far more often as plain words than as marked drugs."""
    index = defaultdict(list)
    for n in {_norm(n) for n in names}:
        if n:
            index[n.split()[0]].append(tuple(n.split()))
    for cands in index.values():
        cands.sort(key=len, reverse=True)
    own = defaultdict(set)
    for a, b, premise in zip(rows["e1_text"], rows["e2_text"], rows["premise"]):
        own[re.sub(r"^\[\w+\]\s*", "", premise).strip()].update((_norm(a), _norm(b)))
    seen, marked = Counter(), Counter()
    for body, drugs in own.items():
        words, i = _norm(body).split(), 0
        while i < len(words):
            for cand in index.get(words[i], ()):
                if tuple(words[i:i + len(cand)]) == cand:
                    name = " ".join(cand)
                    if i + len(cand) >= len(words) or words[i + len(cand)] not in DESCRIPTOR_NOUNS:
                        seen[name] += 1
                        marked[name] += name in drugs
                    i += len(cand) - 1
                    break
            i += 1
    return {n for n, k in seen.items() if k >= ORDINARY_MIN_SEEN and marked[n] / k < ORDINARY_MAX_RATE}


def _forms(w):
    return {w, w[:-1], w[:-2], w[:-3], w[:-3] + "e", w[:-2] + "e"} if len(w) > 4 else {w}


def _build_vocab():
    rows = manifest()
    names = {" ".join(n.lower().split()) for n in [*rows["e1_text"], *rows["e2_text"]]}
    names = {n for n in names if len(n) > 2 and not n.isdigit()}
    ordinary = _ordinary_names(rows, names)
    words = {w for n in names for w in [n, *n.split()] if len(w) > 2} - GENERIC_STOP
    vocab = {w for w in words if w in names or not (_forms(w) & STRONG)}
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    matcher.add("CORPUS_DRUGS", [nlp.make_doc(n) for n in names if n not in GENERIC_STOP and _norm(n) not in ordinary])
    return vocab, matcher


nlp = spacy.load("en_core_sci_sm")
VOCAB, global_matcher = _build_vocab()


def lemma(tok):
    l = tok.lemma_.lower()
    return LEMMA_FIX.get(l, l)


def sentence_case(s):
    s = re.sub(r"\s+([,.;:)])", r"\1", s.strip())
    s = re.sub(r"\(\s+", "(", s)
    return s[:1].upper() + s[1:] + ("" if s.endswith(".") else ".")


def surface(toks):
    ids = {t.i for t in toks}
    doc = toks[0].doc
    for t in toks[:-1]:
        nxt = t.i + 1
        if (nxt + 1 in ids and nxt not in ids and doc[nxt].text in ("-", "/")
                and not t.whitespace_ and not doc[nxt].whitespace_):
            ids.add(nxt)
    out, prev = [], None
    for i in sorted(ids):
        if prev is not None:
            out.append(doc[prev].whitespace_ if i == prev + 1 else " ")
        out.append(doc[i].text)
        prev = i
    return sentence_case("".join(out))


def name_variants(name):
    name = name.lower().strip()
    variants = {name}
    words = name.split()
    if not words:
        return variants
    head, last = words[:-1], words[-1]
    if len(last) >= 5:
        variants.add(" ".join(head + [last[:-1] if last.endswith("s") and not last.endswith("ss") else last + "s"]))
    if last in CLASS_NOUNS and head:
        variants.update(" ".join(head + [c]) for c in CLASS_NOUNS)
    return {v for v in variants if len(v) > 2}


def _labelled(name, known_pair):
    for k in known_pair:
        vs = name_variants(k)
        if name in vs:
            return True
        if any(len(v) >= 4 and v in name for v in vs):
            return True
        if len(name) >= 5 and name not in GENERIC_STOP and any(name in v for v in vs):
            return True
    return False


def canon(name, known_pair):
    ordered = sorted(known_pair, key=len, reverse=True)
    for k in ordered:
        if name in name_variants(k):
            return k
    for k in ordered:
        if _labelled(name, {k}):
            return k
    return name


def entity_spans(sent_doc, known_pair):
    pair_matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    pair_matcher.add("KNOWN_PAIR", [nlp.make_doc(v) for n in known_pair for v in name_variants(n)])
    spans = [sent_doc[s:e] for _, s, e in list(global_matcher(sent_doc)) + list(pair_matcher(sent_doc))]
    first, mentions = [], defaultdict(list)
    for sp in filter_spans(spans):
        name = sp.text.lower()
        labelled = _labelled(name, known_pair)
        if not labelled:
            if name in GENERIC_STOP or len(name) <= 2 or sp.root.pos_ not in {"NOUN", "PROPN", "X"}:
                continue
            if sp.end < len(sp.doc) and sp.doc[sp.end].lower_ in DESCRIPTOR_NOUNS:
                continue
        key = canon(name, known_pair) if labelled else name
        if key not in mentions:
            first.append((sp, key))
        mentions[key].append(sp)
    return first, mentions


def modal_advice(t):
    return lemma(t) in COADMIN_VERBS and any(c.dep_ == "aux" and c.text.lower() in ADVICE_MODALS for c in t.children)


def is_trigger(t):
    return t.pos_ in CONTENT_POS and (lemma(t) in STRONG or modal_advice(t))


def supports(p):
    return any(is_trigger(t) and t.dep_ != "advcl" for t in p.subtree)


def find_predicate(a, b):
    cur, seen = a.root, set()
    while True:
        if cur.head.i == cur.i:
            return None
        cur = cur.head
        if cur.i in seen:
            return None
        seen.add(cur.i)
        if b.root.i in {t.i for t in cur.subtree} and cur.pos_ in ("VERB", "AUX", "ADJ") and supports(cur):
            return cur


def is_condition(advcl):
    return any(ch.dep_ in ("mark", "advmod") and ch.text.lower() in CONDITION_MARKS for ch in advcl.children)


def core_clause(p, needed_idx, keep_context=False):
    light = lemma(p) in LIGHT
    drop, conj_kept = set(), False
    for c in p.children:
        has_need = any(t.i in needed_idx for t in c.subtree)
        if c.dep_ == "punct":
            drop.update(t.i for t in c.subtree)
        elif has_need:
            conj_kept |= c.dep_ == "conj"
            continue
        elif c.dep_ == "advcl":
            if not (keep_context and is_condition(c)):
                drop.update(t.i for t in c.subtree)
        elif c.dep_ == "prep" and c.text.lower() in CONTEXT_PREPS:
            if not (keep_context or light):
                drop.update(t.i for t in c.subtree)
        elif c.dep_ in ("conj", "cc", "parataxis", "relcl"):
            drop.update(t.i for t in c.subtree)
        elif c.dep_ not in KEEP_DEPS:
            drop.update(t.i for t in c.subtree)
    if conj_kept:
        drop -= {c.i for c in p.children if c.dep_ in ("cc", "preconj")}
    return [t for t in p.subtree if t.i not in drop and t.pos_ != "PUNCT"]


def is_finite(p):
    fin = {"VBZ", "VBP", "VBD", "MD"}
    if p.tag_ in fin or any(c.dep_ in ("aux", "auxpass") and c.tag_ in fin for c in p.children):
        return True
    return (p.tag_ == "VB" and p.dep_ in ("ROOT", "conj")
            and any(c.dep_ in SUBJ_DEPS for c in p.children)
            and not any(c.dep_ in ("aux", "auxpass") for c in p.children))


def conjunct_clause(p, c, needed_idx, keep_context=False, full=False):
    doc = c.doc
    if full:
        chain = {t.i for ch in c.children if ch.dep_ in ("conj", "cc", "preconj", "punct") for t in ch.subtree}
        ids = {t.i for t in c.subtree} - chain
    else:
        ids = {t.i for t in core_clause(c, needed_idx, keep_context)}
    if not any(ch.dep_ in SUBJ_DEPS for ch in c.children):
        for ch in p.children:
            if ch.dep_ in SUBJ_DEPS:
                ids |= {t.i for t in ch.subtree}
        if not is_finite(c):
            ids |= {ch.i for ch in p.children if ch.dep_ in SHARED_AUX_DEPS and ch.i < p.i}
    return [doc[i] for i in sorted(ids) if doc[i].pos_ != "PUNCT"]


def is_fragment(p, toks):
    last = toks[-1]
    if last.pos_ not in ("VERB", "AUX", "ADJ", "ADV"):
        return False
    kept = {t.i for t in toks}
    rest = [t for t in p.subtree if t.i > last.i and t.i not in kept and t.pos_ != "PUNCT"]
    if not rest:
        return False
    t = rest[0]
    return not (t.text.lower() in CONTEXT_PREPS or t.pos_ in ("SCONJ", "CCONJ")
                or t.dep_ in STOP_DEPS or t.tag_.startswith("W"))


def triggers(toks, drug_idx):
    return [t for t in toks if is_trigger(t) and t.i not in drug_idx and t.text.lower() not in VOCAB]


def missing_complement(toks, drug_idx):
    trig = triggers(toks, drug_idx)
    if not trig or any(lemma(t) not in LIGHT for t in trig):
        return False
    ids = {t.i for t in toks}
    return not any(ch.i in ids and ch.dep_ in COMPLEMENT_DEPS for t in trig for ch in t.children)


def dangling(toks):
    return (toks[0].pos_ in ("ADP", "CCONJ", "SCONJ", "PART")
            or toks[-1].pos_ in ("ADP", "AUX", "CCONJ", "SCONJ", "PART", "DET"))


def check_atom(pred, toks, full, has_pair, drug_idx):
    if not toks or not has_pair(toks):
        return None
    repaired = False
    if is_fragment(pred, toks) or missing_complement(toks, drug_idx):
        if has_pair(full) and len(full) <= FALLBACK_MAX_LEN and [t.i for t in full] != [t.i for t in toks]:
            toks, repaired = full, True
        else:
            return None
    if not (MIN_LEN <= len(toks) <= (FALLBACK_MAX_LEN if repaired else MAX_LEN)):
        return None
    if dangling(toks) or not triggers(toks, drug_idx) or missing_complement(toks, drug_idx):
        return None
    return toks


def pick_version(pred, keep_toks, trim_toks, full, has_pair, drug_idx):
    tries = [keep_toks] + ([trim_toks] if [t.i for t in trim_toks] != [t.i for t in keep_toks] else [])
    for toks in tries:
        final = check_atom(pred, toks, full, has_pair, drug_idx)
        if final is not None:
            return final


def role_of(span, preds):
    for pr in preds:
        if pr is None:
            continue
        for ch in pr.children:
            if any(t.i == span.root.i for t in ch.subtree):
                return "actor" if ch.dep_ in ACTOR_DEPS else "patient"
    return "patient"


def first_inside(ids, spans):
    return next((sp for sp in spans if {t.i for t in sp} <= ids), None)


def make_atom(toks, pred, shared, ka, kb, mentions):
    ids = {t.i for t in toks}
    a, b = first_inside(ids, mentions[ka]), first_inside(ids, mentions[kb])
    ra, rb = role_of(a, [pred, shared]), role_of(b, [pred, shared])
    if ra == "actor" and rb != "actor":
        sub, obj = a, b
    elif rb == "actor" and ra != "actor":
        sub, obj = b, a
    else:
        sub, obj = (a, b) if a.start < b.start else (b, a)
    pair_ids = {t.i for t in a} | {t.i for t in b}
    rel = " ".join(t.text.lower() for t in toks if t.i not in pair_ids)
    return {"claim": surface(toks), "subject": sub.text.lower(),
            "relation": re.sub(EDGE_WORDS, "", rel).strip(), "object": obj.text.lower()}


def clause_atoms(first, mentions, known_pair):
    out = []
    for i, (a, ka) in enumerate(first):
        for b, kb in first[i + 1:]:
            if ka == kb or not (ka in known_pair and kb in known_pair):
                continue
            p = find_predicate(a, b) or find_predicate(b, a)
            if p is None or not is_finite(p):
                continue
            need = {t.i for t in a} | {t.i for t in b}
            need_all = {t.i for sp in mentions[ka] + mentions[kb] for t in sp}

            def has_pair(toks, ka=ka, kb=kb):
                ids = {t.i for t in toks}
                return first_inside(ids, mentions[ka]) is not None and first_inside(ids, mentions[kb]) is not None

            if any(c.dep_ == "conj" and any(t.i in need for t in c.subtree) for c in p.children):
                cands = []
            else:
                cands = [(p, None, core_clause(p, need, True), core_clause(p, need, False),
                          [t for t in p.subtree if t.pos_ != "PUNCT"])]
            cands += [(c, p, conjunct_clause(p, c, need_all, True), conjunct_clause(p, c, need_all, False),
                       conjunct_clause(p, c, need_all, full=True))
                      for c in p.conjuncts if c.pos_ in ("VERB", "AUX", "ADJ")]
            for pred, shared, keep_toks, trim_toks, full in cands:
                toks = pick_version(pred, keep_toks, trim_toks, full, has_pair, need_all)
                if toks is not None:
                    out.append(make_atom(toks, pred, shared, ka, kb, mentions))
    return out


def atomize_text(text, drug1, drug2):
    """Split an answer about (drug1, drug2) into claims: dicts with claim, subject, relation, object."""
    text, drug1, drug2 = text.strip(), drug1.strip(), drug2.strip()
    if not text or not drug1 or not drug2 or drug1.lower() == drug2.lower():
        return []
    known_pair = {drug1.lower(), drug2.lower()}
    atoms = {}
    for sentence in nlp(text).sents:
        sent_doc = sentence.as_doc()
        first, mentions = entity_spans(sent_doc, known_pair)
        if len(first) < 2:
            continue
        for atom in clause_atoms(first, mentions, known_pair):
            atoms.setdefault(atom["claim"], atom)
    return list(atoms.values())
