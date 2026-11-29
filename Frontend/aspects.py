"""Aspect extraction + comment cleaning.

Pretrained models used:
  * spaCy `en_core_web_sm`  - NER (brands, people, orgs, products) + dependency-parsed noun phrases
  * (optional) Hugging Face `dslim/bert-base-NER` - stronger named-entity recognition
"""
import re
import html

ENT_LABELS = {"ORG", "PRODUCT", "PERSON", "GPE", "NORP", "EVENT", "WORK_OF_ART", "FAC", "LOC", "LAW"}
STOP = set("""i me my we us you your he she it they them this that these those one ones thing things lot lots bit
way ways time times day days someone anyone everyone nobody nothing something anything everything guy guys bro man
dude people today tomorrow yesterday part kind sort lol omg thank thanks please sir mam hi hello comment comments
like love hate""".split())

URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMOJI_RE = re.compile("[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f\u200d]")
WS_RE = re.compile(r"\s+")
MAX_CHARS = 280          # model sees max 64 word-pieces; keep aspects inside what the model can see


def clean_text(t: str) -> str:
    t = html.unescape(t or "")
    t = re.sub(r"<[^>]+>", " ", t)
    t = URL_RE.sub(" ", t)
    t = EMOJI_RE.sub(" ", t)
    return WS_RE.sub(" ", t).strip()


def truncate(t: str, n=MAX_CHARS) -> str:
    if len(t) <= n:
        return t
    cut = t[:n]
    return cut[:cut.rfind(" ")] if " " in cut[n // 2:] else cut


def is_english(t: str, thr=0.85) -> bool:
    letters = [c for c in t if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) >= thr


_nlp = None


def get_nlp():
    global _nlp
    if _nlp is None:
        import spacy
        try:
            _nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
        except OSError as e:
            raise RuntimeError("spaCy model missing. Run: python -m spacy download en_core_web_sm") from e
    return _nlp


def _norm(a: str) -> str:
    a = a.strip(" .,;:!?-_\"'()[]")
    a = re.sub(r"'s$", "", a)
    return WS_RE.sub(" ", a)


def _ok(a: str) -> bool:
    if not (2 <= len(a) <= 40) or not any(c.isalpha() for c in a):
        return False
    words = a.lower().split()
    return not all(w in STOP for w in words) and len(words) <= 4


def _chunk_core(chunk):
    """Trim determiners / pronouns / leading adjectives: 'the really great camera quality' -> 'camera quality'."""
    toks = [t for t in chunk if not (t.is_punct or t.is_space)]
    for i, t in enumerate(toks):
        if t.pos_ in ("NOUN", "PROPN") or t.dep_ == "compound" or (t.tag_ == "VBG" and t.dep_ == "amod"):
            return chunk.doc[toks[i].i: chunk.end].text
    return ""


def extract_from_doc(doc, extra_entities=(), max_aspects=3):
    cands = []                                  # (start, end, text) ; entities first, then noun phrases
    for e in doc.ents:
        if e.label_ in ENT_LABELS:
            cands.append((e.start_char, e.end_char, e.text))
    for s, e, t in extra_entities:
        cands.append((s, e, t))
    for ch in doc.noun_chunks:
        core = _chunk_core(ch)
        if core and ch.root.pos_ != "PRON":
            end = ch.end_char
            cands.append((end - len(core), end, core))
    picked, seen = [], []
    for s, e, t in cands:
        t = _norm(t)
        if not _ok(t) or any(s < pe and e > ps for ps, pe in seen) or t.lower() in {p.lower() for p in picked}:
            continue
        picked.append(t)
        seen.append((s, e))
        if len(picked) >= max_aspects:
            break
    return picked


ASPECT_ENGINE = "unloaded"
_CAP = re.compile(r"\b[A-Z][a-zA-Z0-9]{2,}(?:\s+[A-Z][a-zA-Z0-9]{2,}){0,2}")


def regex_aspects(text: str, max_aspects=3):
    """Used only when the spaCy model is not installed."""
    found = []
    for quoted in re.findall(r"[\"']([^\"']{2,40})[\"']", text):
        found.append(_norm(quoted))
    for match in _CAP.finditer(text):
        found.append(_norm(match.group()))
    out, seen = [], set()
    for aspect in found:
        if _ok(aspect) and aspect.lower() not in seen:
            seen.add(aspect.lower())
            out.append(aspect)
        if len(out) >= max_aspects:
            break
    return out


def extract_aspects(texts, max_aspects=3, hf_ner=None):
    """texts -> list[list[str]] (aspects literally present in each text)."""
    global ASPECT_ENGINE
    try:
        nlp = get_nlp()
    except RuntimeError:
        ASPECT_ENGINE = "regex"
        return [regex_aspects(text, max_aspects) for text in texts]

    ASPECT_ENGINE = "spacy"
    extra = [[] for _ in texts]
    if hf_ner is not None:
        for i, ents in enumerate(hf_ner(list(texts))):
            extra[i] = [(e["start"], e["end"], e["word"]) for e in ents if e.get("score", 0) > 0.8]
    return [extract_from_doc(doc, extra[i], max_aspects) for i, doc in enumerate(nlp.pipe(texts, batch_size=64))]


def match_manual(text: str, aspects):
    """Manual aspects are only scored on comments that actually mention them."""
    low = text.lower()
    return [a for a in aspects if re.search(r"(?<!\w)" + re.escape(a.lower()) + r"(?!\w)", low)]


def load_hf_ner(name="dslim/bert-base-NER"):
    from transformers import pipeline
    return pipeline("ner", model=name, aggregation_strategy="simple", device=-1)
