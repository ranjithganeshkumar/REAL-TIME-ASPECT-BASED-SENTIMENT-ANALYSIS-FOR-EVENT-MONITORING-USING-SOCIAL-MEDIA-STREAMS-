"""Load AT-KAN-DGSR and score (text, aspect) pairs.

The checkpoint `at_kan_dgsr_full.pt` is the `full` variant trained in
AT_KAN_DGSR_SEntFiN.ipynb: FinBERT encodes `[CLS] text [SEP] aspect [SEP]`,
an aspect-span mask marks the aspect inside the text, and the KAN head
predicts negative / neutral / positive.
"""
from __future__ import annotations

import threading
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from model import ATKAN_DGSR

ENCODER = "ProsusAI/finbert"
MAX_LEN = 64
LABELS = ["negative", "neutral", "positive"]
CHECKPOINT = Path(__file__).resolve().parent / "at_kan_dgsr_full.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_LOCK = threading.Lock()

_tokenizer = None
_model = None


def _load():
    global _tokenizer, _model
    if _model is not None:
        return _tokenizer, _model
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"Model file not found at {CHECKPOINT}. "
            "Keep at_kan_dgsr_full.pt in the Backend folder."
        )

    tokenizer = AutoTokenizer.from_pretrained(ENCODER)
    if not tokenizer.is_fast:
        raise RuntimeError("FinBERT tokenizer must be the fast version (offset mapping).")

    network = ATKAN_DGSR(
        enc_name=ENCODER,
        variant="full",
        d=128,
        n_cls=3,
        drop=0.2,
    )
    try:
        state = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
    except TypeError:
        state = torch.load(CHECKPOINT, map_location=DEVICE)
    network.load_state_dict(state, strict=True)
    network.to(DEVICE)
    network.eval()
    _tokenizer, _model = tokenizer, network
    return tokenizer, network


def model_info() -> dict:
    tokenizer, network = _load()
    return {
        "model": "AT-KAN-DGSR",
        "variant": network.variant,
        "checkpoint": CHECKPOINT.name,
        "encoder": ENCODER,
        "labels": LABELS,
        "max_length": MAX_LEN,
        "device": str(DEVICE),
        "tokenizer": tokenizer.name_or_path,
    }


def aspect_mask_for(text: str, aspect: str, offsets, sequence_ids) -> list[int]:
    """1s on tokens that overlap the aspect span inside the comment text."""
    mask = [0] * len(offsets)
    start = text.lower().find(aspect.lower())
    if start >= 0:
        end = start + len(aspect)
        for i, ((a, b), sid) in enumerate(zip(offsets, sequence_ids)):
            if sid == 0 and b > a and a < end and b > start:
                mask[i] = 1
    if not sum(mask):
        for i, sid in enumerate(sequence_ids):
            if sid == 1:
                mask[i] = 1
    if not sum(mask):
        mask[0] = 1
    return mask


def _forward(texts: list[str], aspects: list[str]) -> list[dict]:
    tokenizer, network = _load()
    encoded = tokenizer(
        texts,
        aspects,
        truncation="only_first",
        max_length=MAX_LEN,
        padding=True,
        return_tensors="pt",
        return_offsets_mapping=True,
    )
    offsets = encoded.pop("offset_mapping").tolist()
    masks = [
        aspect_mask_for(text, aspect, offsets[i], encoded.sequence_ids(i))
        for i, (text, aspect) in enumerate(zip(texts, aspects))
    ]
    aspect_mask = torch.tensor(masks, dtype=torch.long, device=DEVICE)
    inputs = {key: value.to(DEVICE) for key, value in encoded.items()}

    with _LOCK, torch.inference_mode():
        logits = network(**inputs, aspect_mask=aspect_mask)
        probabilities = F.softmax(logits.float(), dim=-1).cpu().tolist()

    rows = []
    for aspect, probs in zip(aspects, probabilities):
        index = max(range(len(probs)), key=lambda i: probs[i])
        rows.append(
            {
                "aspect": aspect,
                "sentiment": LABELS[index],
                "confidence": round(probs[index] * 100, 2),
                "probabilities": {
                    label: round(prob * 100, 2) for label, prob in zip(LABELS, probs)
                },
            }
        )
    return rows


def score_pairs(pairs: list[tuple[str, str]], batch_size: int = 16) -> list[dict]:
    """Score each (text, aspect) pair. Output is aligned with `pairs`."""
    if not pairs:
        return []
    batch_size = max(1, min(int(batch_size), 64))
    output: list[dict] = []
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        texts = [text for text, _ in chunk]
        aspects = [aspect for _, aspect in chunk]
        output.extend(_forward(texts, aspects))
    return output
