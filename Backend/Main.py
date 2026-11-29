"""Sentiment API for YouTube comments and live chat.

Start from this folder so the checkpoint path resolves:

    python -m uvicorn Main:app --host 127.0.0.1 --port 8000

POST /predict
    {"title": "comment text", "aspects": ["battery", "price"]}

POST /predict/batch
    {"items": [{"id": "c1", "text": "...", "aspects": ["battery"]}], "batch_size": 16}
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import inference


app = FastAPI(
    title="AT-KAN-DGSR Sentiment API",
    description="Aspect sentiment for YouTube comments and live chat, using at_kan_dgsr_full.pt.",
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    title: str = Field(min_length=1, description="Comment or live-chat message")
    aspects: list[str] = Field(min_length=1, max_length=12)


class BatchItem(BaseModel):
    id: str = ""
    text: str = Field(min_length=1)
    aspects: list[str] = Field(min_length=1, max_length=12)


class BatchRequest(BaseModel):
    items: list[BatchItem] = Field(min_length=1, max_length=64)
    batch_size: int = Field(default=16, ge=1, le=64)


def _clean_aspects(aspects: list[str]) -> list[str]:
    cleaned, seen = [], set()
    for aspect in aspects:
        text = aspect.strip()
        key = text.lower()
        if text and key not in seen:
            seen.add(key)
            cleaned.append(text)
    if not cleaned:
        raise HTTPException(status_code=400, detail="At least one aspect is required.")
    return cleaned


@app.on_event("startup")
def _startup():
    inference.model_info()


@app.get("/")
def home():
    info = inference.model_info()
    return {
        "message": "AT-KAN-DGSR API is running",
        "predict": "/predict",
        "batch": "/predict/batch",
        **info,
    }


@app.get("/health")
def health():
    info = inference.model_info()
    return {"status": "healthy", "model_loaded": True, **info}


@app.post("/predict")
def predict(request: PredictionRequest):
    title = request.title.strip()
    aspects = _clean_aspects(request.aspects)
    if not title:
        raise HTTPException(status_code=400, detail="Comment text is empty.")
    try:
        predictions = inference.score_pairs([(title, aspect) for aspect in aspects])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"title": title, "predictions": predictions}


@app.post("/predict/batch")
def predict_batch(request: BatchRequest):
    """Score many comments in one call. Each item keeps its own id."""
    flat: list[tuple[str, str]] = []
    owners: list[tuple[int, str]] = []
    prepared = []
    for item in request.items:
        text = item.text.strip()
        aspects = _clean_aspects(item.aspects)
        if not text:
            raise HTTPException(status_code=400, detail="A batch item has empty text.")
        prepared.append({"id": item.id, "text": text, "aspects": aspects})
        for aspect in aspects:
            flat.append((text, aspect))
            owners.append((len(prepared) - 1, aspect))

    try:
        scored = inference.score_pairs(flat, batch_size=request.batch_size)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    grouped = [[] for _ in prepared]
    for (index, _), prediction in zip(owners, scored):
        grouped[index].append(prediction)

    results = [
        {"id": item["id"], "text": item["text"], "predictions": grouped[i]}
        for i, item in enumerate(prepared)
    ]
    return {"count": len(results), "results": results}
