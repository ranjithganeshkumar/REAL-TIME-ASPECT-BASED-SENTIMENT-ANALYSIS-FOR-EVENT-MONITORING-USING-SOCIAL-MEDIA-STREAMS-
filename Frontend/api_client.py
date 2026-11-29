"""Client for the AT-KAN-DGSR API.

Single comment:  POST /predict        {"title", "aspects"}
Many comments:   POST /predict/batch   {"items": [{"id", "text", "aspects"}]}

Probabilities may be 0-1 or 0-100. This module always returns fractions in 0-1
and a score = P(positive) - P(negative), from -1 to +1.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

LABELS = ("negative", "neutral", "positive")


def check_api(base: str, timeout: float = 4) -> bool:
    root = base.rstrip("/")
    try:
        response = requests.get(f"{root}/health", timeout=timeout)
        if response.status_code == 200:
            return True
        return requests.get(f"{root}/openapi.json", timeout=timeout).status_code == 200
    except requests.RequestException:
        return False


def api_info(base: str, timeout: float = 4) -> dict | None:
    try:
        response = requests.get(f"{base.rstrip('/')}/health", timeout=timeout)
        if response.status_code == 200:
            return response.json()
    except requests.RequestException:
        return None
    return None


def _as_fraction(value):
    if value is None:
        return None
    return value / 100.0 if value > 1.0001 else value


def normalize(payload: dict, aspects: list[str]) -> list[dict]:
    predictions = payload.get("predictions", payload if isinstance(payload, list) else [])
    rows = []
    for index, prediction in enumerate(predictions):
        raw = prediction.get("probabilities") or prediction.get("probs") or {}
        scale = 100.0 if raw and max(raw.values()) > 1.0001 else 1.0
        probs = {label: raw.get(label, 0) / scale for label in LABELS}
        label = (prediction.get("sentiment") or prediction.get("label") or max(probs, key=probs.get)).lower()
        confidence = prediction.get("confidence")
        confidence = _as_fraction(confidence) if confidence is not None else probs.get(label, 0.0)
        rows.append(
            {
                "aspect": prediction.get("aspect") or (aspects[index] if index < len(aspects) else ""),
                "sentiment": label,
                "confidence": float(confidence or 0.0),
                "p_neg": probs["negative"],
                "p_neu": probs["neutral"],
                "p_pos": probs["positive"],
                "score": probs["positive"] - probs["negative"],
            }
        )
    return rows


def _predict_one(base, text, aspects, session, retries=2, timeout=120):
    error = None
    url = f"{base.rstrip('/')}/predict"
    for attempt in range(retries + 1):
        try:
            response = session.post(url, json={"title": text, "aspects": aspects}, timeout=timeout)
            response.raise_for_status()
            return normalize(response.json(), aspects)
        except Exception as exc:  # noqa: BLE001
            error = exc
            time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(str(error))


def _analyze_parallel(base, rows, workers, progress):
    records, failed, last_error, done = [], 0, "", 0
    with requests.Session() as session, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_predict_one, base, row["text"], row["aspects"], session): row for row in rows
        }
        for future in as_completed(futures):
            row = futures[future]
            try:
                for prediction in future.result():
                    records.append({"comment_id": row["comment_id"], **prediction})
            except Exception as exc:  # noqa: BLE001
                failed += 1
                last_error = str(exc)
            done += 1
            if progress:
                progress(done / len(rows))
    return records, failed, last_error


def analyze_all(base, rows, batch_size=16, workers=4, progress=None, timeout=180):
    """Score rows of {comment_id, text, aspects}.

    Uses /predict/batch. If that route is missing, falls back to parallel /predict calls.
    Returns (records, n_failed, last_error).
    """
    if not rows:
        return [], 0, ""

    batch_size = max(1, int(batch_size))
    url = f"{base.rstrip('/')}/predict/batch"
    records, failed, last_error = [], 0, ""
    chunks = [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]

    with requests.Session() as session:
        for index, chunk in enumerate(chunks):
            payload = {
                "items": [
                    {"id": row["comment_id"], "text": row["text"], "aspects": row["aspects"]}
                    for row in chunk
                ],
                "batch_size": min(16, batch_size),
            }
            try:
                response = session.post(url, json=payload, timeout=timeout)
                if response.status_code == 404:
                    return _analyze_parallel(base, rows, workers, progress)
                response.raise_for_status()
                body = response.json()
                by_id = {item.get("id"): item for item in body.get("results", [])}
                for row in chunk:
                    item = by_id.get(row["comment_id"])
                    if not item:
                        failed += 1
                        last_error = "API response was missing a comment id."
                        continue
                    for prediction in normalize(item, row["aspects"]):
                        records.append({"comment_id": row["comment_id"], **prediction})
            except Exception as exc:  # noqa: BLE001
                failed += len(chunk)
                last_error = str(exc)
            if progress:
                progress((index + 1) / len(chunks))
    return records, failed, last_error
