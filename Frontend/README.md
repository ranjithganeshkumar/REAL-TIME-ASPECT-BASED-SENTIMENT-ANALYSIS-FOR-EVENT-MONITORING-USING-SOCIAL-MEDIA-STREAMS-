# YouTube sentiment dashboard

Comments and live chat are scored only by your AT-KAN-DGSR checkpoint (`Backend/at_kan_dgsr_full.pt`).

## Backend

```powershell
cd Backend
python -m pip install -r requirements.txt
python -m uvicorn Main:app --host 127.0.0.1 --port 8000
```

The first start downloads FinBERT (`ProsusAI/finbert`). The server then loads `at_kan_dgsr_full.pt`.

## Dashboard

```powershell
cd Frontend
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
copy .env.example .env
python -m streamlit run app.py
```

Put your YouTube Data API v3 key in `Frontend/.env` as `YOUTUBE_API_KEY`.

In the sidebar, paste a normal video URL or a live-stream URL. **Auto** reads live chat while a stream is live, and comments otherwise. **Watch live chat** keeps scoring new messages with the same model.

## What each part does

| File | Role |
|---|---|
| `app.py` | Dashboard |
| `youtube.py` | Video lookup, comments, live chat |
| `aspects.py` | Cleans text and finds aspect phrases (spaCy). Sentiment is not decided here. |
| `api_client.py` | Sends text to `POST /predict/batch` on the model API |
