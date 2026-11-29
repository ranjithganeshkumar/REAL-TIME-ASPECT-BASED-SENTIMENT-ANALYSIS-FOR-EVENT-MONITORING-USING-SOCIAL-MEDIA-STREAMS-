# YouTube comment and live-chat sentiment

The dashboard reads a normal video’s comments or a live stream’s chat, then scores each message with the AT-KAN-DGSR model in `Backend/at_kan_dgsr_full.pt`.

## Run

Terminal 1 — model API:

```powershell
cd Backend
python -m pip install -r requirements.txt
python -m uvicorn Main:app --host 127.0.0.1 --port 8000
```

Terminal 2 — dashboard:

```powershell
cd Frontend
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
copy .env.example .env
streamlit run app.py
```

Set `YOUTUBE_API_KEY` in `Frontend/.env`. Open the Streamlit URL, paste a YouTube video or live URL, and press Analyze.
