# Speech to Text — real-time multilingual transcription (Hindi + English)

FastAPI + PostgreSQL + **faster-whisper** (open-source Whisper, self-hosted, CPU/int8).

## Features
- Live mic transcription over WebSocket (16 kHz PCM streamed from the browser via AudioWorklet); partial text updates every ~2 s
- Auto language detection, handles Hindi/English code-mixing; can pin a language from the UI
- Transcripts saved to PostgreSQL (SQLite fallback for quick local runs)
- Dashboard with full CRUD + search: create manually, edit inline, delete, list history
- REST API: `GET/POST /api/transcriptions`, `GET/PUT/DELETE /api/transcriptions/{id}`; WebSocket: `/ws/transcribe?lang=auto|hi|en|...`

## Run locally
```bash
docker compose up --build        # Postgres + app → http://localhost:8000
# or without Docker (SQLite):
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Mic access needs `localhost` or HTTPS. Use Chrome/Edge for best results.

## Deploy (any container host: Render, Railway, Fly.io, AWS/GCP VM)
1. Push this repo to GitHub.
2. Create a managed PostgreSQL and set `DATABASE_URL`.
3. Deploy the Dockerfile as a web service (≥2 GB RAM for `small`; set `WHISPER_MODEL=base` for tiny instances). HTTPS is provided by the host, which the mic requires.

## Architecture notes / trade-offs
- Whisper is not natively streaming, so the server re-transcribes a rolling buffer (committed every 20 s) — simple and good enough for a demo. Production upgrade: whisper-streaming / VAD-based segmentation.
- Hindi is output in Devanagari; Roman "Hinglish" output can be nudged via `PROMPT` in `app/main.py`.
- Model inference is serialized with a lock; scale by adding workers/GPU.
