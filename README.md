# Speech to Text: real-time multilingual transcription (Hindi + English)

**Live demo:** https://speech-to-text-h17q.onrender.com
*(Hosted on Render's free tier, so the first load can take up to a minute while it wakes up. Use Chrome or Edge and allow microphone access.)*

Speak a sentence mixing Hindi and English and watch it transcribe live. Transcripts are stored in PostgreSQL and managed from a dashboard with full CRUD.

## Features
- Live mic transcription over WebSocket: 16 kHz PCM streamed from the browser via AudioWorklet, partial text updates every ~3 s
- Hindi/English code-mixing support, with a language selector (Auto / Hindi / English / Kannada / Tamil / Telugu)
- Transcripts saved to PostgreSQL (SQLite fallback for local runs)
- Dashboard: add manually, edit inline, delete, search, and view history
- REST API: `GET/POST /api/transcriptions`, `GET/PUT/DELETE /api/transcriptions/{id}`
- WebSocket: `/ws/transcribe?lang=auto|hi|en|...`
- Health check: `/api/health` shows which speech engine is active

## Tech stack
FastAPI, SQLAlchemy, PostgreSQL, Whisper (faster-whisper locally, or hosted Whisper large-v3-turbo via Groq), vanilla JS + AudioWorklet, Docker, Render.

## Speech engines
- **Default:** faster-whisper (open-source Whisper `small`, CPU, int8). No API key needed.
- **Optional:** set `GROQ_API_KEY` to use hosted open-source Whisper large-v3-turbo, which is faster and noticeably more accurate for Hindi/English mixes. If the API call fails, the app falls back to the local model.

Environment variables: `DATABASE_URL`, `GROQ_API_KEY` (optional), `WHISPER_MODEL` (`tiny`/`base`/`small`).

## Run locally
```bash
# With Docker (Postgres + app) -> http://localhost:8000
docker compose up --build

# Without Docker (SQLite)
pip install -r requirements.txt
uvicorn app.main:app
```
Microphone access needs `localhost` or HTTPS.

## Deploy
Deployed as a Docker web service on Render with a managed PostgreSQL database. Set `DATABASE_URL` and `GROQ_API_KEY` as environment variables.

## Design notes and trade-offs
- Whisper isn't natively streaming, so the server transcribes a rolling audio buffer every ~3 s and commits it after 20 s.
- Transcription runs in a background task and skips a round if the previous one is still running, so audio never queues up and saving on Stop stays fast.
- A local model on a small CPU is slow and weaker on Hinglish, so a hosted large-v3 option was added.
- Next steps: VAD-based segmentation, true streaming ASR, auth and per-user history, Roman-script Hinglish output.