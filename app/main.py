import asyncio
import io
import json
import os
import threading
import wave
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

# ---------------------------------------------------------------------------
# Database: PostgreSQL in production (DATABASE_URL), SQLite fallback for local runs
# ---------------------------------------------------------------------------
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./transcripts.db")
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
    pool_pre_ping=True,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False)
Base = declarative_base()


class Transcription(Base):
    __tablename__ = "transcriptions"
    id = Column(Integer, primary_key=True, index=True)
    text = Column(Text, nullable=False)
    language = Column(String(16), default="auto")
    duration_sec = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


Base.metadata.create_all(engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class TranscriptionIn(BaseModel):
    text: str
    language: Optional[str] = "auto"


class TranscriptionOut(BaseModel):
    id: int
    text: str
    language: Optional[str]
    duration_sec: Optional[float]
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


def save_transcript(text: str, language: str, seconds: float) -> int:
    db = SessionLocal()
    try:
        item = Transcription(text=text, language=(language or "auto")[:16], duration_sec=seconds)
        db.add(item)
        db.commit()
        db.refresh(item)
        return item.id
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Speech-to-text
#  - Default: faster-whisper (open-source Whisper, self-hosted on CPU)
#  - If GROQ_API_KEY is set: hosted Whisper large-v3-turbo (much more accurate/faster)
# ---------------------------------------------------------------------------
SR = 16000
PROMPT = ""  # keep empty: a biased prompt makes Whisper hallucinate words like "Namaste"
GROQ_KEY = os.getenv("GROQ_API_KEY")
_model = None
_lock = threading.Lock()


def get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel

        _model = WhisperModel(os.getenv("WHISPER_MODEL", "small"), device="cpu", compute_type="int8")
    return _model


def transcribe_local(audio: np.ndarray, language: Optional[str]):
    with _lock:  # one CPU inference at a time
        segments, info = get_model().transcribe(
            audio,
            language=language,
            task="transcribe",
            beam_size=1,
            vad_filter=True,
            initial_prompt=PROMPT or None,
            condition_on_previous_text=False,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
    return text, info.language


def transcribe_groq(audio: np.ndarray, language: Optional[str]):
    import requests

    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    buf.seek(0)
    data = {"model": "whisper-large-v3-turbo", "response_format": "verbose_json"}
    if language:
        data["language"] = language
    r = requests.post(
        "https://api.groq.com/openai/v1/audio/transcriptions",
        headers={"Authorization": f"Bearer {GROQ_KEY}"},
        files={"file": ("audio.wav", buf, "audio/wav")},
        data=data,
        timeout=30,
    )
    r.raise_for_status()
    j = r.json()
    return j.get("text", "").strip(), j.get("language", language or "auto")


def transcribe(audio: np.ndarray, language: Optional[str]):
    if GROQ_KEY:
        try:
            return transcribe_groq(audio, language)
        except Exception as e:  # network/rate-limit -> fall back to local model
            print("groq failed, falling back to local:", repr(e))
    return transcribe_local(audio, language)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(title="Speech to Text")
STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.on_event("startup")
def warm_model():
    # Start downloading/loading the local model early so the first recording isn't slow.
    if not GROQ_KEY:
        threading.Thread(target=get_model, daemon=True).start()


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"ok": True, "engine": "groq-whisper-large-v3-turbo" if GROQ_KEY else "faster-whisper-local"}


# ---------------------------- CRUD ----------------------------
@app.get("/api/transcriptions", response_model=list[TranscriptionOut])
def list_items(q: str = "", db: Session = Depends(get_db)):
    query = db.query(Transcription)
    if q:
        query = query.filter(Transcription.text.ilike(f"%{q}%"))
    return query.order_by(Transcription.id.desc()).limit(500).all()


@app.post("/api/transcriptions", response_model=TranscriptionOut, status_code=201)
def create_item(body: TranscriptionIn, db: Session = Depends(get_db)):
    item = Transcription(text=body.text, language=body.language)
    db.add(item)
    db.commit()
    db.refresh(item)
    return item


@app.get("/api/transcriptions/{item_id}", response_model=TranscriptionOut)
def get_item(item_id: int, db: Session = Depends(get_db)):
    item = db.get(Transcription, item_id)
    if not item:
        raise HTTPException(404, "Not found")
    return item


@app.put("/api/transcriptions/{item_id}", response_model=TranscriptionOut)
def update_item(item_id: int, body: TranscriptionIn, db: Session = Depends(get_db)):
    item = db.get(Transcription, item_id)
    if not item:
        raise HTTPException(404, "Not found")
    item.text = body.text
    if body.language:
        item.language = body.language
    db.commit()
    db.refresh(item)
    return item


@app.delete("/api/transcriptions/{item_id}", status_code=204)
def delete_item(item_id: int, db: Session = Depends(get_db)):
    item = db.get(Transcription, item_id)
    if not item:
        raise HTTPException(404, "Not found")
    db.delete(item)
    db.commit()


# ---------------------------- Real-time WebSocket ----------------------------
# Client streams 16 kHz mono Int16 PCM. Every ~3 s the server transcribes the current buffer
# in a background task (skipping a round if the previous one is still running, so audio never
# queues up) and sends partial text. On {"type":"stop"} it does one last pass, saves, replies.
@app.websocket("/ws/transcribe")
async def ws_transcribe(ws: WebSocket, lang: str = "auto"):
    await ws.accept()
    language = None if lang == "auto" else lang
    st = {"committed": [], "text": "", "lang": lang}
    buf = np.zeros(0, dtype=np.float32)
    since_last = total = 0
    task: Optional[asyncio.Task] = None
    saved = False

    def current() -> str:
        return " ".join(t for t in st["committed"] + [st["text"]] if t).strip()

    async def run(snapshot: np.ndarray, commit: bool):
        try:
            text, det = await asyncio.to_thread(transcribe, snapshot, language)
            st["lang"] = det
            if commit:
                st["committed"].append(text)
                st["text"] = ""
            else:
                st["text"] = text
            await ws.send_json({"type": "partial", "text": current()})
        except Exception as e:
            print("transcribe error:", repr(e))

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes"):
                chunk = np.frombuffer(msg["bytes"], dtype=np.int16).astype(np.float32) / 32768.0
                buf = np.concatenate([buf, chunk])
                since_last += len(chunk)
                total += len(chunk)
                if since_last >= SR * 3 and (task is None or task.done()):
                    since_last = 0
                    commit = len(buf) > SR * 20  # keep the window short
                    task = asyncio.create_task(run(buf.copy(), commit))
                    if commit:
                        buf = np.zeros(0, dtype=np.float32)
            elif msg.get("text") and json.loads(msg["text"]).get("type") == "stop":
                if task and not task.done():
                    await task
                if len(buf) > SR * 0.5:
                    text, det = await asyncio.to_thread(transcribe, buf, language)
                    st["committed"].append(text)
                    st["text"] = ""
                    st["lang"] = det
                final = current()
                saved_id = None
                if final:
                    saved_id = await asyncio.to_thread(save_transcript, final, st["lang"], round(total / SR, 1))
                    saved = True
                await ws.send_json({"type": "final", "text": final, "id": saved_id})
                break
    except Exception as e:
        print("ws error:", repr(e))
    finally:
        # connection dropped before "stop": still keep what we heard
        if not saved and current():
            save_transcript(current(), st["lang"], round(total / SR, 1))