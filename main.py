import os
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
if not api_key:
    raise RuntimeError(f"GEMINI_API_KEY missing or empty in {env_path}")

client = genai.Client(api_key=api_key)
DB_PATH = Path(__file__).resolve().parent / "front_desk.db"

app = FastAPI(title="24/7 SMS Front Desk & Rebooking Assistant")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class SmsRequest(BaseModel):
    sender_phone: str
    sender_name: Optional[str] = "Guest"
    message: str
    shop_name: str = "Bushwick Glow Spa"
    booking_url: str = "https://cal.example.com/bushwick-glow"
    services_summary: str = (
        "60-min Deep Tissue Massage ($115), Signature Glow Facial ($95), "
        "Gel Manicure ($55), Brow Lamination ($75). Open Tue-Sun 9am-8pm. "
        "24-hour cancellation notice required."
    )


class TriageResult(BaseModel):
    intent: str = Field(description="One of: booking, pricing_faq, reschedule_cancel, other")
    matched_service: Optional[str] = Field(default="", description="Service name if mentioned")
    urgency: str = Field(description="One of: low, medium, high")
    reply_text: str = Field(description="Concise SMS reply under 320 characters with booking link when relevant")
    needs_owner_followup: bool = Field(default=False)


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS inquiries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sender_phone TEXT NOT NULL,
            sender_name TEXT,
            message TEXT NOT NULL,
            intent TEXT NOT NULL,
            matched_service TEXT,
            reply_text TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS client_visits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            client_name TEXT NOT NULL,
            phone TEXT NOT NULL,
            last_service TEXT NOT NULL,
            last_visit_date TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


init_db()


@app.get("/")
def serve_ui():
    return FileResponse(Path(__file__).resolve().parent / "index.html")


@app.post("/api/seed-clients")
def seed_clients():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM client_visits")
    today = datetime.utcnow().date()
    sample_visits = [
        ("Maya Lin", "+1-718-555-0142", "Signature Glow Facial", (today - timedelta(days=34)).isoformat()),
        ("Devon Brooks", "+1-917-555-0188", "60-min Deep Tissue Massage", (today - timedelta(days=31)).isoformat()),
        ("Camila Ortiz", "+1-347-555-0193", "Gel Manicure", (today - timedelta(days=12)).isoformat()),
    ]
    conn.executemany(
        "INSERT INTO client_visits (client_name, phone, last_service, last_visit_date) VALUES (?, ?, ?, ?)",
        sample_visits,
    )
    conn.commit()
    conn.close()
    return {"status": "ok", "seeded": len(sample_visits)}


@app.get("/api/rebooking-due")
def rebooking_due(days_threshold: int = 30):
    cutoff = (datetime.utcnow().date() - timedelta(days=days_threshold)).isoformat()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT client_name, phone, last_service, last_visit_date FROM client_visits WHERE last_visit_date <= ? ORDER BY last_visit_date ASC",
        (cutoff,),
    ).fetchall()
    conn.close()
    due = []
    for r in rows:
        due.append(
            {
                **dict(r),
                "nudge_sms": f"Hi {r['client_name'].split()[0]}, it's been about a month since your {r['last_service']}. Ready to book your next visit? Reply to grab a spot.",
            }
        )
    return {"due_count": len(due), "clients": due}


@app.post("/api/triage-sms")
def triage_sms(req: SmsRequest):
    prompt = (
        f"You are the SMS front desk assistant for '{req.shop_name}'.\n"
        f"Shop info & services: {req.services_summary}\n"
        f"Booking link: {req.booking_url}\n"
        f"Incoming text from {req.sender_name}: \"{req.message}\"\n"
        "Classify the inquiry and write a helpful, friendly SMS reply under 320 characters. "
        "Include the booking link if they want to book or ask about availability."
    )

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=TriageResult,
                temperature=0.2,
            ),
        )
        result: TriageResult = response.parsed
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"SMS triage failed: {str(e)}")

    now = datetime.utcnow().isoformat()
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        INSERT INTO inquiries (sender_phone, sender_name, message, intent, matched_service, reply_text, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            req.sender_phone,
            req.sender_name,
            req.message,
            result.intent,
            result.matched_service or "",
            result.reply_text,
            now,
        ),
    )
    conn.commit()
    conn.close()

    return {
        "intent": result.intent,
        "matched_service": result.matched_service,
        "urgency": result.urgency,
        "reply_text": result.reply_text,
        "needs_owner_followup": result.needs_owner_followup,
    }


@app.get("/api/inquiries")
def list_inquiries():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT sender_name, sender_phone, message, intent, matched_service, reply_text, created_at FROM inquiries ORDER BY id DESC LIMIT 30"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]
