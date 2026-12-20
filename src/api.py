"""FastAPI application: chat, admin, widget and health.

Endpoints
---------
POST /chat/{session_id}              process one message, return the agent turn
GET  /chat/{session_id}/history      stored transcript, used by the widget
GET  /admin/tickets                  list escalation tickets, priority-sorted
GET  /admin/conversations/{id}       full transcript for a session
PATCH /admin/tickets/{id}            update ticket state
GET  /widget.js                      serve the embeddable chat widget
GET  /health                         liveness + readiness details
GET  /                               small index page linking the demo and admin

Run: ``uvicorn src.api:app --reload``
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from . import config, db, store
from . import escalation as escalation_mod
from . import telecom_pipeline as pipeline_mod

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create the database schema before serving the first request."""
    db.init_db()
    yield


app = FastAPI(
    title="Чат-бот поддержки ЭР-Телеком",
    version="0.1.0",
    description="AI-агент первой линии поддержки ЭР-Телеком: маршрутизация, поиск по регламентам и регистрация заявок.",
    lifespan=lifespan,
)

_origins = ["*"] if config.CORS_ORIGINS.strip() == "*" else [
    o.strip() for o in config.CORS_ORIGINS.split(",") if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    intent: str
    sentiment: float
    route: str
    escalated: bool
    ticket_id: str | None = None
    priority: str | None = None
    citations: list[dict] = Field(default_factory=list)
    session_state: str


TicketState = Literal["open", "in_progress", "resolved"]


class TicketStateUpdate(BaseModel):
    state: TicketState = Field(..., description="open | in_progress | resolved")


# --------------------------------------------------------------------------- #
# Chat
# --------------------------------------------------------------------------- #

@app.post("/chat/{session_id}", response_model=ChatResponse)
def chat(session_id: str, req: ChatRequest) -> ChatResponse:
    turn = pipeline_mod.process_message(session_id, req.message)
    return ChatResponse(
        session_id=session_id,
        reply=turn.reply,
        intent=turn.intent,
        sentiment=turn.sentiment,
        route=turn.route,
        escalated=turn.escalated,
        ticket_id=turn.ticket["id"] if turn.ticket else None,
        priority=turn.ticket["priority"] if turn.ticket else None,
        citations=turn.citations,
        session_state=turn.session_state,
    )


@app.get("/chat/{session_id}/history")
def chat_history(session_id: str) -> dict:
    """Return the stored transcript so the widget can restore it on reload."""
    if not store.get_session(session_id):
        return {"session_id": session_id, "messages": [], "escalated": False}
    messages = [
        {
            "role": m["role"],
            "content": m["content"],
            "citations": m.get("citations") or [],
        }
        for m in store.get_messages(session_id)
        if m["role"] in ("user", "assistant")
    ]
    return {
        "session_id": session_id,
        "messages": messages,
        "escalated": escalation_mod.session_ticket(session_id) is not None,
    }


# --------------------------------------------------------------------------- #
# Admin
# --------------------------------------------------------------------------- #

@app.get("/admin/tickets")
def admin_tickets(state: TicketState | None = None) -> dict:
    """Список заявок. Некорректный ``state`` даёт 422, а не пустой список."""
    return {"tickets": escalation_mod.list_tickets(state)}


@app.get("/admin/tickets/{ticket_id}")
def admin_ticket(ticket_id: str) -> dict:
    ticket = escalation_mod.get_ticket(ticket_id)
    if not ticket:
        raise HTTPException(status_code=404, detail="ticket not found")
    return ticket


@app.patch("/admin/tickets/{ticket_id}")
def admin_update_ticket(ticket_id: str, update: TicketStateUpdate) -> dict:
    ok = escalation_mod.update_ticket_state(ticket_id, update.state)
    if not ok:
        raise HTTPException(status_code=404, detail="ticket not found")
    ticket = escalation_mod.get_ticket(ticket_id)
    if not ticket:
        raise HTTPException(status_code=404, detail="ticket not found")
    return ticket


@app.get("/admin/conversations/{session_id}")
def admin_conversation(session_id: str) -> dict:
    session = store.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="session not found")
    messages = store.get_messages(session_id)
    return {"session": session, "messages": messages}


# --------------------------------------------------------------------------- #
# Widget
# --------------------------------------------------------------------------- #

@app.get("/widget.js")
def widget_js() -> PlainTextResponse:
    path = config.ROOT / "widget" / "widget.js"
    if not path.exists():
        raise HTTPException(status_code=404, detail="widget.js not found")
    return PlainTextResponse(
        path.read_text(encoding="utf-8"),
        media_type="application/javascript",
    )


# --------------------------------------------------------------------------- #
# Health + index
# --------------------------------------------------------------------------- #

@app.get("/health")
def health() -> JSONResponse:
    index_ready = True  # TF-IDF индекс строится в памяти из knowledge_base.json
    try:
        conn = db.get_conn()
        conn.execute("SELECT 1")
        conn.close()
        db_ok = True
    except Exception:
        db_ok = False
    status = "ok" if db_ok else "degraded"
    return JSONResponse(
        {
            "status": status,
            "product": config.PRODUCT_NAME,
            "api_key_configured": bool(config.OPENROUTER_API_KEY),
            "dialogue_mode": "contextual_llm" if config.OPENROUTER_API_KEY else "legacy_rules",
            "knowledge_base_documents": len(pipeline_mod.get_agent().docs),
            "database_ok": db_ok,
            "model": config.OPENROUTER_MODEL,
        }
    )


@app.get("/demo", response_class=HTMLResponse)
def demo_page() -> str:
    path = config.ROOT / "widget" / "demo.html"
    return path.read_text(encoding="utf-8")


@app.get("/admin-ui", response_class=HTMLResponse)
def admin_page() -> str:
    path = config.ROOT / "admin" / "admin.html"
    return path.read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """<!doctype html><html lang='ru'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>ЭР-Телеком — поддержка</title><style>body{font-family:system-ui;max-width:760px;margin:60px auto;padding:0 20px;color:#172033}a{display:inline-block;margin:8px 12px 8px 0;padding:12px 18px;background:#155eef;color:white;text-decoration:none;border-radius:10px}</style></head><body><h1>AI-помощник ЭР-Телеком</h1><p>Демонстрационный чат-бот первой линии технической поддержки.</p><a href='/demo'>Открыть чат</a><a href='/admin-ui'>Панель заявок</a><a href='/docs'>API</a><a href='/health'>Состояние сервиса</a></body></html>"""
