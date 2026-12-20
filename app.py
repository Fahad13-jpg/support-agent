"""Web app. Run: python -m uvicorn app:app"""
import hmac
import logging
import os
import re
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agent.gemini import DailyLimitReached, GeminiUnavailable
from agent.service import SupportService
from agent.store import Store

ROOT = Path(__file__).parent
PER_VISITOR = 10  # messages per minute, so one visitor cannot use up the free quota
log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = SupportService(Store(ROOT / "data" / "support.db"))
    yield


app = FastAPI(title="Support Agent", lifespan=lifespan)
recent: dict[str, deque] = defaultdict(deque)
lock = Lock()


class Message(BaseModel):
    tenant: str
    text: str = Field(min_length=1, max_length=1000)
    conversation: str | None = None


def limit(visitor: str) -> None:
    now = time.monotonic()
    with lock:
        times = recent[visitor]
        while times and now - times[0] > 60:
            times.popleft()
        if len(times) >= PER_VISITOR:
            raise HTTPException(429, "Too many messages. Please wait a minute.")
        times.append(now)


def known_tenant(request: Request, tenant: str) -> SupportService:
    service = request.app.state.service
    if tenant not in service.tenants:
        raise HTTPException(404, "Unknown business.")
    return service


@app.get("/")
def chat_page() -> FileResponse:
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/admin")
def admin_page() -> FileResponse:
    return FileResponse(ROOT / "web" / "admin.html")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/tenants")
def tenants(request: Request) -> list[dict]:
    return [
        {key: tenant[key] for key in ("id", "name", "greeting", "examples")}
        for tenant in request.app.state.service.tenants.values()
    ]


@app.post("/api/chat")
def chat(body: Message, request: Request) -> dict:
    service = known_tenant(request, body.tenant)
    # The id is the only key to a conversation's history, so it must be long and random.
    conversation = body.conversation or uuid.uuid4().hex
    if not re.fullmatch(r"[0-9a-f]{32}", conversation):
        raise HTTPException(422, "Invalid conversation.")
    limit(request.client.host if request.client else "unknown")
    try:
        reply = service.answer(body.tenant, conversation, body.text)
    except DailyLimitReached:
        raise HTTPException(503, "The free daily limit of this demo is used up. Please try again tomorrow.")
    except GeminiUnavailable as error:
        log.error("%s", error)
        raise HTTPException(502, "The AI service did not respond. Please try again.")
    return {
        "conversation": conversation,
        "answer": reply.text,
        "tools": reply.tools,
        "sources": reply.sources,
        "ticket": reply.ticket,
        "seconds": reply.seconds,
    }


@app.get("/api/admin/{tenant}")
def admin(tenant: str, request: Request, authorization: str = Header(default="")) -> dict:
    expected = os.getenv("ADMIN_TOKEN", "")
    if not expected or not hmac.compare_digest(authorization.encode(), f"Bearer {expected}".encode()):
        raise HTTPException(401, "Wrong or missing admin password.")
    return known_tenant(request, tenant).store.overview(tenant)
