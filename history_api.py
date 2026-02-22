"""Shared Chat History Store - FastAPI micro-service."""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

import uvicorn
from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("HistoryAPI")

_store: dict[str, list[dict[str, Any]]] = defaultdict(list)


class HistoryEntry(BaseModel):
    """A single message to append."""

    role: str = Field(..., description="'user' or 'agent'")
    agent_name: str | None = Field(None, description="Which agent produced this entry")
    content: str = Field(..., description="Message text")


class HistoryEntryStored(HistoryEntry):
    """What comes back from the store (with timestamp)."""

    timestamp: str


class AppendResponse(BaseModel):
    chat_id: str
    total_messages: int


app = FastAPI(
    title="A2A Shared History Store",
    version="0.1.0",
    description="Simple in-memory chat history service for A2A agents.",
)


@app.get("/chats", response_model=list[str])
async def list_chats():
    """List all chat_ids."""
    log.info("listing chats  count=%d", len(_store))
    return list(_store.keys())


@app.get("/history/{chat_id}", response_model=list[HistoryEntryStored])
async def get_history(
    chat_id: str,
    last: int | None = Query(None, ge=1, description="Return only the N most recent messages"),
):
    """Return message history for a chat."""
    messages = _store.get(chat_id, [])
    log.info("get history  chat_id=%s  total=%d  last=%s", chat_id, len(messages), last)
    if last is not None:
        messages = messages[-last:]
    return messages


@app.post("/history/{chat_id}", response_model=AppendResponse)
async def append_message(chat_id: str, entry: HistoryEntry):
    """Append a message to a chat."""
    record = {
        **entry.model_dump(),
        "timestamp": datetime.now(UTC).isoformat(),
    }
    _store[chat_id].append(record)
    log.info("chat_id=%s  role=%s  total=%d", chat_id, entry.role, len(_store[chat_id]))
    return AppendResponse(chat_id=chat_id, total_messages=len(_store[chat_id]))


@app.delete("/history/{chat_id}")
async def clear_history(chat_id: str):
    """Clear all messages for a chat."""
    removed = len(_store.pop(chat_id, []))
    log.info("cleared  chat_id=%s  removed=%d", chat_id, removed)
    return {"chat_id": chat_id, "removed": removed}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8010)
