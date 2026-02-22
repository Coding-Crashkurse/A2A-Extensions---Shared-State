"""Async client for the Shared History Store API."""

from __future__ import annotations

import httpx

HISTORY_API_BASE = "http://localhost:8010"


class HistoryClient:
    def __init__(self, base_url: str = HISTORY_API_BASE):
        self._base = base_url.rstrip("/")
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(10.0))

    async def __aenter__(self) -> HistoryClient:
        return self

    async def __aexit__(self, *exc):
        await self._http.aclose()

    async def get(self, chat_id: str, *, last: int | None = None) -> list[dict]:
        """Fetch history. Returns list of {role, agent_name, content, timestamp}."""
        params = {}
        if last is not None:
            params["last"] = last
        r = await self._http.get(f"{self._base}/history/{chat_id}", params=params)
        r.raise_for_status()
        return r.json()

    async def append(
        self,
        chat_id: str,
        *,
        role: str,
        content: str,
        agent_name: str | None = None,
    ) -> dict:
        """Append a message. Returns {chat_id, total_messages}."""
        body = {"role": role, "content": content}
        if agent_name:
            body["agent_name"] = agent_name
        r = await self._http.post(f"{self._base}/history/{chat_id}", json=body)
        r.raise_for_status()
        return r.json()

    async def clear(self, chat_id: str) -> dict:
        r = await self._http.delete(f"{self._base}/history/{chat_id}")
        r.raise_for_status()
        return r.json()

    def format_for_llm(self, messages: list[dict]) -> str:
        """Turn stored messages into a text block for the LLM context."""
        if not messages:
            return "(no prior conversation)"
        lines = []
        for m in messages:
            prefix = "User" if m["role"] == "user" else f"Agent({m.get('agent_name', '?')})"
            lines.append(f"[{prefix}]: {m['content']}")
        return "\n".join(lines)
