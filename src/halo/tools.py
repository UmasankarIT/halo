"""Shared tools used by both the Groq voice session and the LangGraph chat agent."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from langchain_core.tools import tool

from .db import Database
from .fetchers import fetch_url_text
from .schemas import MODALITIES, ModelRelease

_db: Database | None = None
_scan_controller: ScanController | None = None


class ScanController:
    """Lets tools (or the UI) wake the background scout loop for an immediate scan."""

    def __init__(self) -> None:
        self._event = asyncio.Event()
        self._pending = False

    def request_scan(self) -> None:
        self._pending = True
        self._event.set()

    async def wait_for_scan(self, timeout: float) -> bool:
        """Sleep for ``timeout`` seconds. Returns True if a scan was requested."""
        if self._pending:
            self._pending = False
            self._event.clear()
            return True
        self._event.clear()
        try:
            await asyncio.wait_for(self._event.wait(), timeout=timeout)
        except TimeoutError:
            return False
        self._event.clear()
        self._pending = False
        return True


def configure(db: Database, scan_controller: ScanController) -> None:
    global _db, _scan_controller
    _db = db
    _scan_controller = scan_controller


def get_database() -> Database | None:
    return _db


def get_scan_controller() -> ScanController | None:
    return _scan_controller


def _require_db() -> Database:
    if _db is None:
        raise RuntimeError("Database is not configured yet")
    return _db


def _json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str)


def _release_payload(release: ModelRelease, include_details: bool = True) -> dict[str, Any]:
    data: dict[str, Any] = {
        "release_id": release.id,
        "provider": release.provider,
        "model_name": release.model_name,
        "modality": release.modality,
        "urgency_score": release.urgency_score,
        "summary": release.summary,
        "detected_at": release.detected_at,
        "source_url": release.source_url,
    }
    if include_details:
        data["key_specs"] = release.key_specs
        data["source_name"] = release.source_name
        data["published_at"] = release.published_at
    return data


@tool
async def search_saved_releases(
    query: str = "",
    modality: str = "",
    provider: str = "",
    limit: int = 8,
) -> str:
    """Search the local database of detected AI model launches.

    Use this to find new models by keyword, provider (Google, Ollama, NVIDIA, Hugging Face,
    OpenAI, Anthropic, ...) or modality. Valid modalities: llm, vision, speech, embedding,
    multimodal, other. Returns JSON with matching releases (id, provider, model, summary,
    urgency, specs, source URL).
    """
    db = _require_db()
    modality = modality.strip().lower()
    if modality and modality not in MODALITIES:
        modality = ""
    try:
        limit_int = max(1, min(int(limit), 20))
    except (TypeError, ValueError):
        limit_int = 8
    releases = await db.search_releases(
        query=query or "",
        modality=modality,
        provider=provider or "",
        limit=limit_int,
    )
    return _json(
        {
            "count": len(releases),
            "releases": [_release_payload(r, include_details=False) for r in releases],
        }
    )


@tool
async def get_release_details(release_id: int) -> str:
    """Fetch full details for one release using its numeric release_id.

    Use this after `search_saved_releases` when the user asks deeper questions about a
    specific launch (benchmarks, sizes, source link, key specs).
    """
    db = _require_db()
    try:
        release_id_int = int(release_id)
    except (TypeError, ValueError):
        return _json({"error": "release_id must be an integer"})
    release = await db.get_release(release_id_int)
    if release is None:
        return _json({"error": f"No release found with id {release_id_int}"})
    return _json(_release_payload(release, include_details=True))


@tool
async def fetch_live_url_content(url: str) -> str:
    """Fetch the readable content of a public URL (article, blog post, model card, ...).

    Use this when the user wants details from a source link that are not stored locally.
    """
    try:
        text = await fetch_url_text(url)
    except Exception as exc:  # noqa: BLE001 - returned to the model
        return _json({"error": f"Could not fetch URL: {type(exc).__name__}: {exc}"})
    return _json({"url": url, "content": text})


@tool
async def trigger_manual_scan() -> str:
    """Request an immediate scan of all official AI model feeds.

    Use this when the user asks you to check for new releases right now. The scan runs in
    the background (takes a little while) and the orb will alert on anything new.
    """
    if _scan_controller is None:
        return _json({"error": "Scan controller is not available"})
    _scan_controller.request_scan()
    return _json({"status": "scan_requested", "message": "A fresh scan of all sources was queued."})


TOOLS = [
    search_saved_releases,
    get_release_details,
    fetch_live_url_content,
    trigger_manual_scan,
]

TOOL_MAP = {tool_obj.name: tool_obj for tool_obj in TOOLS}


async def run_tool(name: str, args: dict[str, Any] | None) -> str:
    """Invoke a tool by name, returning a JSON string (used by the Live API handler)."""
    tool_obj = TOOL_MAP.get(name)
    if tool_obj is None:
        return _json({"error": f"Unknown tool: {name}"})
    try:
        result = await tool_obj.ainvoke(args or {})
    except Exception as exc:  # noqa: BLE001 - returned to the model
        return _json({"error": f"{type(exc).__name__}: {exc}"})
    if isinstance(result, str):
        return result
    return _json(result)
