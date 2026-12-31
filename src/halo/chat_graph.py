"""Streaming LangGraph chat agent with persistent SQLite conversation memory."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import AIMessageChunk, BaseMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from .config import Settings
from .db import Database
from .schemas import ChatState
from .tools import TOOLS

logger = logging.getLogger(__name__)

DEFAULT_THREAD = "general"


class ChatUnavailableError(RuntimeError):
    """Raised when the chat model cannot run (missing API key or failed init)."""


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") in {"text", "text_delta"}:
                    parts.append(str(block.get("text") or block.get("text_delta") or ""))
                elif "text" in block:
                    parts.append(str(block.get("text") or ""))
            else:
                text = getattr(block, "text", None)
                if text:
                    parts.append(str(text))
        return "".join(parts)
    return ""


_SYSTEM_PROMPT = """You are Scout, the assistant living inside a floating desktop orb.
The orb continuously monitors official feeds and hubs for new AI model launches from
Google/Gemini, Ollama, NVIDIA, Hugging Face, OpenAI, Anthropic and similar labs.

Guidelines:
- Use your tools for every factual claim about detected releases. Never invent a release.
- Start with `search_saved_releases` (optionally filter by modality/provider); use
  `get_release_details` for deeper specs. Use `fetch_live_url_content` for source links.
- If the user asks you to check for new launches right now, call `trigger_manual_scan`.
- When the user asks for comparisons, compare only the fields you actually have.
- Be concise and conversational. Use short paragraphs or bullet lists.
- The local database is the source of truth for "what launched".

Today is {today} (UTC)."""


class ChatEngine:
    def __init__(self, settings: Settings, db: Database) -> None:
        self.settings = settings
        self.db = db
        self._graph = None
        self._cm = None
        self._saver: AsyncSqliteSaver | None = None

    @property
    def available(self) -> bool:
        return self.settings.has_groq_key

    async def start(self) -> None:
        if not self.available:
            logger.warning("Chat engine disabled: no GROQ_API_KEY configured")
            return
        self.settings.ensure_dirs()
        self._cm = AsyncSqliteSaver.from_conn_string(str(self.settings.chat_db_path))
        self._saver = await self._cm.__aenter__()
        self._graph = self._build_graph(self._saver)
        logger.info("Chat engine ready with checkpointer at %s", self.settings.chat_db_path)

    def _build_graph(self, checkpointer: AsyncSqliteSaver):
        model = ChatGroq(
            model=self.settings.chat_model,
            temperature=0.4,
            api_key=self.settings.get_groq_api_key(),
            max_retries=2,
        ).bind_tools(TOOLS)

        async def assistant(state: ChatState) -> dict[str, Any]:
            messages = list(state.get("messages") or [])
            system_text = _SYSTEM_PROMPT.format(today=datetime.now(UTC).strftime("%Y-%m-%d"))
            focus = (state.get("focus") or "").strip()
            if focus:
                system_text += (
                    "\n\nCURRENT FOCUS RELEASE (user selected it from the orb):\n" + focus
                )
            history: list[BaseMessage] = [m for m in messages if isinstance(m, BaseMessage)]
            response = await model.ainvoke([SystemMessage(content=system_text), *history[-30:]])
            return {"messages": [response]}

        builder = StateGraph(ChatState)
        builder.add_node("assistant", assistant)
        builder.add_node("tools", ToolNode(TOOLS))
        builder.set_entry_point("assistant")
        builder.add_conditional_edges(
            "assistant",
            tools_condition,
            {"tools": "tools", END: END},
        )
        builder.add_edge("tools", "assistant")
        return builder.compile(checkpointer=checkpointer)

    async def stream(
        self,
        text: str,
        thread_id: str = DEFAULT_THREAD,
        focus: str = "",
    ) -> AsyncIterator[str]:
        """Stream assistant text tokens for a user message."""
        if self._graph is None:
            raise ChatUnavailableError(
                "Text chat needs GROQ_API_KEY. Add it to .env and restart the orb."
            )
        config = {"configurable": {"thread_id": thread_id or DEFAULT_THREAD}}
        async for chunk, metadata in self._graph.astream(
            {"messages": [("user", text)], "focus": focus},
            config,
            stream_mode="messages",
        ):
            if metadata.get("langgraph_node") not in (None, "assistant"):
                continue
            if not isinstance(chunk, AIMessageChunk):
                continue
            piece = _extract_text(chunk.content)
            if piece:
                yield piece

    async def history(
        self, thread_id: str = DEFAULT_THREAD, limit: int = 20
    ) -> list[tuple[str, str]]:
        """Return recent (role, text) pairs for rehydrating the popover feed."""
        if self._graph is None:
            return []
        config = {"configurable": {"thread_id": thread_id or DEFAULT_THREAD}}
        try:
            snapshot = await self._graph.aget_state(config)
        except Exception:  # noqa: BLE001 - history is a nice-to-have
            return []
        if not snapshot or not snapshot.values:
            return []
        messages = snapshot.values.get("messages") or []
        pairs: list[tuple[str, str]] = []
        for message in messages:
            msg_type = getattr(message, "type", "")
            text = _extract_text(getattr(message, "content", ""))
            if not text:
                continue
            if msg_type == "human":
                pairs.append(("user", text))
            elif msg_type == "ai":
                pairs.append(("assistant", text))
        return pairs[-limit:]

    async def reset_thread(self, thread_id: str = DEFAULT_THREAD) -> None:
        if self._saver is None:
            return
        try:
            await self._saver.adelete_thread(thread_id)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to reset chat thread %s", thread_id)

    async def close(self) -> None:
        self._graph = None
        self._saver = None
        if self._cm is not None:
            try:
                await self._cm.__aexit__(None, None, None)
            except Exception:  # noqa: BLE001
                logger.exception("Failed to close chat checkpoint database")
            self._cm = None
