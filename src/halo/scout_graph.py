"""Background LangGraph scout that watches official feeds for new AI model launches."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
from collections.abc import Callable
from typing import Any

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph

from .config import Settings
from .db import Database
from .fetchers import fetch_all
from .schemas import (
    Modality,
    ModelRelease,
    RawItem,
    ReleaseBatch,
    ReleaseClassification,
    ScoutState,
    build_release,
)
from .tools import ScanController

logger = logging.getLogger(__name__)

WakeupCallback = Callable[[list[ModelRelease]], Any]
StatusCallback = Callable[[str], None]
ResultCallback = Callable[[list[ModelRelease]], None]

_LAUNCH_WORDS = (
    "introduc",
    "launch",
    "announc",
    "release",
    "unveil",
    "now available",
    "generally available",
    "open-weight",
    "open weights",
    "new model",
    "debut",
    "ships",
)
_MODEL_WORDS = (
    "model",
    "llm",
    "checkpoint",
    "weights",
    "diffusion",
    "vision",
    "audio",
    "speech",
    "embedding",
    "gemma",
    "gemini",
    "llama",
    "qwen",
    "gpt",
    "claude",
    "nemotron",
    "whisper",
    "mistral",
    "mixtral",
    "flux",
    "sdxl",
    "omni",
    "phi-",
    "deepseek",
)
_NEGATIVE_WORDS = (
    "tutorial",
    "how to",
    "guide",
    "webinar",
    "podcast",
    "pricing",
    "policy",
    "careers",
    "hiring",
    "partnership",
    "partner",
    "acquire",
    "case study",
    "customer story",
    "instructions",
    "tuning",
    "throughput",
    "benchmark",
    "sdk",
    "api reference",
)
_MODALITY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("embedding", ("embedding", "embeddings", "retrieval", "vector")),
    ("speech", ("speech", "voice", "audio", "tts", "asr", "transcription", "whisper", "live api")),
    ("vision", ("vision", "image understanding", "visual", "vlm", "ocr", "image generation")),
    ("multimodal", ("multimodal", "multi-modal", "omni", "any-to-any", "native audio")),
)
_KNOWN_LABS = (
    "google",
    "deepmind",
    "openai",
    "anthropic",
    "meta",
    "microsoft",
    "nvidia",
    "alibaba",
    "qwen",
    "mistral",
    "deepseek",
    "hugging face",
    "ollama",
    "xai",
    "cohere",
    "stability",
)
_HF_STRONG_ORGS = {
    "google",
    "google-deepmind",
    "openai",
    "anthropic",
    "meta-llama",
    "microsoft",
    "nvidia",
    "qwen",
    "mistralai",
    "deepseek-ai",
    "huggingface",
    "black-forest-labs",
    "stabilityai",
    "ibm-granite",
    "allenai",
}
_SPEC_RE = re.compile(
    r"(\d+(?:\.\d+)?\s?(?:[BMK])\b(?:\s?(?:parameters|params))?"
    r"|\d+(?:\.\d+)?\s?(?:k|m)\s?(?:token|context)\w*"
    r"|\d+[- ]?bit\b)",
    re.IGNORECASE,
)


def _detect_modality(text: str) -> Modality:
    lowered = text.lower()
    for modality, needles in _MODALITY_RULES:
        if any(needle in lowered for needle in needles):
            return modality  # type: ignore[return-value]
    return "llm"


def _guess_model_name(item: RawItem) -> str:
    if item.kind == "huggingface":
        model_id = str(item.extra.get("model_id") or "")
        if model_id:
            return model_id
    title = re.sub(
        r"^(introducing|announcing|releasing|launching|now available:)\s+",
        "",
        item.title,
        flags=re.IGNORECASE,
    )
    candidate = re.split(r"[:\-\u2013|,]", title)[0].strip()
    return (candidate or item.title).strip()[:80]


def _scan_priority(item: RawItem) -> tuple[int, str]:
    """Rank novel items so genuine launch candidates are classified before blog noise."""
    title_text = item.title.lower()
    text = f"{title_text} {item.summary}".lower()
    score = 0
    if item.kind == "huggingface":
        org = str(item.extra.get("model_id", "")).split("/")[0].lower()
        likes = int(item.extra.get("likes") or 0)
        downloads = int(item.extra.get("downloads") or 0)
        if org in _HF_STRONG_ORGS:
            score += 3
        if likes >= 10 or downloads >= 1000:
            score += 1
    else:
        launch_text = title_text if item.kind == "github" else text
        if any(word in launch_text for word in _LAUNCH_WORDS):
            score += 2
        if any(word in title_text for word in _MODEL_WORDS):
            score += 1
    if any(
        word in text
        for word in (
            "new model",
            "model family",
            "open weights",
            "checkpoint",
            "text-to-image",
            "text-to-video",
            "vision-language",
            "foundation model",
        )
    ):
        score += 2
    if any(word in text for word in _NEGATIVE_WORDS):
        score -= 3
    return (score, item.published_at or "")


def _is_scan_noise(item: RawItem) -> bool:
    if item.kind == "huggingface":
        model_id = str(item.extra.get("model_id") or "")
        org = model_id.split("/")[0].lower()
        likes = int(item.extra.get("likes") or 0)
        downloads = int(item.extra.get("downloads") or 0)
        return org not in _HF_STRONG_ORGS and likes < 5 and downloads < 500
    if item.kind == "github":
        title = item.title.strip().lower()
        return bool(re.match(r"^(patch )?release v?\d", title)) or bool(
            re.match(r"^v?\d+\.\d+", title)
        )
    return False


def _select_novel_items(items: list[RawItem], cap: int) -> list[RawItem]:
    by_provider: dict[str, list[RawItem]] = {}
    for item in items:
        if _is_scan_noise(item):
            continue
        by_provider.setdefault(item.provider, []).append(item)
    for group in by_provider.values():
        group.sort(key=_scan_priority, reverse=True)
    selected: list[RawItem] = []
    providers = sorted(by_provider)
    while len(selected) < cap:
        progressed = False
        for provider in providers:
            group = by_provider[provider]
            if group and len(selected) < cap:
                selected.append(group.pop(0))
                progressed = True
        if not progressed:
            break
    return selected


def _heuristic_classification(item: RawItem, index: int) -> ReleaseClassification:
    """A no-API-key fallback classifier so the app still works in demo/free mode."""
    text = f"{item.title} {item.summary}".lower()
    modality = _detect_modality(text)
    specs = [m.group(0).strip() for m in _SPEC_RE.finditer(item.title + " " + item.summary)]
    specs = list(dict.fromkeys(specs))[:4]

    if item.kind == "huggingface":
        org = str(item.extra.get("model_id", "")).split("/")[0].lower()
        likes = int(item.extra.get("likes") or 0)
        downloads = int(item.extra.get("downloads") or 0)
        is_launch = (
            (org in _HF_STRONG_ORGS and (likes >= 5 or downloads >= 500))
            or likes >= 50
            or downloads >= 10000
        )
    else:
        has_launch = any(word in text for word in _LAUNCH_WORDS)
        has_model = any(word in text for word in _MODEL_WORDS)
        blocked = any(word in item.title.lower() for word in _NEGATIVE_WORDS)
        is_launch = has_launch and has_model and not blocked
        if item.kind == "github":
            github_noise = (
                "support",
                "bug fix",
                "fixes",
                "maintenance",
                "dependencies",
                "documentation",
                "chore",
            )
            if any(word in text for word in github_noise):
                is_launch = False

    provider = item.provider
    urgency = 5
    if any(lab in text or lab in provider.lower() for lab in _KNOWN_LABS):
        urgency += 2
    if any(word in text for word in ("flagship", "frontier", "state-of-the-art", "sota", "beats")):
        urgency += 1
    if any(word in text for word in ("generally available", "now available", "open weights")):
        urgency += 1
    if modality in {"multimodal", "vision"}:
        urgency += 1

    return ReleaseClassification(
        item_index=index,
        provider=provider,
        model_name=_guess_model_name(item),
        modality=modality,
        is_new_model_launch=bool(is_launch),
        urgency_score=max(1, min(10, urgency)),
        concise_summary=(item.summary or item.title).strip()[:350],
        key_specs=specs,
    )


_CLASSIFIER_SYSTEM = """You are an AI model launch analyst for a desktop monitoring orb.

You receive numbered news items from official feeds, GitHub release pages and the
Hugging Face model hub. For each item, decide whether it announces a genuinely NEW AI
model, model family, checkpoint or significant model version.

Companies of interest: Google/Gemini, Ollama, NVIDIA, Hugging Face, OpenAI, Anthropic
(also include Meta, Microsoft, Mistral, Qwen, DeepSeek and similar labs when relevant).

Rules:
- is_new_model_launch = true only for actual new model releases/checkpoints/weights.
  NOT for tutorials, docs, pricing, partnerships, policy, benchmarks without a release,
  datasets, SDK-only updates, or minor bugfix releases.
- provider: canonical lab/company name (e.g. "Google" rather than "Google DeepMind blog").
- modality: one of llm, vision, speech, embedding, multimodal, other.
- urgency_score 1-10: 10 = major frontier model launch; 7-9 = important new model;
  4-6 = interesting/narrow release; 1-3 = minor.
- key_specs: concrete numbers/facts found in the text (parameter counts, context length,
  benchmark scores, license, availability). Empty list if none.
- model_name: concise product/model name, not a whole headline.
- concise_summary: at most two sentences.

Return exactly one classification per input item using its item_index. Do not invent items.
When is_new_model_launch is false, set model_name to an empty string and urgency_score to 2 or less.
"""


def _format_items(batch: list[RawItem], start_index: int) -> str:
    blocks: list[str] = []
    for offset, item in enumerate(batch):
        index = start_index + offset
        meta = ""
        if item.extra:
            try:
                meta = json.dumps(item.extra, ensure_ascii=False)[:300]
            except (TypeError, ValueError):
                meta = ""
        lines = [
            f"[{index}] source={item.source} | provider={item.provider} | kind={item.kind}",
            f"title: {item.title}",
            f"url: {item.url}",
        ]
        if item.summary:
            lines.append(f"summary: {item.summary[:800]}")
        if meta:
            lines.append(f"meta: {meta}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _build_structured_classifier(settings: Settings):
    if not settings.has_groq_key:
        return None
    try:
        llm = ChatGroq(
            model=settings.classifier_model,
            temperature=0,
            max_tokens=4096,
            reasoning_effort="low",
            api_key=settings.get_groq_api_key(),
            max_retries=3,
        )
        return llm.with_structured_output(ReleaseBatch, method="json_schema")
    except Exception as exc:  # noqa: BLE001 - fall back to heuristics
        logger.warning("Structured classifier unavailable, using heuristics: %s", exc)
        return None


async def _notify_telegram(settings: Settings, releases: list[ModelRelease]) -> str | None:
    if not settings.telegram_bot_token or not settings.telegram_chat_id or not releases:
        return None
    token = settings.telegram_bot_token.get_secret_value().strip()
    if not token:
        return None
    lines = ["New AI model launch detected:", ""]
    for release in releases[:5]:
        lines.append(f"- {release.provider}: {release.model_name} ({release.modality})")
        if release.summary:
            lines.append(f"  {release.summary[:200]}")
        if release.source_url:
            lines.append(f"  {release.source_url}")
    text = "\n".join(lines)
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={
                    "chat_id": settings.telegram_chat_id,
                    "text": text,
                    "disable_web_page_preview": True,
                },
            )
            response.raise_for_status()
    except Exception as exc:  # noqa: BLE001 - non fatal notification
        return f"Telegram notification failed: {type(exc).__name__}: {exc}"
    return None


def build_scout_graph(
    settings: Settings,
    db: Database,
    on_wakeup: WakeupCallback | None = None,
):
    structured = _build_structured_classifier(settings)
    batch_size = settings.classifier_batch_size
    urgency_threshold = settings.urgency_threshold

    async def fetch_sources(state: ScoutState) -> dict[str, Any]:
        items, errors = await fetch_all(settings)
        logger.info("Fetched %d raw items with %d source errors", len(items), len(errors))
        return {"raw_items": items, "errors": errors}

    async def deduplicate(state: ScoutState) -> dict[str, Any]:
        raw_items = list(state.get("raw_items") or [])
        novel = await db.filter_unseen(raw_items)
        novel = _select_novel_items(novel, settings.max_items_per_scan)
        logger.info(
            "Deduplicated: %d raw, %d novel (cap %d)",
            len(raw_items),
            len(novel),
            settings.max_items_per_scan,
        )
        return {"novel_items": novel}

    def has_novel_items(state: ScoutState) -> str:
        return "classify_releases" if state.get("novel_items") else END

    async def classify_releases(state: ScoutState) -> dict[str, Any]:
        items = list(state.get("novel_items") or [])
        errors = list(state.get("errors") or [])
        releases: list[ModelRelease] = []
        if not items:
            return {"classified_releases": [], "errors": errors}

        if structured is None:
            for index, item in enumerate(items):
                releases.append(build_release(_heuristic_classification(item, index), item))
            return {"classified_releases": releases, "errors": errors}

        covered: set[int] = set()
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            prompt = [
                SystemMessage(content=_CLASSIFIER_SYSTEM),
                HumanMessage(
                    content=(
                        "Classify every item below. Return one entry per item_index.\n\n"
                        + _format_items(batch, start)
                    )
                ),
            ]
            try:
                result = await structured.ainvoke(prompt)
                if isinstance(result, dict):
                    result = ReleaseBatch.model_validate(result)
                if not isinstance(result, ReleaseBatch):
                    raise TypeError(f"Unexpected classifier result: {type(result)!r}")
                for classification in result.items:
                    index = classification.item_index
                    if index < start or index >= start + len(batch) or index in covered:
                        continue
                    covered.add(index)
                    releases.append(build_release(classification, items[index]))
            except Exception as exc:  # noqa: BLE001 - fall back per batch
                errors.append(f"Classifier batch failed: {type(exc).__name__}: {exc}")
                logger.warning("Classifier batch failed, using heuristics: %s", exc)
                for offset, item in enumerate(batch):
                    index = start + offset
                    if index in covered:
                        continue
                    covered.add(index)
                    releases.append(build_release(_heuristic_classification(item, index), item))

        for index, item in enumerate(items):
            if index not in covered:
                releases.append(build_release(_heuristic_classification(item, index), item))

        unique: dict[str, ModelRelease] = {}
        for release in releases:
            unique.setdefault(release.key, release)
        return {"classified_releases": list(unique.values()), "errors": errors}

    async def save_releases(state: ScoutState) -> dict[str, Any]:
        items = list(state.get("novel_items") or [])
        classified = list(state.get("classified_releases") or [])
        launches = [
            release
            for release in classified
            if release.is_new_model_launch and release.model_name.strip()
        ]
        saved = await db.save_releases(launches)
        await db.mark_seen(items)
        logger.info("Saved %d new model releases (%d novel items seen)", len(saved), len(items))
        return {"classified_releases": saved}

    def route_alerts(state: ScoutState) -> str:
        saved = state.get("classified_releases") or []
        if any(release.urgency_score >= urgency_threshold for release in saved):
            return "trigger_orb_wakeup"
        return END

    async def trigger_orb_wakeup(state: ScoutState) -> dict[str, Any]:
        saved = list(state.get("classified_releases") or [])
        urgent = [r for r in saved if r.urgency_score >= urgency_threshold]
        errors = list(state.get("errors") or [])
        if urgent and on_wakeup is not None:
            try:
                result = on_wakeup(urgent)
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:  # noqa: BLE001 - surfaced, never fatal
                errors.append(f"Wakeup callback failed: {type(exc).__name__}: {exc}")
                logger.exception("Wakeup callback failed")
        telegram_error = await _notify_telegram(settings, urgent)
        if telegram_error:
            errors.append(telegram_error)
        logger.info("Orb wakeup with %d urgent release(s)", len(urgent))
        return {"urgent_alerts": urgent, "errors": errors}

    graph = StateGraph(ScoutState)
    graph.add_node("fetch_sources", fetch_sources)
    graph.add_node("deduplicate", deduplicate)
    graph.add_node("classify_releases", classify_releases)
    graph.add_node("save_releases", save_releases)
    graph.add_node("trigger_orb_wakeup", trigger_orb_wakeup)

    graph.set_entry_point("fetch_sources")
    graph.add_edge("fetch_sources", "deduplicate")
    graph.add_conditional_edges(
        "deduplicate",
        has_novel_items,
        {"classify_releases": "classify_releases", END: END},
    )
    graph.add_edge("classify_releases", "save_releases")
    graph.add_conditional_edges(
        "save_releases",
        route_alerts,
        {"trigger_orb_wakeup": "trigger_orb_wakeup", END: END},
    )
    graph.add_edge("trigger_orb_wakeup", END)
    return graph.compile()


class ScoutRunner:
    """Runs the scout graph on an interval and on demand, surviving individual failures."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        scan_controller: ScanController,
        graph,
        *,
        on_status: StatusCallback | None = None,
        on_scan_started: Callable[[], None] | None = None,
        on_scan_result: ResultCallback | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.scan_controller = scan_controller
        self.graph = graph
        self.on_status = on_status
        self.on_scan_started = on_scan_started
        self.on_scan_result = on_scan_result
        self._run_lock = asyncio.Lock()
        self._stopped = False

    def stop(self) -> None:
        self._stopped = True
        self.scan_controller.request_scan()

    def _safe_status(self, message: str) -> None:
        if self.on_status is None:
            return
        try:
            self.on_status(message)
        except Exception:  # noqa: BLE001 - UI callback must never kill the loop
            logger.exception("on_status callback failed")

    def _safe_result(self, releases: list[ModelRelease]) -> None:
        if self.on_scan_result is None:
            return
        try:
            self.on_scan_result(releases)
        except Exception:  # noqa: BLE001
            logger.exception("on_scan_result callback failed")

    async def run_once(self) -> list[ModelRelease]:
        if self._run_lock.locked():
            logger.info("Scan already running; skipping overlap")
            return []
        async with self._run_lock:
            if self.on_scan_started:
                try:
                    self.on_scan_started()
                except Exception:  # noqa: BLE001
                    logger.exception("on_scan_started callback failed")
            self._safe_status("Scanning official feeds, GitHub and Hugging Face...")
            saved: list[ModelRelease] = []
            try:
                result = await self.graph.ainvoke(
                    {
                        "raw_items": [],
                        "novel_items": [],
                        "classified_releases": [],
                        "urgent_alerts": [],
                        "errors": [],
                    }
                )
                saved = list(result.get("classified_releases") or [])
                errors = list(result.get("errors") or [])
                if saved:
                    self._safe_status(f"Found {len(saved)} new model release(s)")
                elif errors:
                    self._safe_status(f"Scan finished with {len(errors)} source error(s)")
                else:
                    self._safe_status("Scan complete - no new releases")
                for error in errors[:5]:
                    logger.warning("Scout source error: %s", error)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - keep the watcher alive
                logger.exception("Scout scan failed")
                self._safe_status(f"Scan failed: {type(exc).__name__}")
            finally:
                self._safe_result(saved)
            return saved

    async def run_forever(self) -> None:
        self._safe_status("Scout online")
        if self.settings.scan_on_startup:
            await self.run_once()
        while not self._stopped:
            triggered = await self.scan_controller.wait_for_scan(
                self.settings.scan_interval_seconds
            )
            if self._stopped:
                break
            if triggered:
                self._safe_status("Manual scan requested")
            await self.run_once()
        self._safe_status("Scout stopped")
