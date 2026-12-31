"""Pydantic models and LangGraph state schemas shared across the app."""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, field_validator

Modality = Literal["llm", "vision", "speech", "embedding", "multimodal", "other"]
SourceKind = Literal["rss", "github", "huggingface"]

MODALITIES: tuple[str, ...] = (
    "llm",
    "vision",
    "speech",
    "embedding",
    "multimodal",
    "other",
)

_MODALITY_ALIASES = {
    "text": "llm",
    "language": "llm",
    "chat": "llm",
    "image": "vision",
    "video": "vision",
    "audio": "speech",
    "voice": "speech",
    "tts": "speech",
    "asr": "speech",
    "embed": "embedding",
    "embeddings": "embedding",
    "multi-modal": "multimodal",
    "omni": "multimodal",
    "unknown": "other",
}


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug[:80] or "unknown"


def make_uid(*parts: str) -> str:
    payload = "|".join(p or "" for p in parts)
    return hashlib.sha1(payload.encode("utf-8", errors="ignore")).hexdigest()


def release_key(provider: str, model_name: str, modality: str) -> str:
    return make_uid("release", provider.lower(), slugify(model_name), modality.lower())


class RawItem(BaseModel):
    """A single item fetched from an external source before classification."""

    uid: str
    source: str
    provider: str
    title: str
    url: str
    summary: str = ""
    published_at: str | None = None
    kind: SourceKind = "rss"
    extra: dict[str, Any] = Field(default_factory=dict)


class ReleaseClassification(BaseModel):
    """Structured classifier output for one raw item."""

    item_index: int = Field(description="Zero-based index of the item in the prompt")
    provider: str = Field(
        description="Google, Ollama, NVIDIA, Hugging Face, OpenAI, Anthropic, ..."
    )
    model_name: str = Field(description="Concise name of the released model or product family")
    modality: Modality = Field(description="Primary modality of the release")
    is_new_model_launch: bool = Field(
        description="True only if this announces a new model, checkpoint, or model family"
    )
    urgency_score: int = Field(
        ge=1, le=10, description="How much a model-watcher should care (1-10)"
    )
    concise_summary: str = Field(description="One or two sentences about what launched")
    key_specs: list[str] = Field(
        default_factory=list, description="Sizes, context, benchmarks, ..."
    )

    @field_validator("item_index", mode="before")
    @classmethod
    def _coerce_index(cls, value) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return -1

    @field_validator("modality", mode="before")
    @classmethod
    def _normalize_modality(cls, value) -> str:
        if not isinstance(value, str):
            return "other"
        normalized = value.strip().lower()
        normalized = _MODALITY_ALIASES.get(normalized, normalized)
        return normalized if normalized in MODALITIES else "other"

    @field_validator("urgency_score", mode="before")
    @classmethod
    def _clamp_urgency(cls, value) -> int:
        try:
            number = int(round(float(value)))
        except (TypeError, ValueError):
            return 5
        return max(1, min(10, number))

    @field_validator("provider", "model_name", "concise_summary", mode="before")
    @classmethod
    def _coerce_text(cls, value) -> str:
        if value is None:
            return ""
        return str(value).strip()

    @field_validator("key_specs", mode="before")
    @classmethod
    def _coerce_specs(cls, value) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [part.strip() for part in re.split(r"[,;\n]", value) if part.strip()]
        if isinstance(value, (list, tuple)):
            return [str(part).strip() for part in value if str(part).strip()]
        return []


class ReleaseBatch(BaseModel):
    items: list[ReleaseClassification] = Field(default_factory=list)


class ModelRelease(BaseModel):
    """A persisted model launch."""

    id: int | None = None
    key: str
    provider: str
    model_name: str
    modality: Modality = "llm"
    is_new_model_launch: bool = True
    urgency_score: int = 5
    summary: str = ""
    key_specs: list[str] = Field(default_factory=list)
    source_name: str = ""
    source_url: str = ""
    published_at: str | None = None
    detected_at: str = Field(default_factory=utc_now_iso)
    is_read: bool = False

    def context_block(self) -> str:
        lines = [
            f"Provider: {self.provider}",
            f"Model: {self.model_name}",
            f"Modality: {self.modality}",
            f"Urgency: {self.urgency_score}/10",
            f"Detected: {self.detected_at}",
        ]
        if self.summary:
            lines.append(f"Summary: {self.summary}")
        if self.key_specs:
            lines.append("Key specs: " + "; ".join(self.key_specs))
        if self.source_url:
            lines.append(f"Source: {self.source_url}")
        return "\n".join(lines)

    def to_public_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def build_release(classification: ReleaseClassification, item: RawItem) -> ModelRelease:
    provider = classification.provider.strip() or item.provider
    model_name = classification.model_name.strip() or item.title
    return ModelRelease(
        key=release_key(provider, model_name, classification.modality),
        provider=provider,
        model_name=model_name,
        modality=classification.modality,
        is_new_model_launch=classification.is_new_model_launch,
        urgency_score=int(classification.urgency_score),
        summary=classification.concise_summary.strip() or item.summary[:400],
        key_specs=[s.strip() for s in classification.key_specs if s and s.strip()][:8],
        source_name=item.source,
        source_url=item.url,
        published_at=item.published_at,
        detected_at=utc_now_iso(),
    )


class ScoutState(TypedDict, total=False):
    """LangGraph state for one scout scan."""

    raw_items: list[RawItem]
    novel_items: list[RawItem]
    classified_releases: list[ModelRelease]
    urgent_alerts: list[ModelRelease]
    errors: list[str]


class ChatState(TypedDict, total=False):
    """LangGraph state for the streaming text assistant."""

    messages: Annotated[list[Any], add_messages]
    focus: str
