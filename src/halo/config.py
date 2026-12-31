"""Application configuration (environment driven) and default scout sources."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]


class FeedConfig(BaseModel):
    """An RSS/Atom feed that is polled by the scout graph."""

    name: str
    url: str
    provider: str


class GitHubSource(BaseModel):
    """A GitHub repository whose releases are polled."""

    repo: str
    provider: str


DEFAULT_RSS_FEEDS: list[FeedConfig] = [
    FeedConfig(
        name="Google AI Blog",
        url="https://blog.google/technology/ai/rss/",
        provider="Google",
    ),
    FeedConfig(
        name="Google DeepMind Blog",
        url="https://deepmind.google/blog/rss.xml",
        provider="Google",
    ),
    FeedConfig(
        name="Hugging Face Blog",
        url="https://huggingface.co/blog/feed.xml",
        provider="Hugging Face",
    ),
    FeedConfig(
        name="NVIDIA Developer Blog",
        url="https://developer.nvidia.com/blog/feed/",
        provider="NVIDIA",
    ),
    FeedConfig(
        name="OpenAI News",
        url="https://openai.com/news/rss.xml",
        provider="OpenAI",
    ),
    FeedConfig(
        name="Ollama Blog",
        url="https://ollama.com/blog/rss.xml",
        provider="Ollama",
    ),
]


DEFAULT_GITHUB_SOURCES: list[GitHubSource] = [
    GitHubSource(repo="ollama/ollama", provider="Ollama"),
    GitHubSource(repo="huggingface/transformers", provider="Hugging Face"),
    GitHubSource(repo="huggingface/diffusers", provider="Hugging Face"),
    GitHubSource(repo="google-gemini/cookbook", provider="Google"),
    GitHubSource(repo="NVIDIA/NeMo", provider="NVIDIA"),
    GitHubSource(repo="NVIDIA/TensorRT-LLM", provider="NVIDIA"),
    GitHubSource(repo="openai/openai-python", provider="OpenAI"),
    GitHubSource(repo="anthropics/anthropic-sdk-python", provider="Anthropic"),
]


class Settings(BaseSettings):
    """Runtime settings. Every field can be overridden from `.env` or the environment."""

    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Credentials -------------------------------------------------------
    groq_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GROQ_API_KEY"),
    )
    github_token: SecretStr | None = None
    hf_token: SecretStr | None = None

    # --- Models ------------------------------------------------------------
    chat_model: str = "openai/gpt-oss-20b"
    classifier_model: str = "openai/gpt-oss-20b"
    stt_model: str = "whisper-large-v3-turbo"
    tts_model: str = "canopylabs/orpheus-v1-english"
    tts_voice: str = "troy"
    voice_name: str = "troy"

    # --- Scout -------------------------------------------------------------
    scan_interval_minutes: int = Field(default=30, ge=1)
    scan_on_startup: bool = True
    max_items_per_scan: int = Field(default=30, ge=1, le=200)
    classifier_batch_size: int = Field(default=5, ge=1, le=25)
    urgency_threshold: int = Field(default=7, ge=1, le=10)
    request_timeout_seconds: float = Field(default=20.0, gt=0, le=120)
    rss_feeds: list[FeedConfig] = Field(default_factory=lambda: list(DEFAULT_RSS_FEEDS))
    github_sources: list[GitHubSource] = Field(default_factory=lambda: list(DEFAULT_GITHUB_SOURCES))
    hf_new_models_enabled: bool = True
    hf_new_models_limit: int = Field(default=50, ge=0, le=100)

    # --- Notifications -----------------------------------------------------
    alarm_sound: bool = True
    telegram_bot_token: SecretStr | None = None
    telegram_chat_id: str | None = None

    # --- Misc --------------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data"
    log_level: str = "INFO"

    # ------------------------------------------------------------------
    @property
    def has_groq_key(self) -> bool:
        return bool(self.get_groq_api_key())

    def get_groq_api_key(self) -> str | None:
        if not self.groq_api_key:
            return None
        value = self.groq_api_key.get_secret_value().strip()
        return value or None

    def get_github_token(self) -> str | None:
        if not self.github_token:
            return None
        value = self.github_token.get_secret_value().strip()
        return value or None

    def get_hf_token(self) -> str | None:
        if not self.hf_token:
            return None
        value = self.hf_token.get_secret_value().strip()
        return value or None

    @property
    def db_path(self) -> Path:
        return self.data_dir / "agent.db"

    @property
    def chat_db_path(self) -> Path:
        return self.data_dir / "chat_memory.db"

    @property
    def scan_interval_seconds(self) -> float:
        return self.scan_interval_minutes * 60.0

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
