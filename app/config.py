from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded strictly from environment / .env without embedding secrets."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    tramsai_host: str = Field(default="127.0.0.1", alias="TRAMSAI_HOST")
    tramsai_port: int = Field(default=8000, alias="TRAMSAI_PORT")
    tramsai_internal_key: str = Field(default="", alias="TRAMSAI_INTERNAL_KEY")

    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")

    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    anthropic_model: str = Field(default="claude-sonnet-4-20250514", alias="ANTHROPIC_MODEL")

    deepseek_api_key: str = Field(default="", alias="DEEPSEEK_API_KEY")
    deepseek_model: str = Field(default="deepseek-chat", alias="DEEPSEEK_MODEL")

    # Local-First LLM (Ollama) & Verified Skill Cache (0 external tokens)
    local_llm_enabled: bool = Field(default=False, alias="LOCAL_LLM_ENABLED")
    local_llm_base_url: str = Field(default="http://127.0.0.1:11434", alias="LOCAL_LLM_BASE_URL")
    local_llm_model: str = Field(default="llama3.2", alias="LOCAL_LLM_MODEL")
    enable_local_skill_cache: bool = Field(default=True, alias="ENABLE_LOCAL_SKILL_CACHE")
    enable_inbuilt_local_ai: bool = Field(default=True, alias="ENABLE_INBUILT_LOCAL_AI")

    allow_provider_failover: bool = Field(default=True, alias="ALLOW_PROVIDER_FAILOVER")
    fallback_provider_order: str = Field(default="openai,claude,deepseek", alias="FALLBACK_PROVIDER_ORDER")

    approved_docs_dir: str = Field(default="../TRAMSAPI/Document", alias="APPROVED_DOCS_DIR")

    request_timeout_seconds: float = Field(default=25.0, alias="REQUEST_TIMEOUT_SECONDS")
    max_history_messages: int = Field(default=20, alias="MAX_HISTORY_MESSAGES")
    max_upload_bytes: int = Field(default=8 * 1024 * 1024, alias="MAX_UPLOAD_BYTES")
    allow_mock_llm_for_tests: bool = Field(default=False, alias="ALLOW_MOCK_LLM_FOR_TESTS")
    studio_model_auto_download: bool = Field(default=True, alias="STUDIO_MODEL_AUTO_DOWNLOAD")
    enable_internet_catalog_images: bool = Field(default=True, alias="ENABLE_INTERNET_CATALOG_IMAGES")
    enable_open_data_apis: bool = Field(default=True, alias="ENABLE_OPEN_DATA_APIS")
    default_fuel_price_inr: float = Field(default=94.0, alias="DEFAULT_FUEL_PRICE_INR")
    serper_api_key: str = Field(default="", alias="SERPER_API_KEY")
    brave_search_api_key: str = Field(default="", alias="BRAVE_SEARCH_API_KEY")
    google_cse_api_key: str = Field(default="", alias="GOOGLE_CSE_API_KEY")
    google_cse_cx: str = Field(default="", alias="GOOGLE_CSE_CX")
    tramsai_public_base_url: str = Field(default="", alias="TRAMSAI_PUBLIC_BASE_URL")
    render_external_url: str = Field(default="", alias="RENDER_EXTERNAL_URL")

    def resolved_public_base_url(self) -> str:
        return (self.tramsai_public_base_url or self.render_external_url or "").strip().rstrip("/")

    def resolved_docs_path(self) -> Path:
        raw = Path(self.approved_docs_dir)
        base = Path(__file__).resolve().parent.parent
        candidate = raw.resolve() if raw.is_absolute() else (base / raw).resolve()
        if candidate.exists() and candidate.is_dir():
            return candidate
        fallback = (base / "docs").resolve()
        return fallback if fallback.exists() and fallback.is_dir() else candidate


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
