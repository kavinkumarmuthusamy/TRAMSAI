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
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")

    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    anthropic_model: str = Field(default="claude-sonnet-4-20250514", alias="ANTHROPIC_MODEL")

    deepseek_api_key: str = Field(default="", alias="DEEPSEEK_API_KEY")
    deepseek_model: str = Field(default="deepseek-chat", alias="DEEPSEEK_MODEL")

    approved_docs_dir: str = Field(default="../TRAMSAPI/Document", alias="APPROVED_DOCS_DIR")

    request_timeout_seconds: float = Field(default=25.0, alias="REQUEST_TIMEOUT_SECONDS")
    max_history_messages: int = Field(default=20, alias="MAX_HISTORY_MESSAGES")
    max_upload_bytes: int = Field(default=8 * 1024 * 1024, alias="MAX_UPLOAD_BYTES")
    allow_mock_llm_for_tests: bool = Field(default=False, alias="ALLOW_MOCK_LLM_FOR_TESTS")

    def resolved_docs_path(self) -> Path:
        raw = Path(self.approved_docs_dir)
        if raw.is_absolute():
            return raw.resolve()
        base = Path(__file__).resolve().parent.parent
        return (base / raw).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
