from app.config import Settings
from app.providers.openai_provider import OpenAiCompatibleProvider


class DeepSeekProvider(OpenAiCompatibleProvider):
    def __init__(self, settings: Settings) -> None:
        super().__init__(
            provider_key="deepseek",
            display_name="DeepSeek",
            api_key=settings.deepseek_api_key,
            model=settings.deepseek_model or "deepseek-chat",
            endpoint_url="https://api.deepseek.com/chat/completions",
            supports_vision=False,
            timeout=settings.request_timeout_seconds,
        )
