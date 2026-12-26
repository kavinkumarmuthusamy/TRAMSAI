from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest

from app.config import Settings
from app.main import create_app
from app.providers.base import AiProviderInterface, ProviderInvocationError, ProviderTurnResult
from app.providers.ollama_provider import LocalOllamaProvider
from app.providers.registry import ProviderRegistry
from app.schemas import AiHistoryTurn, AiToolDefinition, AiToolExecutionOutput, AiUsageMetrics


class _CountingCloudStub(AiProviderInterface):
    def __init__(self, key: str = "gemini", name: str = "Google Gemini (Stub)", *, fail: bool = False) -> None:
        self.provider_key = key
        self.display_name = name
        self.supports_vision = True
        self.supports_tools = True
        self._fail = fail
        self.calls = 0

    @property
    def model_name(self) -> str:
        return f"{self.provider_key}-stub"

    @property
    def is_enabled(self) -> bool:
        return True

    async def complete_chat_turn(
        self,
        *,
        system_prompt: str,
        user_message: str,
        history: list[AiHistoryTurn],
        tools: list[AiToolDefinition],
        tool_round_outputs: list[AiToolExecutionOutput],
    ) -> ProviderTurnResult:
        self.calls += 1
        if self._fail:
            raise ProviderInvocationError(f"{self.display_name} unavailable")
        return ProviderTurnResult(
            reply_text=f"Cloud answered: {user_message}",
            usage=AiUsageMetrics(
                provider_key=self.provider_key,
                model_name=self.model_name,
                prompt_tokens=100,
                completion_tokens=25,
                total_tokens=125,
                estimated_cost_usd=0.001,
            ),
        )

    async def extract_meter_json(self, *, instruction_prompt: str, mime_type: str, image_base64: str) -> tuple[dict[str, Any], AiUsageMetrics]:
        return ({}, AiUsageMetrics(provider_key=self.provider_key, model_name=self.model_name))


def _make_expense_search_tool() -> dict[str, Any]:
    return {
        "name": "search_expenses",
        "description": "Search company expenses",
        "is_write": False,
        "is_destructive": False,
        "menu_key": "expenses",
        "required_action": "View",
        "parameters_schema": {"type": "object", "properties": {"fromDate": {"type": "string"}, "toDate": {"type": "string"}}},
    }


def _make_create_expense_tool() -> dict[str, Any]:
    return {
        "name": "create_expense",
        "description": "Create expense",
        "is_write": True,
        "is_destructive": False,
        "menu_key": "expenses",
        "required_action": "Create",
        "parameters_schema": {"type": "object", "properties": {"title": {"type": "string"}, "amount": {"type": "number"}, "vehicleNumber": {"type": "string"}}},
    }


def test_learned_read_skill_replays_live_tool_with_zero_cloud_tokens(tmp_path: Path) -> None:
    cloud_stub = _CountingCloudStub()
    settings = Settings(
        _env_file=None,
        TRAMSAI_INTERNAL_KEY="unit-test-secret",
        APPROVED_DOCS_DIR=str(tmp_path),
        ALLOW_MOCK_LLM_FOR_TESTS=True,
    )
    app = create_app(settings_override=settings, extra_providers={"gemini": cloud_stub})
    client = TestClient(app)

    skill_hint = {
        "prompt_example": "Nethu vehicle expense evlo?",
        "corrected_guidance": '[LOCAL_SKILL]{"kind":"tool_recipe","toolName":"search_expenses","isWrite":false,"argumentsTemplate":{"fromDate":"{yesterday}","toDate":"{yesterday}"}}',
    }

    # Hop 0: Local skill matches Tanglish paraphrase on a NEW reference date and triggers live tool call (0 tokens)
    hop0 = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "Yesterday vehicle expense evlo",
            "reference_date": "2026-12-26",
            "permitted_tools": [_make_expense_search_tool()],
            "approved_feedback_hints": [skill_hint],
        },
    )
    assert hop0.status_code == 200
    body0 = hop0.json()
    assert body0["status"] == "tool_calls"
    assert body0["usage"]["provider_key"] == "local-cache"
    assert body0["usage"]["total_tokens"] == 0
    assert body0["tool_calls"][0]["tool_name"] == "search_expenses"
    assert body0["tool_calls"][0]["arguments"]["fromDate"] == "2026-12-25"
    assert cloud_stub.calls == 0

    # Hop 1: .NET executes search_expenses live against DB; TRAMSAI formats output locally (0 tokens)
    hop1 = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "Yesterday vehicle expense evlo",
            "preferred_provider": "local-cache",
            "reference_date": "2026-12-26",
            "permitted_tools": [_make_expense_search_tool()],
            "approved_feedback_hints": [skill_hint],
            "tool_round_outputs": [
                {
                    "call_id": "local_skill_1",
                    "tool_name": "search_expenses",
                    "succeeded": True,
                    "output_json": '{"count": 2, "totalAmount": 4350, "items": [{"title": "Diesel Pump", "vehicleNumber": "TN561234", "amount": 2500}, {"title": "Toll", "amount": 1850}]}',
                }
            ],
        },
    )
    assert hop1.status_code == 200
    body1 = hop1.json()
    assert body1["status"] == "final_answer"
    assert body1["usage"]["provider_key"] == "local-cache"
    assert body1["usage"]["total_tokens"] == 0
    assert "4,350.00" in body1["reply"]
    assert "Diesel Pump" in body1["reply"]
    assert cloud_stub.calls == 0


def test_learned_skill_enforces_rbac_when_user_lacks_tool_permission(tmp_path: Path) -> None:
    cloud_stub = _CountingCloudStub()
    settings = Settings(
        _env_file=None,
        TRAMSAI_INTERNAL_KEY="unit-test-secret",
        APPROVED_DOCS_DIR=str(tmp_path),
        ALLOW_MOCK_LLM_FOR_TESTS=True,
    )
    app = create_app(settings_override=settings, extra_providers={"gemini": cloud_stub})
    client = TestClient(app)

    skill_hint = {
        "prompt_example": "Nethu vehicle expense evlo?",
        "corrected_guidance": '[LOCAL_SKILL]{"kind":"tool_recipe","toolName":"search_expenses","isWrite":false,"argumentsTemplate":{"fromDate":"{yesterday}","toDate":"{yesterday}"}}',
    }

    resp = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "Nethu vehicle expense evlo?",
            "reference_date": "2026-12-26",
            "permitted_tools": [],
            "denied_capabilities": ["expenses:View"],
            "approved_feedback_hints": [skill_hint],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "denied"
    assert body["tool_calls"] == []
    assert cloud_stub.calls == 0


def test_learned_write_skill_updates_slots_and_scope_mismatch_falls_back_to_cloud(tmp_path: Path) -> None:
    cloud_stub = _CountingCloudStub()
    settings = Settings(
        _env_file=None,
        TRAMSAI_INTERNAL_KEY="unit-test-secret",
        APPROVED_DOCS_DIR=str(tmp_path),
        ENABLE_INBUILT_LOCAL_AI=False,
        ALLOW_MOCK_LLM_FOR_TESTS=True,
    )
    app = create_app(settings_override=settings, extra_providers={"gemini": cloud_stub})
    client = TestClient(app)

    write_hint = {
        "prompt_example": "TN56 ku diesel 2500 UPI podu",
        "corrected_guidance": '[LOCAL_SKILL]{"kind":"tool_recipe","toolName":"create_expense","isWrite":true,"argumentsTemplate":{"title":"Diesel","amount":2500,"paymentMode":"UPI","vehicleNumber":"TN56"}}',
    }
    read_hint = {
        "prompt_example": "Nethu vehicle expense evlo?",
        "corrected_guidance": '[LOCAL_SKILL]{"kind":"tool_recipe","toolName":"search_expenses","isWrite":false,"argumentsTemplate":{"fromDate":"{yesterday}","toDate":"{yesterday}"}}',
    }
    qa_hint = {
        "prompt_example": "How do I add a tractor?",
        "corrected_guidance": '[LOCAL_QA]{"kind":"qa","answer":"Go to Vehicle Management -> Vehicles -> Add Vehicle."}',
    }

    # Write skill substitutes new vehicle number AND new amount cleanly (still previewed by .NET before commit)
    write_resp = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "TN86 ku diesel 3900 UPI podu",
            "reference_date": "2026-12-26",
            "permitted_tools": [_make_create_expense_tool()],
            "approved_feedback_hints": [write_hint],
        },
    )
    assert write_resp.status_code == 200
    w_body = write_resp.json()
    assert w_body["status"] == "tool_calls"
    assert w_body["tool_calls"][0]["arguments"]["vehicleNumber"] == "TN86"
    assert w_body["tool_calls"][0]["arguments"]["amount"] == 3900
    assert cloud_stub.calls == 0

    # Static Q&A hit costs 0 cloud tokens
    qa_resp = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "How do I add a tractor?",
            "reference_date": "2026-12-26",
            "approved_feedback_hints": [qa_hint],
        },
    )
    assert qa_resp.status_code == 200
    assert qa_resp.json()["usage"]["model_name"] == "learned-qa"
    assert qa_resp.json()["usage"]["total_tokens"] == 0
    assert cloud_stub.calls == 0

    # Scope mismatch ('week') does NOT falsely reuse 'yesterday' skill -> falls back to cloud LLM
    miss_resp = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "Indha week vehicle expense evlo?",
            "reference_date": "2026-12-26",
            "permitted_tools": [_make_expense_search_tool()],
            "approved_feedback_hints": [read_hint],
        },
    )
    assert miss_resp.status_code == 200
    assert miss_resp.json()["usage"]["provider_key"] == "gemini"
    assert cloud_stub.calls == 1

    # Explicit 'cloud:gemini' bypasses cache even on exact match
    bypass_resp = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "How do I add a tractor?",
            "preferred_provider": "cloud:gemini",
            "reference_date": "2026-12-26",
            "approved_feedback_hints": [qa_hint],
        },
    )
    assert bypass_resp.status_code == 200
    assert bypass_resp.json()["usage"]["provider_key"] == "gemini"
    assert cloud_stub.calls == 2

    # Unseen entity token ('tyre' instead of 'diesel') refuses stale entity replay -> falls back safely to cloud
    entity_diff_resp = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "TN86 ku tyre 3900 UPI podu",
            "reference_date": "2026-12-26",
            "permitted_tools": [_make_create_expense_tool()],
            "approved_feedback_hints": [write_hint],
        },
    )
    assert entity_diff_resp.status_code == 200
    assert entity_diff_resp.json()["usage"]["provider_key"] == "gemini"
    assert cloud_stub.calls == 3


@pytest.mark.anyio
async def test_local_ollama_prioritized_when_enabled_and_fails_over_to_gemini() -> None:
    settings = Settings(
        _env_file=None,
        LOCAL_LLM_ENABLED=True,
        LOCAL_LLM_MODEL="llama3.2",
        ALLOW_MOCK_LLM_FOR_TESTS=True,
        ALLOW_PROVIDER_FAILOVER=True,
    )
    local_ok = _CountingCloudStub("local", "Local Ollama LLM", fail=False)
    gemini_ok = _CountingCloudStub("gemini", "Google Gemini", fail=False)
    registry = ProviderRegistry(settings, extra_providers={"local": local_ok, "gemini": gemini_ok})

    res_local, notice_local = await registry.complete_chat_with_failover(
        preferred_provider="auto",
        allow_failover=True,
        system_prompt="sys",
        user_message="Hello",
        history=[],
        tools=[],
        tool_round_outputs=[],
    )
    assert res_local.usage.provider_key == "local"
    assert notice_local is None
    assert gemini_ok.calls == 0

    local_down = _CountingCloudStub("local", "Local Ollama LLM", fail=True)
    registry2 = ProviderRegistry(settings, extra_providers={"local": local_down, "gemini": gemini_ok})
    res_fb, notice_fb = await registry2.complete_chat_with_failover(
        preferred_provider="auto",
        allow_failover=True,
        system_prompt="sys",
        user_message="Hello",
        history=[],
        tools=[],
        tool_round_outputs=[],
    )
    assert res_fb.usage.provider_key == "gemini"
    assert notice_fb is not None and "Local Ollama" in notice_fb


@pytest.mark.anyio
async def test_ollama_provider_parses_chat_response_and_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeResp:
        status_code = 200
        text = "{}"

        def json(self) -> dict[str, Any]:
            return {
                "prompt_eval_count": 30,
                "eval_count": 12,
                "message": {
                    "content": "Total fuel expense is ₹2,500.",
                    "tool_calls": [
                        {"function": {"name": "search_expenses", "arguments": {"searchQuery": "diesel"}}}
                    ],
                },
            }

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            return _FakeResp()

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    provider = LocalOllamaProvider(enabled=True, base_url="http://127.0.0.1:11434", model="llama3.2", timeout=10)
    turn = await provider.complete_chat_turn(
        system_prompt="sys",
        user_message="diesel expense",
        history=[],
        tools=[],
        tool_round_outputs=[],
    )
    assert turn.usage.provider_key == "local"
    assert turn.usage.estimated_cost_usd == 0.0
    assert turn.tool_calls[0].tool_name == "search_expenses"
    assert turn.tool_calls[0].arguments["searchQuery"] == "diesel"


@pytest.mark.anyio
async def test_empty_response_auto_fails_over_to_other_ai_provider() -> None:
    class _EmptyProvider(_CountingCloudStub):
        async def complete_chat_turn(self, **kwargs):
            self.calls += 1
            return ProviderTurnResult(
                reply_text="   ",
                tool_calls=[],
                usage=AiUsageMetrics(provider_key=self.provider_key, model_name=self.model_name),
            )

    settings = Settings(
        _env_file=None,
        ALLOW_MOCK_LLM_FOR_TESTS=True,
        ALLOW_PROVIDER_FAILOVER=True,
        FALLBACK_PROVIDER_ORDER="openai,claude,deepseek",
    )
    empty_gemini = _EmptyProvider("gemini", "Google Gemini")
    helper_openai = _CountingCloudStub("openai", "OpenAI (ChatGPT)", fail=False)
    registry = ProviderRegistry(
        settings,
        extra_providers={"gemini": empty_gemini, "openai": helper_openai},
    )

    result, notice = await registry.complete_chat_with_failover(
        preferred_provider="gemini",
        allow_failover=True,
        system_prompt="sys",
        user_message="How to maintain tractor clutch?",
        history=[],
        tools=[],
        tool_round_outputs=[],
    )
    assert result.usage.provider_key == "openai"
    assert "Cloud answered:" in result.reply_text
    assert notice is not None and "OpenAI" in notice
    assert empty_gemini.calls == 1
    assert helper_openai.calls == 1


def test_inbuilt_local_ai_works_on_hosted_render_with_zero_ollama_and_zero_tokens(tmp_path: Path) -> None:
    cloud_stub = _CountingCloudStub()
    settings = Settings(
        _env_file=None,
        TRAMSAI_INTERNAL_KEY="unit-test-secret",
        APPROVED_DOCS_DIR=str(tmp_path),
        ENABLE_INBUILT_LOCAL_AI=True,
        LOCAL_LLM_ENABLED=False,
        ALLOW_MOCK_LLM_FOR_TESTS=True,
    )
    app = create_app(settings_override=settings, extra_providers={"gemini": cloud_stub})
    client = TestClient(app)

    # 1. Cold start on Render (no learned hints yet!): "Nethu vehicle expense evlo?" uses local-inbuilt (0 cloud tokens)
    r1 = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "Nethu vehicle expense evlo?",
            "preferred_provider": "auto",
            "reference_date": "2026-12-26",
            "permitted_tools": [_make_expense_search_tool()],
        },
    )
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["status"] == "tool_calls"
    assert b1["usage"]["provider_key"] == "local-inbuilt"
    assert b1["usage"]["total_tokens"] == 0
    assert b1["tool_calls"][0]["arguments"]["fromDate"] == "2026-12-25"
    assert cloud_stub.calls == 0

    # 2. Hop 1 pinned to local-inbuilt formats live DB output cleanly at 0 cloud tokens
    r1_hop1 = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "Nethu vehicle expense evlo?",
            "preferred_provider": "local-inbuilt",
            "reference_date": "2026-12-26",
            "permitted_tools": [_make_expense_search_tool()],
            "tool_round_outputs": [
                {
                    "call_id": "local_inbuilt_1",
                    "tool_name": "search_expenses",
                    "succeeded": True,
                    "output_json": '{"count": 1, "totalAmount": 2500, "items": [{"title": "Diesel", "amount": 2500}]}',
                }
            ],
        },
    )
    assert r1_hop1.status_code == 200
    assert r1_hop1.json()["usage"]["provider_key"] == "local-inbuilt"
    assert r1_hop1.json()["usage"]["total_tokens"] == 0
    assert "2,500.00" in r1_hop1.json()["reply"]
    assert cloud_stub.calls == 0

    # 3. Week scope builds exact 7-day range
    r_week = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "Indha week vehicle expense evlo?",
            "preferred_provider": "auto",
            "reference_date": "2026-12-26",
            "permitted_tools": [_make_expense_search_tool()],
        },
    )
    assert r_week.status_code == 200
    assert r_week.json()["tool_calls"][0]["arguments"]["fromDate"] == "2026-12-20"
    assert r_week.json()["tool_calls"][0]["arguments"]["toDate"] == "2026-12-26"

    # 4. In-built create_expense extracts plate + amount + UPI (still goes to .NET preview card!)
    r_create = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "TN56 ku diesel 2500 UPI podu",
            "preferred_provider": "auto",
            "reference_date": "2026-12-26",
            "permitted_tools": [_make_create_expense_tool()],
        },
    )
    assert r_create.status_code == 200
    bc = r_create.json()
    assert bc["usage"]["provider_key"] == "local-inbuilt"
    assert bc["tool_calls"][0]["tool_name"] == "create_expense"
    assert bc["tool_calls"][0]["arguments"]["amount"] == 2500
    assert bc["tool_calls"][0]["arguments"]["vehicleNumber"] == "TN56"
    assert bc["tool_calls"][0]["arguments"]["paymentMode"] == "UPI"
    assert cloud_stub.calls == 0

    # 5. Unauthorized user (no create_expense permitted) does not get inbuilt write call
    r_unauth = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "TN56 ku diesel 2500 UPI podu",
            "preferred_provider": "auto",
            "reference_date": "2026-12-26",
            "permitted_tools": [],
        },
    )
    assert r_unauth.status_code == 200
    assert r_unauth.json()["tool_calls"] == []
