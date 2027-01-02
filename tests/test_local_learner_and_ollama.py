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


def test_pascalcase_paged_implements_and_masters_format_cleanly_without_rupee_counts(tmp_path: Path) -> None:
    cloud_stub = _CountingCloudStub()
    settings = Settings(
        _env_file=None,
        TRAMSAI_INTERNAL_KEY="unit-test-secret",
        APPROVED_DOCS_DIR=str(tmp_path),
        ENABLE_INBUILT_LOCAL_AI=True,
        ALLOW_MOCK_LLM_FOR_TESTS=True,
    )
    app = create_app(settings_override=settings, extra_providers={"gemini": cloud_stub})
    client = TestClient(app)

    impl_tool = {
        "name": "search_implements",
        "description": "Search implements or masters",
        "is_write": False,
        "is_destructive": False,
        "menu_key": "implements",
        "required_action": "View",
        "parameters_schema": {"type": "object", "properties": {"query": {"type": "string"}, "kind": {"type": "string"}}},
    }

    # Hop 0: "implement list" -> assets; "implement master list" -> kind="masters"
    h0_assets = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={"message": "implement list", "preferred_provider": "auto", "reference_date": "2026-12-26", "permitted_tools": [impl_tool]},
    )
    assert h0_assets.status_code == 200
    assert h0_assets.json()["tool_calls"][0]["tool_name"] == "search_implements"
    assert h0_assets.json()["tool_calls"][0]["arguments"] == {}

    h0_masters = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={"message": "implement master list", "preferred_provider": "auto", "reference_date": "2026-12-26", "permitted_tools": [impl_tool]},
    )
    assert h0_masters.status_code == 200
    assert h0_masters.json()["tool_calls"][0]["arguments"].get("kind") == "masters"

    # Hop 1 with raw .NET PascalCase PagedResultDto<ImplementAssetDto> JSON
    h1_assets = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "implement",
            "preferred_provider": "local-inbuilt",
            "reference_date": "2026-12-26",
            "permitted_tools": [impl_tool],
            "tool_round_outputs": [
                {
                    "call_id": "local_inbuilt_1",
                    "tool_name": "search_implements",
                    "succeeded": True,
                    "output_json": (
                        '{"Items":['
                        '{"ImplementAssetId":1,"ImplementCode":"5KA001","Name":"5 kalappai","ImplementationName":"kalappai","OwnershipTypeLabel":"Own","StatusLabel":"Active"},'
                        '{"ImplementAssetId":2,"ImplementCode":"IMP-0001","Name":"Spring kalappai","ImplementationName":"kalappai","OwnershipTypeLabel":"Own","StatusLabel":"Active"}'
                        '],"TotalCount":2,"PageNumber":1,"PageSize":15,"TotalPages":1,"HasPreviousPage":false,"HasNextPage":false}'
                    ),
                }
            ],
        },
    )
    assert h1_assets.status_code == 200
    reply_a = h1_assets.json()["reply"]
    assert "₹" not in reply_a
    assert "HasPreviousPage" not in reply_a
    assert "Live result from" not in reply_a
    assert "Implement Assets (2)" in reply_a
    assert "5KA001 — 5 kalappai" in reply_a
    assert "IMP-0001 — Spring kalappai" in reply_a

    # Hop 1 with PascalCase PagedResultDto<ImplementationMasterDto> JSON
    h1_masters = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "implement master list",
            "preferred_provider": "local-inbuilt",
            "reference_date": "2026-12-26",
            "permitted_tools": [impl_tool],
            "tool_round_outputs": [
                {
                    "call_id": "local_inbuilt_1",
                    "tool_name": "search_implements",
                    "succeeded": True,
                    "output_json": (
                        '{"Items":['
                        '{"ImplementationMasterId":1,"ImplementationName":"kalappai","IsGlobal":false,"IsActive":true},'
                        '{"ImplementationMasterId":2,"ImplementationName":"Rotator","IsGlobal":false,"IsActive":true}'
                        '],"TotalCount":2,"PageNumber":1,"PageSize":25,"TotalPages":1}'
                    ),
                }
            ],
        },
    )
    assert h1_masters.status_code == 200
    reply_m = h1_masters.json()["reply"]
    assert "Implementation Masters (2)" in reply_m
    assert "kalappai" in reply_m
    assert "Rotator" in reply_m
    assert "Organization" in reply_m
    assert cloud_stub.calls == 0


def test_all_roles_and_tables_match_inbuilt_with_clean_formatting_and_tenant_tags(tmp_path: Path) -> None:
    cloud_stub = _CountingCloudStub()
    settings = Settings(
        _env_file=None,
        TRAMSAI_INTERNAL_KEY="unit-test-secret",
        APPROVED_DOCS_DIR=str(tmp_path),
        ENABLE_INBUILT_LOCAL_AI=True,
        ALLOW_MOCK_LLM_FOR_TESTS=True,
    )
    app = create_app(settings_override=settings, extra_providers={"gemini": cloud_stub})
    client = TestClient(app)

    def _tool(name: str, menu_key: str) -> dict[str, Any]:
        return {
            "name": name,
            "description": name,
            "is_write": False,
            "is_destructive": False,
            "menu_key": menu_key,
            "required_action": "View",
            "parameters_schema": {"type": "object", "properties": {}},
        }

    all_tools = [
        _tool("search_organizations", "organizations"),
        _tool("search_users", "settings"),
        _tool("search_roles", "roles"),
        _tool("search_drivers", "drivers"),
        _tool("search_customers", "jobs"),
        _tool("search_vehicle_masters", "vehicles"),
        _tool("search_rate_cards", "rate_cards"),
        _tool("search_waiting_charges", "waiting_charges"),
        _tool("search_salary_configs", "salary_configs"),
        _tool("search_payroll_tallies", "financials"),
        _tool("search_bank_accounts", "bank_accounts"),
        _tool("get_unsettled_crew", "financials"),
    ]

    for prompt, expected_tool, expected_arg in (
        ("owner role list", "search_users", ("roleName", "Owner")),
        ("loading and unloading role list", "search_users", ("roleName", "Loader")),
        ("client role list", "search_users", ("roleName", "Client")),
        ("all organizations list", "search_organizations", None),
        ("rate card list", "search_rate_cards", None),
        ("salary config list", "search_salary_configs", None),
        ("bank account list", "search_bank_accounts", None),
        ("vehicle category list", "search_vehicle_masters", ("masterType", "categories")),
        ("Pending driver salary list", "get_unsettled_crew", None),
    ):
        resp = client.post(
            "/api/v1/chat/turn",
            headers={"X-Internal-Service-Token": "unit-test-secret"},
            json={
                "message": prompt,
                "preferred_provider": "auto",
                "reference_date": "2026-12-26",
                "permitted_tools": all_tools,
            },
        )
        assert resp.status_code == 200
        tc = resp.json()["tool_calls"][0]
        assert tc["tool_name"] == expected_tool
        if expected_arg:
            assert tc["arguments"].get(expected_arg[0]) == expected_arg[1]

    # Multi-tenant Developer Hop 1 output formats TenantName + Role cleanly
    hop1_users = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "loading and unloading role list",
            "preferred_provider": "local-inbuilt",
            "reference_date": "2026-12-26",
            "permitted_tools": all_tools,
            "tool_round_outputs": [
                {
                    "call_id": "local_inbuilt_1",
                    "tool_name": "search_users",
                    "succeeded": True,
                    "output_json": (
                        '{"Items":['
                        '{"Name":"Alpha Loader","PhoneNo":"9111111102","TenantName":"Alpha Transport","IsActive":true,"Roles":[{"RoleName":"Loader/Unloader"}]},'
                        '{"Name":"Omega Loader","PhoneNo":"9222222102","TenantName":"Omega Logistics","IsActive":true,"Roles":[{"RoleName":"Loader/Unloader"}]}'
                        '],"TotalCount":2}'
                    ),
                }
            ],
        },
    )
    assert hop1_users.status_code == 200
    txt = hop1_users.json()["reply"]
    assert "Users & Role Members (2)" in txt
    assert "Alpha Loader" in txt and "Org: Alpha Transport" in txt
    assert "Omega Loader" in txt and "Role: Loader/Unloader" in txt
    assert cloud_stub.calls == 0


def test_rate_card_entry_parses_vehicle_implement_category_and_clarification(tmp_path: Path) -> None:
    cloud_stub = _CountingCloudStub()
    settings = Settings(
        _env_file=None,
        TRAMSAI_INTERNAL_KEY="unit-test-secret",
        APPROVED_DOCS_DIR=str(tmp_path),
        ENABLE_INBUILT_LOCAL_AI=True,
        ALLOW_MOCK_LLM_FOR_TESTS=True,
    )
    app = create_app(settings_override=settings, extra_providers={"gemini": cloud_stub})
    client = TestClient(app)

    create_tool = {
        "name": "create_rate_card",
        "description": "Create rate card",
        "is_write": True,
        "is_destructive": False,
        "menu_key": "rate_cards",
        "required_action": "Create",
        "parameters_schema": {"type": "object", "properties": {}},
    }

    # 1. Incomplete request asks all 4 scopes + optional client + multi-unit lines
    ask_resp = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "add rate card",
            "preferred_provider": "auto",
            "reference_date": "2026-12-26",
            "permitted_tools": [create_tool],
        },
    )
    assert ask_resp.status_code == 200
    ask_data = ask_resp.json()
    assert ask_data["status"] == "clarification"
    assert "Implement Category" in ask_data["reply"]
    assert "orange confirmation card" in ask_data["reply"]

    # 2. Combined Tractor + Vehicle Number + Implement Category + Hour rate extracts deterministically
    full_resp = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "Swaraj Nova (Tractor) Vehicle Number: TN36AB8461  and kalappai Implement Category  and  hour rate is 1000",
            "preferred_provider": "auto",
            "reference_date": "2026-12-26",
            "permitted_tools": [create_tool],
        },
    )
    assert full_resp.status_code == 200
    full_data = full_resp.json()
    assert full_data["status"] == "tool_calls"
    tc = full_data["tool_calls"][0]
    assert tc["tool_name"] == "create_rate_card"
    assert tc["arguments"]["vehicleNumber"] == "TN36AB8461"
    assert tc["arguments"]["vehicleTypeName"] == "Tractor"
    assert tc["arguments"]["implementCategory"] == "kalappai"
    assert tc["arguments"]["unitType"] == "Hours"
    assert tc["arguments"]["ratePerUnit"] == 1000

    # 3. Unlabeled Implement Asset ("5 kalappai ( hour -rs 1000)"), inline numbered ("1. Implement Category ..."), multi-line rates, and "vehicle not needed"
    unlabeled_resp = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "add the rate card  5 kalappai ( hour -rs 1000)",
            "preferred_provider": "auto",
            "reference_date": "2026-12-26",
            "permitted_tools": [create_tool],
        },
    )
    assert unlabeled_resp.status_code == 200
    u_tc = unlabeled_resp.json()["tool_calls"][0]
    assert u_tc["tool_name"] == "create_rate_card"
    assert u_tc["arguments"]["targetQuery"] == "5 kalappai"
    assert u_tc["arguments"]["unitType"] == "Hours"
    assert u_tc["arguments"]["ratePerUnit"] == 1000

    inline_num_resp = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "1. Implement Category (5 kalappai) 2.  Unit Type (Hours) 3. Rate per Unit (in INR 1000)",
            "preferred_provider": "auto",
            "reference_date": "2026-12-26",
            "permitted_tools": [create_tool],
            "history": [{"role": "assistant", "content": ask_data["reply"]}],
        },
    )
    assert inline_num_resp.status_code == 200
    in_tc = inline_num_resp.json()["tool_calls"][0]
    assert in_tc["arguments"].get("implementCategory") == "5 kalappai"
    assert "vehicleNumber" not in in_tc["arguments"]
    assert in_tc["arguments"]["unitType"] == "Hours"
    assert in_tc["arguments"]["ratePerUnit"] == 1000

    multi_resp = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "add rate card kalappai hour 1000, acre 1500, waiting 200",
            "preferred_provider": "auto",
            "reference_date": "2026-12-26",
            "permitted_tools": [create_tool],
        },
    )
    assert multi_resp.status_code == 200
    m_tc = multi_resp.json()["tool_calls"][0]
    assert m_tc["arguments"]["targetQuery"] == "kalappai"
    assert len(m_tc["arguments"]["rateItems"]) == 2
    assert m_tc["arguments"]["waitingChargePerHour"] == 200

    skip_veh_resp = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "vehicle all so not need to enter",
            "preferred_provider": "auto",
            "reference_date": "2026-12-26",
            "permitted_tools": [create_tool],
            "history": [
                {"role": "user", "content": "1. Implement Category (5 kalappai) 2.  Unit Type (Hours) 3. Rate per Unit (in INR 1000)"},
                {"role": "assistant", "content": "No vehicle found matching that text."},
            ],
        },
    )
    assert skip_veh_resp.status_code == 200
    sk_tc = skip_veh_resp.json()["tool_calls"][0]
    assert sk_tc["tool_name"] == "create_rate_card"
    assert sk_tc["arguments"].get("implementCategory") == "5 kalappai"
    assert "vehicleNumber" not in sk_tc["arguments"]
    assert cloud_stub.calls == 0


def test_client_driver_loader_salary_payment_and_expense_match_zero_token(tmp_path: Path) -> None:
    cloud_stub = _CountingCloudStub()
    settings = Settings(
        _env_file=None,
        TRAMSAI_INTERNAL_KEY="unit-test-secret",
        APPROVED_DOCS_DIR=str(tmp_path),
        ENABLE_INBUILT_LOCAL_AI=True,
        ALLOW_MOCK_LLM_FOR_TESTS=True,
    )
    app = create_app(settings_override=settings, extra_providers={"gemini": cloud_stub})
    client = TestClient(app)

    def _wtool(name: str, menu_key: str) -> dict[str, Any]:
        return {
            "name": name,
            "description": name,
            "is_write": True,
            "is_destructive": False,
            "menu_key": menu_key,
            "required_action": "Create",
            "parameters_schema": {"type": "object", "properties": {}},
        }

    tools = [
        _wtool("create_user", "settings"),
        _wtool("create_salary_config", "salary_configs"),
        _wtool("settle_crew_payout", "financials"),
        _wtool("record_job_payment", "job_payments"),
        _wtool("create_expense", "expenses"),
    ]

    cases = [
        ("Add client Murugan 9876543210", "create_user", {"name": "Murugan", "roleName": "Client/Customer", "phoneNo": "9876543210"}),
        ("Add driver Ravi 9876500001 license TN3612345", "create_user", {"name": "Ravi", "roleName": "Driver", "phoneNo": "9876500001", "licenseNo": "TN3612345"}),
        ("Add load and unload Mani 9876511111", "create_user", {"name": "Mani", "roleName": "Loader/Unloader", "phoneNo": "9876511111"}),
        ("Set Mani loader daily wage 750 150 bata", "create_salary_config", {"crewName": "Mani", "roleName": "Loader/Unloader", "salaryBasis": "Daily_Wage", "salaryAmount": 750, "defaultBata": 150.0}),
        ("Ravi driver ku 1500 salary 200 bata settle pannu", "settle_crew_payout", {"crewName": "Ravi", "amount": 1500, "incentive": 200.0, "transactionType": "Salary"}),
        ("JOB-0005 ku 5000 UPI payment vanthuchu", "record_job_payment", {"jobKey": "JOB-0005", "collectedAmount": 5000, "paymentType": "UPI"}),
        ("Add tyre repair 800 cash", "create_expense", {"title": "Tyre Repair", "amount": 800, "paymentMode": "Cash", "categoryName": "Maintenance"}),
    ]
    for prompt, exp_tool, exp_args in cases:
        resp = client.post(
            "/api/v1/chat/turn",
            headers={"X-Internal-Service-Token": "unit-test-secret"},
            json={
                "message": prompt,
                "preferred_provider": "auto",
                "reference_date": "2026-12-26",
                "permitted_tools": tools,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "tool_calls", f"{prompt} -> {data}"
        tc = data["tool_calls"][0]
        assert tc["tool_name"] == exp_tool
        for k, v in exp_args.items():
            assert tc["arguments"].get(k) == v, f"{prompt}: {k} expected {v}, got {tc['arguments']}"

    for incomplete in ("add client", "add salary", "add payment", "add expense"):
        resp = client.post(
            "/api/v1/chat/turn",
            headers={"X-Internal-Service-Token": "unit-test-secret"},
            json={
                "message": incomplete,
                "preferred_provider": "auto",
                "reference_date": "2026-12-26",
                "permitted_tools": tools,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "clarification"
        assert "orange confirmation card" in data["reply"]

    assert cloud_stub.calls == 0


def test_audit_fixes_tanglish_mani_ratecard_format_and_local_ops_training(tmp_path: Path) -> None:
    cloud_stub = _CountingCloudStub()
    settings = Settings(
        _env_file=None,
        TRAMSAI_INTERNAL_KEY="unit-test-secret",
        APPROVED_DOCS_DIR=str(tmp_path),
        ENABLE_INBUILT_LOCAL_AI=True,
        ALLOW_MOCK_LLM_FOR_TESTS=True,
    )
    app = create_app(settings_override=settings, extra_providers={"gemini": cloud_stub})
    client = TestClient(app)

    def _tool(name: str, menu_key: str, *, is_write: bool = True, action: str = "Create") -> dict[str, Any]:
        return {
            "name": name,
            "description": name,
            "is_write": is_write,
            "is_destructive": name == "delete_expense",
            "menu_key": menu_key,
            "required_action": action,
            "parameters_schema": {"type": "object", "properties": {}},
        }

    tools = [
        _tool("create_user", "settings"),
        _tool("create_salary_config", "salary_configs"),
        _tool("create_expense", "expenses"),
        _tool("update_expense", "expenses", action="Edit"),
        _tool("delete_expense", "expenses", action="Delete"),
        _tool("create_job", "jobs"),
        _tool("create_maintenance_reading", "maintenance"),
        _tool("record_job_payment", "job_payments"),
        _tool("update_vehicle_meter_reading", "vehicles", action="Edit"),
        _tool("update_job", "jobs", action="Edit"),
        _tool("search_jobs", "jobs", is_write=False, action="View"),
        _tool("get_client_details", "jobs", is_write=False, action="View"),
        _tool("search_rate_cards", "rate_cards", is_write=False, action="View"),
        _tool("get_reports_summary", "reports", is_write=False, action="View"),
        _tool("get_ai_training_report", "ai_usage", is_write=False, action="View"),
    ]

    # 1. Regression: Tanglish 'la' must NOT inject false 'rate', and name 'Mani' must NOT become 'hours'
    loader_resp = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "Add load and unload Mani 9876511111",
            "preferred_provider": "auto",
            "reference_date": "2026-12-26",
            "permitted_tools": tools,
        },
    )
    assert loader_resp.status_code == 200
    assert loader_resp.json()["tool_calls"][0]["arguments"]["name"] == "Mani"

    exp_la_resp = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "TN56 la diesel 2500 UPI podu",
            "preferred_provider": "auto",
            "reference_date": "2026-12-26",
            "permitted_tools": tools,
        },
    )
    assert exp_la_resp.status_code == 200
    exp_tc = exp_la_resp.json()["tool_calls"][0]
    assert exp_tc["tool_name"] == "create_expense"
    assert exp_tc["arguments"]["amount"] == 2500
    assert exp_tc["arguments"]["paymentMode"] == "UPI"

    # 2. Local model covers Job, Maintenance, Expense Edit/Delete, and Tamil Job Summary at 0 tokens
    for prompt, exp_tool, check_key, check_val in (
        ("Create job for Murugan with TN56 4 hours rate 1200", "create_job", "customerName", "Murugan"),
        ("TN56 oil change reading 14900 next 15500 log pannu", "create_maintenance_reading", "serviceReading", 14900),
        ("Nethu diesel expense 2500 aa maathu", "update_expense", "targetDate", "2026-12-25"),
        ("Delete yesterday diesel expense", "delete_expense", "targetDate", "2026-12-25"),
        ("இன்று உள்ள job summary சொல்லு", "search_jobs", "fromDate", "2026-12-26"),
    ):
        r = client.post(
            "/api/v1/chat/turn",
            headers={"X-Internal-Service-Token": "unit-test-secret"},
            json={
                "message": prompt,
                "preferred_provider": "auto",
                "reference_date": "2026-12-26",
                "permitted_tools": tools,
            },
        )
        assert r.status_code == 200
        tc = r.json()["tool_calls"][0]
        assert tc["tool_name"] == exp_tool
        assert tc["arguments"].get(check_key) == check_val

    # 3. RateCard formatter displays Implement Category and multi-unit INR rate items
    rc_fmt = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "rate card list",
            "preferred_provider": "local-inbuilt",
            "reference_date": "2026-12-26",
            "permitted_tools": tools,
            "tool_round_outputs": [
                {
                    "call_id": "local_inbuilt_1",
                    "tool_name": "search_rate_cards",
                    "succeeded": True,
                    "output_json": (
                        '{"Items":[{"RateCardId":1,"RateCardName":"TN36AB8461 · kalappai (Hours)",'
                        '"VehicleNumber":"TN36AB8461","ImplementationName":"kalappai",'
                        '"Items":[{"UnitTypeLabel":"Hours","UnitRate":1000}]}],"TotalCount":1}'
                    ),
                }
            ],
        },
    )
    assert rc_fmt.status_code == 200
    rc_txt = rc_fmt.json()["reply"]
    assert "Implement Category: kalappai" in rc_txt
    assert "Hours: ₹1,000.00" in rc_txt

    # 4. Screen validation-aligned parser coverage (license w/ space, +91 phone, temp salary override, payment discount, job readings, 0 meter)
    val_cases = (
        ("Add driver Kumar phone +91 9876543210 license TN01 20200012345", "create_user", "licenseNo", "TN01 20200012345"),
        ("Set Ravi driver daily wage 900 temporary override till 2026-12-31", "create_salary_config", "effectiveTo", "2026-12-31"),
        ("JOB-0005 payment 4500 discount 500 UPI", "record_job_payment", "discount", 500),
        ("Create job for Murugan TN56 4 hours rate 1200 start 1200 end 1204", "create_job", "endReading", 1204),
        ("TN56 meter update 0", "update_vehicle_meter_reading", "readingValue", 0),
    )
    for prompt, exp_tool, check_key, check_val in val_cases:
        r = client.post(
            "/api/v1/chat/turn",
            headers={"X-Internal-Service-Token": "unit-test-secret"},
            json={
                "message": prompt,
                "preferred_provider": "auto",
                "reference_date": "2026-12-26",
                "permitted_tools": tools,
            },
        )
        assert r.status_code == 200
        tc = r.json()["tool_calls"][0]
        assert tc["tool_name"] == exp_tool
        assert tc["arguments"].get(check_key) == check_val

    # 5. Client Details, Unpaid Jobs, Remaining Reports, Maintance Recode Add, Multi-day Job Create & Job Update
    ext_cases = (
        ("Murugan unpaid jobs list", "get_client_details", "customerName", "Murugan"),
        ("Murugan client details", "get_client_details", "customerName", "Murugan"),
        ("client not paid list", "get_client_details", "unpaidOnly", True),
        ("financial report", "get_reports_summary", "reportType", "financial"),
        ("ai training report", "get_ai_training_report", "days", 30),
        ("maintance recode add TN56 oil change", "create_maintenance_reading", "vehicleNumber", "TN56"),
        ("maintance recode add 5 kalappai service reading 200 next 500", "create_maintenance_reading", "implementName", "5 kalappai"),
        ("Create job for Murugan TN56 3 days 8 hours rate 1000", "create_job", "numberOfDays", 3),
        ("Update JOB-0005 add 2 days", "update_job", "addDays", 2),
    )
    for prompt, exp_tool, check_key, check_val in ext_cases:
        r = client.post(
            "/api/v1/chat/turn",
            headers={"X-Internal-Service-Token": "unit-test-secret"},
            json={
                "message": prompt,
                "preferred_provider": "auto",
                "reference_date": "2026-12-26",
                "permitted_tools": tools,
            },
        )
        assert r.status_code == 200
        tc = r.json()["tool_calls"][0]
        assert tc["tool_name"] == exp_tool
        assert tc["arguments"].get(check_key) == check_val

    # 6. Local 0-token formatters for Client Statement + Unpaid Jobs and AI Training Report
    cl_fmt = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "Murugan client details",
            "preferred_provider": "local-inbuilt",
            "reference_date": "2026-12-26",
            "permitted_tools": tools,
            "tool_round_outputs": [
                {
                    "call_id": "local_inbuilt_1",
                    "tool_name": "get_client_details",
                    "succeeded": True,
                    "output_json": (
                        '{"ClientProfile":{"UserId":12,"Name":"Murugan","PhoneNo":"9876543210","Address":"Pollachi"},'
                        '"TotalJobs":2,"UnpaidJobsCount":1,"TotalBilled":10000,"TotalPaid":4000,"TotalPendingBalance":6000,'
                        '"UnpaidJobs":[{"JobId":5,"JobKey":"JOB-0005","JobStartDate":"2026-12-26","JobStatusLabel":"Completed","TotalAmount":6000,"PaidAmount":0,"BalanceAmount":6000}]}'
                    ),
                }
            ],
        },
    )
    assert cl_fmt.status_code == 200
    assert "Pollachi" in cl_fmt.json()["reply"]
    assert "JOB-0005" in cl_fmt.json()["reply"]
    assert "₹6,000.00" in cl_fmt.json()["reply"]

    tr_fmt = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "ai training report",
            "preferred_provider": "local-inbuilt",
            "reference_date": "2026-12-26",
            "permitted_tools": tools,
            "tool_round_outputs": [
                {
                    "call_id": "local_inbuilt_1",
                    "tool_name": "get_ai_training_report",
                    "succeeded": True,
                    "output_json": (
                        '{"ReportType":"ai_training_report","WindowDays":30,"TotalAiRequests":25,'
                        '"ZeroTokenLocalCalls":18,"TotalTokens":1200,"TotalEstimatedCostUsd":0.0012,'
                        '"ApprovedTrainingRules":6,"LocalSkillRecipes":4,"LocalStaticQaRules":2,"PendingReviewCount":1}'
                    ),
                }
            ],
        },
    )
    assert tr_fmt.status_code == 200
    assert "Zero-Token Local Calls:** 18" in tr_fmt.json()["reply"]
    assert cloud_stub.calls == 0


def test_zero_token_calculations_formulas_routing_and_formatting(tmp_path: Path) -> None:
    """Maintenance, Expense, Salary pro-ration, and Profit calculations execute with 0 cloud tokens."""
    cloud_stub = _CountingCloudStub()
    settings = Settings(
        _env_file=None,
        TRAMSAI_INTERNAL_KEY="unit-test-secret",
        APPROVED_DOCS_DIR=str(tmp_path),
        ENABLE_INBUILT_LOCAL_AI=True,
        ALLOW_MOCK_LLM_FOR_TESTS=True,
    )
    app = create_app(settings_override=settings, extra_providers={"gemini": cloud_stub})
    client = TestClient(app)

    tools = [
        {"name": "get_salary_calculation", "description": "Salary calc", "is_write": False, "is_destructive": False, "menu_key": "financials", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "get_expense_and_profit_calculation", "description": "Expense & profit calc", "is_write": False, "is_destructive": False, "menu_key": "expenses", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "get_maintenance_due_calculation", "description": "Maintenance due calc", "is_write": False, "is_destructive": False, "menu_key": "maintenance", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
    ]

    # 1. Standalone 0-token formulas (no DB call required)
    formula_cases = (
        (
            "Calculate monthly 30000 with 5 daily days at 800 rate and 500 bata 1000 advance",
            ("trams-inbuilt-calculator", "₹25,000.00", "₹4,000.00", "₹28,500.00"),
        ),
        (
            "Calculate maintenance due current 14850 next 15000",
            ("trams-inbuilt-calculator", "150", "Due Soon"),
        ),
        (
            "Calculate profit revenue 25000 expense 6500 salary 3000",
            ("trams-inbuilt-calculator", "₹15,500.00", "62.0%"),
        ),
        (
            "Calculate cost 5 hours rate 1200 waiting 2 hours 200",
            ("trams-inbuilt-calculator", "₹6,000.00", "₹400.00", "₹6,400.00"),
        ),
    )
    for prompt, expected_tokens in formula_cases:
        r = client.post(
            "/api/v1/chat/turn",
            headers={"X-Internal-Service-Token": "unit-test-secret"},
            json={
                "message": prompt,
                "preferred_provider": "auto",
                "reference_date": "2026-12-26",
                "permitted_tools": tools,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "final_answer"
        assert body["usage"]["model_name"] == expected_tokens[0]
        assert body["usage"]["total_tokens"] == 0
        for fragment in expected_tokens[1:]:
            assert fragment in body["reply"]

    # 2. Live PostgreSQL calculation routing (0 cloud tokens)
    routing_cases = (
        ("Calculate Ravi salary for dec 2026", "get_salary_calculation", "staffName", "Ravi"),
        ("TN56 maintenance due calculation", "get_maintenance_due_calculation", "vehicleNumber", "TN56"),
        ("Calculate expense and net profit this month", "get_expense_and_profit_calculation", "fromDate", "2026-12-01"),
    )
    for prompt, exp_tool, check_key, check_val in routing_cases:
        r = client.post(
            "/api/v1/chat/turn",
            headers={"X-Internal-Service-Token": "unit-test-secret"},
            json={
                "message": prompt,
                "preferred_provider": "auto",
                "reference_date": "2026-12-26",
                "permitted_tools": tools,
            },
        )
        assert r.status_code == 200
        tc = r.json()["tool_calls"][0]
        assert tc["tool_name"] == exp_tool
        assert tc["arguments"].get(check_key) == check_val

    # 3. Local 0-token formatters for all 4 calculation CalcTypes
    fmt_cases = (
        (
            "get_salary_calculation",
            '{"CalcType":"salary_calculation","UserId":5,"UserName":"Ravi","Year":2026,"Month":12,"DaysInMonth":31,"MonthlyFixedBase":31000,"DailyWageOverrideDays":5,"EffectiveMonthlyDays":26,"ProratedMonthlyPay":26000,"DailyWageEarned":4000,"OtherJobWagesEarned":0,"BataTotal":500,"GrossCalculatedPay":30500,"SalaryPaid":10000,"BonusPaid":0,"IncentivesPaid":0,"NetDeductions":500,"NetBalanceDue":20000,"UnsettledJobsCount":1,"UnsettledPendingAmount":1200}',
            ("Salary Calculation — Ravi", "₹26,000.00", "₹20,000.00"),
        ),
        (
            "get_salary_calculation",
            '{"CalcType":"fleet_salary_calculation","Year":2026,"Month":12,"StaffCount":2,"TotalEarnedWages":45000,"TotalPaidSalaryAndBonuses":20000,"TotalIncentives":1000,"TotalDeductions":500,"TotalUnsettledJobWages":24500,"Items":[{"DriverName":"Ravi","TotalEarnedWages":30000,"TotalPaidSalaryAndBonuses":15000,"TotalDeductions":500}]}',
            ("Fleet Payroll Calculation", "₹45,000.00", "Ravi"),
        ),
        (
            "get_expense_and_profit_calculation",
            '{"CalcType":"expense_and_profit_calculation","VehicleNumber":"TN561234","ExpenseCount":3,"TotalExpenseAmount":4200,"FuelExpenseTotal":1800,"MaintenanceExpenseTotal":2400,"OtherExpenseTotal":0,"TotalJobRevenue":15000,"TotalCollectedPayments":12000,"PendingReceivables":3000,"CrewPayrollNetPaid":2000,"NetOperatingProfit":8800,"ByCategory":[{"Category":"Maintenance","Total":2400}]}',
            ("TN561234", "₹4,200.00", "₹8,800.00"),
        ),
        (
            "get_maintenance_due_calculation",
            '{"CalcType":"maintenance_due_calculation","TotalMaintenanceRecords":1,"OverdueCount":1,"DueSoonCount":0,"TotalMaintenanceExpenseCost":2400,"Items":[{"AssetLabel":"TN561234","MaintenanceName":"Engine Service","AlertStatus":"OVERDUE","CurrentMeter":14000,"NextServiceReading":13500,"RemainingUnits":-500}]}',
            ("OVERDUE", "-500 left", "₹2,400.00"),
        ),
    )
    for tool_name, output_json, expected_frags in fmt_cases:
        resp = client.post(
            "/api/v1/chat/turn",
            headers={"X-Internal-Service-Token": "unit-test-secret"},
            json={
                "message": "calculate",
                "preferred_provider": "local-inbuilt",
                "reference_date": "2026-12-26",
                "permitted_tools": tools,
                "tool_round_outputs": [
                    {
                        "call_id": "local_inbuilt_1",
                        "tool_name": tool_name,
                        "succeeded": True,
                        "output_json": output_json,
                    }
                ],
            },
        )
        assert resp.status_code == 200
        reply = resp.json()["reply"]
        for frag in expected_frags:
            assert frag in reply

    assert cloud_stub.calls == 0


def test_unified_cross_table_report_routing_filters_and_formatting(tmp_path: Path) -> None:
    """Joined cross-table report routing with particular filters & formatting runs at 0 cloud tokens."""
    cloud_stub = _CountingCloudStub()
    settings = Settings(
        _env_file=None,
        TRAMSAI_INTERNAL_KEY="unit-test-secret",
        APPROVED_DOCS_DIR=str(tmp_path),
        ENABLE_INBUILT_LOCAL_AI=True,
        ALLOW_MOCK_LLM_FOR_TESTS=True,
    )
    app = create_app(settings_override=settings, extra_providers={"gemini": cloud_stub})
    client = TestClient(app)

    tools = [
        {"name": "query_unified_report", "description": "Joined report", "is_write": False, "is_destructive": False, "menu_key": "reports", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "get_reports_summary", "description": "Summary report", "is_write": False, "is_destructive": False, "menu_key": "reports", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "get_ai_training_report", "description": "AI training report", "is_write": False, "is_destructive": False, "menu_key": "ai_usage", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
    ]

    # 1. Cross-table multi-filter prompts route cleanly to query_unified_report
    joined_cases = (
        (
            "Full joined report for TN56 tractor kalappai implement dec 2026",
            {
                "reportType": "comprehensive",
                "vehicleNumber": "TN56",
                "vehicleTypeName": "Tractor",
                "implementCategory": "kalappai",
                "fromDate": "2026-12-01",
                "toDate": "2026-12-31",
            },
        ),
        (
            "Show unpaid jobs report for client Murugan driver Ravi UPI by client",
            {
                "reportType": "unpaid",
                "groupBy": "client",
                "customerName": "Murugan",
                "crewName": "Ravi",
                "paymentStatus": "unpaid",
                "paymentMode": "UPI",
            },
        ),
        (
            "Custom vehicle wise profit and maintenance report from 2026-12-01 to 2026-12-26",
            {
                "reportType": "profit",
                "groupBy": "vehicle",
                "fromDate": "2026-12-01",
                "toDate": "2026-12-26",
            },
        ),
        (
            "Implement wise report for 5KA001",
            {
                "reportType": "implement",
                "groupBy": "implement",
                "implementName": "5KA001",
            },
        ),
    )
    for prompt, expected_args in joined_cases:
        resp = client.post(
            "/api/v1/chat/turn",
            headers={"X-Internal-Service-Token": "unit-test-secret"},
            json={
                "message": prompt,
                "preferred_provider": "auto",
                "reference_date": "2026-12-26",
                "permitted_tools": tools,
            },
        )
        assert resp.status_code == 200
        tc = resp.json()["tool_calls"][0]
        assert tc["tool_name"] == "query_unified_report", f"{prompt} -> {tc}"
        for k, v in expected_args.items():
            assert tc["arguments"].get(k) == v, f"{prompt}: {k} expected {v}, got {tc['arguments']}"

    # 2. Legacy simple single-report phrases still keep existing shortcuts
    for prompt, exp_tool in (("financial report", "get_reports_summary"), ("ai training report", "get_ai_training_report")):
        resp = client.post(
            "/api/v1/chat/turn",
            headers={"X-Internal-Service-Token": "unit-test-secret"},
            json={
                "message": prompt,
                "preferred_provider": "auto",
                "reference_date": "2026-12-26",
                "permitted_tools": tools,
            },
        )
        assert resp.status_code == 200
        assert resp.json()["tool_calls"][0]["tool_name"] == exp_tool

    # 3. Local 0-token formatter renders unified joined report sections & totals
    fmt_resp = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "joined report",
            "preferred_provider": "local-inbuilt",
            "reference_date": "2026-12-26",
            "permitted_tools": tools,
            "tool_round_outputs": [
                {
                    "call_id": "local_inbuilt_1",
                    "tool_name": "query_unified_report",
                    "succeeded": True,
                    "output_json": (
                        '{"CalcType":"unified_cross_table_report","ReportType":"comprehensive","GroupBy":"vehicle","Scope":"Alpha Transport",'
                        '"AppliedFilters":{"Vehicle":"TN561234","ImplementCategory":"kalappai"},'
                        '"Totals":{"TotalJobsCount":2,"UnpaidJobsCount":1,"TotalExpensesCount":2,"TotalMaintenanceCount":1,"OverdueMaintenanceCount":1,'
                        '"TotalPayrollTalliesCount":1,"TotalBilled":22000,"TotalCollected":14000,"TotalPendingBalance":8000,"TotalExpenses":4200,"TotalPayrollPaid":1700,"NetOperatingProfit":16100},'
                        '"GroupedSummaries":[{"GroupKey":"TN561234","JobsCount":1,"TotalBilled":12000,"PendingBalance":8000,"TotalExpenses":4200,"MaintenanceCount":1,"NetAmount":7800}],'
                        '"JobRows":[{"JobKey":"JOB-6001","JobStartDate":"2026-12-24","CustomerName":"Selvam Farms","Vehicles":["TN561234"],"Implements":["5 kalappai"],"CrewMembers":["Ravi Driver (Driver)"],"TotalAmount":12000,"BalanceAmount":8000}],'
                        '"ExpenseRows":[{"ExpenseDate":"2026-12-24","Title":"Tractor Oil Change","CategoryName":"Maintenance","VehicleNumber":"TN561234","PaymentMode":"UPI","Amount":2400}],'
                        '"MaintenanceRows":[{"ServiceDate":"2026-12-24","AssetLabel":"TN561234","MaintenanceTypeName":"Oil Change","AlertStatus":"OVERDUE","LinkedExpenseCost":2400}],'
                        '"PayrollRows":[{"StaffName":"Ravi Driver","RoleName":"Driver","TransactionType":"Salary","Amount":1500,"JobKey":"JOB-6001"}]}'
                    ),
                }
            ],
        },
    )
    assert fmt_resp.status_code == 200
    txt = fmt_resp.json()["reply"]
    assert "Summary Report by Vehicle" in txt
    assert "Alpha Transport" not in txt
    assert "Joined" not in txt
    assert "₹22,000.00" in txt
    assert "₹16,100.00" in txt
    assert "JOB-6001" in txt
    assert "Tractor Oil Change" in txt
    assert "OVERDUE" in txt
    assert "Ravi Driver" in txt
    assert cloud_stub.calls == 0


def test_normal_people_casual_shorthand_entries_and_queries_zero_token(tmp_path: Path) -> None:
    """Everyday casual user entries & questions work instantaneously without formal command verbs."""
    cloud_stub = _CountingCloudStub()
    settings = Settings(
        _env_file=None,
        TRAMSAI_INTERNAL_KEY="unit-test-secret",
        APPROVED_DOCS_DIR=str(tmp_path),
        ENABLE_INBUILT_LOCAL_AI=True,
        ALLOW_MOCK_LLM_FOR_TESTS=True,
    )
    app = create_app(settings_override=settings, extra_providers={"gemini": cloud_stub})
    client = TestClient(app)

    tools = [
        {"name": "create_expense", "description": "Add expense", "is_write": True, "is_destructive": False, "menu_key": "expenses", "required_action": "Create", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "record_job_payment", "description": "Record payment", "is_write": True, "is_destructive": False, "menu_key": "job_payments", "required_action": "Create", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "settle_crew_payout", "description": "Crew payout", "is_write": True, "is_destructive": False, "menu_key": "financials", "required_action": "Create", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "create_job", "description": "Create job", "is_write": True, "is_destructive": False, "menu_key": "jobs", "required_action": "Create", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "create_maintenance_reading", "description": "Add maintenance", "is_write": True, "is_destructive": False, "menu_key": "maintenance", "required_action": "Create", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "update_vehicle_meter_reading", "description": "Update meter", "is_write": True, "is_destructive": False, "menu_key": "vehicles", "required_action": "Edit", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "create_user", "description": "Add user", "is_write": True, "is_destructive": False, "menu_key": "settings", "required_action": "Create", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "get_client_details", "description": "Client details", "is_write": False, "is_destructive": False, "menu_key": "jobs", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "search_expenses", "description": "Search expenses", "is_write": False, "is_destructive": False, "menu_key": "expenses", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
    ]

    casual_cases = (
        ("Diesel 2500 TN56 UPI", "create_expense", {"title": "Diesel", "amount": 2500, "paymentMode": "UPI", "vehicleNumber": "TN56"}),
        ("Toll 350 cash", "create_expense", {"title": "Toll", "amount": 350, "paymentMode": "Cash"}),
        ("TN56 oil 800 cash", "create_expense", {"title": "Engine Oil", "amount": 800, "paymentMode": "Cash", "vehicleNumber": "TN56"}),
        ("Murugan 5000 kodutharu UPI", "record_job_payment", {"customerName": "Murugan", "collectedAmount": 5000, "paymentType": "UPI"}),
        ("Ravi advance 1000", "settle_crew_payout", {"crewName": "Ravi", "amount": 1000, "transactionType": "Withdrawal"}),
        ("Murugan TN56 4 hours 1200", "create_job", {"customerName": "Murugan", "vehicleNumber": "TN56", "quantity": 4, "ratePerUnit": 1200}),
        ("TN56 oil change", "create_maintenance_reading", {"vehicleNumber": "TN56", "maintenanceTypeName": "Oil Change"}),
        ("TN56 14850 km", "update_vehicle_meter_reading", {"vehicleNumber": "TN56", "readingValue": 14850}),
        ("Client Murugan 9876543210", "create_user", {"name": "Murugan", "roleName": "Client/Customer", "phoneNo": "9876543210"}),
        ("Murugan balance evlo?", "get_client_details", {"customerName": "Murugan", "unpaidOnly": True}),
        ("Diesel expense evlo?", "search_expenses", {"query": "diesel"}),
    )

    for prompt, exp_tool, exp_args in casual_cases:
        resp = client.post(
            "/api/v1/chat/turn",
            headers={"X-Internal-Service-Token": "unit-test-secret"},
            json={
                "message": prompt,
                "preferred_provider": "auto",
                "reference_date": "2026-12-26",
                "permitted_tools": tools,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "tool_calls", f"{prompt} -> {data}"
        tc = data["tool_calls"][0]
        assert tc["tool_name"] == exp_tool, f"{prompt}: expected {exp_tool}, got {tc}"
        for k, v in exp_args.items():
            assert tc["arguments"].get(k) == v, f"{prompt}: {k} expected {v}, got {tc['arguments']}"

    assert cloud_stub.calls == 0


def test_rate_card_lookup_vs_create_routing_and_formatting(tmp_path: Path) -> None:
    """Asking about a vehicle's rate card routes to search_rate_cards (with vehicleNumber) instead of create intake."""
    cloud_stub = _CountingCloudStub()
    settings = Settings(
        _env_file=None,
        TRAMSAI_INTERNAL_KEY="unit-test-secret",
        APPROVED_DOCS_DIR=str(tmp_path),
        ENABLE_INBUILT_LOCAL_AI=True,
        ALLOW_MOCK_LLM_FOR_TESTS=True,
    )
    app = create_app(settings_override=settings, extra_providers={"gemini": cloud_stub})
    client = TestClient(app)

    tools = [
        {"name": "search_vehicles", "description": "Search vehicles", "is_write": False, "is_destructive": False, "menu_key": "vehicles", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "search_rate_cards", "description": "Search rate cards", "is_write": False, "is_destructive": False, "menu_key": "rate_cards", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "create_rate_card", "description": "Create rate card", "is_write": True, "is_destructive": False, "menu_key": "rate_cards", "required_action": "Create", "parameters_schema": {"type": "object", "properties": {}}},
    ]

    lookup_cases = (
        ("vevhicel list", "search_vehicles", {}),
        ("TN36AZ5470 — Ashok Leyland (Lorry) rate card", "search_rate_cards", {"vehicleNumber": "TN36AZ5470", "query": "TN36AZ5470"}),
        ("TN36AZ5470 — Ashok Leyland (Lorry) rate card have give that details", "search_rate_cards", {"vehicleNumber": "TN36AZ5470", "query": "TN36AZ5470"}),
        ("TN36AZ5470 — Ashok Leyland (Lorry) this vevhicel rate card list", "search_rate_cards", {"vehicleNumber": "TN36AZ5470", "query": "TN36AZ5470"}),
        ("Lorry rate card", "search_rate_cards", {"query": "Lorry"}),
        ("5 kalappai rate card", "search_rate_cards", {"query": "5 kalappai"}),
        ("rate card list", "search_rate_cards", {}),
    )

    for prompt, exp_tool, exp_args in lookup_cases:
        resp = client.post(
            "/api/v1/chat/turn",
            headers={"X-Internal-Service-Token": "unit-test-secret"},
            json={
                "message": prompt,
                "preferred_provider": "auto",
                "reference_date": "2026-12-28",
                "permitted_tools": tools,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "tool_calls", f"{prompt} -> {data}"
        tc = data["tool_calls"][0]
        assert tc["tool_name"] == exp_tool
        for k, v in exp_args.items():
            assert tc["arguments"].get(k) == v, f"{prompt}: {k} -> {tc['arguments']}"

    # Explicit create intent / numeric rate specs STILL route to create_rate_card
    create_prompt = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "add rate card",
            "preferred_provider": "auto",
            "reference_date": "2026-12-28",
            "permitted_tools": tools,
        },
    )
    assert create_prompt.status_code == 200
    assert create_prompt.json()["status"] == "clarification"
    assert "To add a new rate card" in create_prompt.json()["reply"]

    create_spec = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "add rate card TN36AZ5470 Hours 1500",
            "preferred_provider": "auto",
            "reference_date": "2026-12-28",
            "permitted_tools": tools,
        },
    )
    assert create_spec.status_code == 200
    assert create_spec.json()["status"] == "tool_calls"
    assert create_spec.json()["tool_calls"][0]["tool_name"] == "create_rate_card"
    assert create_spec.json()["tool_calls"][0]["arguments"]["vehicleNumber"] == "TN36AZ5470"

    # Formatter renders clear empty message when no rate card matches TN36AZ5470 (Lorry)
    empty_fmt = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "TN36AZ5470 rate card",
            "preferred_provider": "local-inbuilt",
            "reference_date": "2026-12-28",
            "permitted_tools": tools,
            "tool_round_outputs": [
                {
                    "call_id": "local_inbuilt_1",
                    "tool_name": "search_rate_cards",
                    "succeeded": True,
                    "output_json": '{"Items":[],"TotalCount":0,"Message":"No rate card matched vehicle TN36AZ5470 (Ashok Leyland · Type: Lorry)."}',
                }
            ],
        },
    )
    assert empty_fmt.status_code == 200
    assert "No rate card matched vehicle TN36AZ5470" in empty_fmt.json()["reply"]
    assert cloud_stub.calls == 0


def test_all_modules_question_and_lookup_routing_zero_token(tmp_path: Path) -> None:
    """Comprehensive check across every TRAMS module: questions & 'give details' route cleanly to filtered READ tools."""
    cloud_stub = _CountingCloudStub()
    settings = Settings(
        _env_file=None,
        TRAMSAI_INTERNAL_KEY="unit-test-secret",
        APPROVED_DOCS_DIR=str(tmp_path),
        ENABLE_INBUILT_LOCAL_AI=True,
        ALLOW_MOCK_LLM_FOR_TESTS=True,
    )
    app = create_app(settings_override=settings, extra_providers={"gemini": cloud_stub})
    client = TestClient(app)

    tools = [
        {"name": "search_vehicles", "description": "Search vehicles", "is_write": False, "is_destructive": False, "menu_key": "vehicles", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "search_vehicle_masters", "description": "Vehicle masters", "is_write": False, "is_destructive": False, "menu_key": "vehicles", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "search_implements", "description": "Implements", "is_write": False, "is_destructive": False, "menu_key": "implements", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "search_rate_cards", "description": "Rate cards", "is_write": False, "is_destructive": False, "menu_key": "rate_cards", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "search_waiting_charges", "description": "Waiting charges", "is_write": False, "is_destructive": False, "menu_key": "waiting_charges", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "search_jobs", "description": "Jobs", "is_write": False, "is_destructive": False, "menu_key": "jobs", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "search_job_payments", "description": "Job payments", "is_write": False, "is_destructive": False, "menu_key": "job_payments", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "get_client_details", "description": "Client details", "is_write": False, "is_destructive": False, "menu_key": "jobs", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "search_expenses", "description": "Expenses", "is_write": False, "is_destructive": False, "menu_key": "expenses", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "get_expense_summary", "description": "Expense summary", "is_write": False, "is_destructive": False, "menu_key": "expenses", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "search_expense_categories", "description": "Expense categories", "is_write": False, "is_destructive": False, "menu_key": "expenses", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "get_maintenance_records", "description": "Maintenance records", "is_write": False, "is_destructive": False, "menu_key": "maintenance", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "search_maintenance_types", "description": "Maintenance types", "is_write": False, "is_destructive": False, "menu_key": "maintenance", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "search_drivers", "description": "Drivers", "is_write": False, "is_destructive": False, "menu_key": "drivers", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "search_users", "description": "Users", "is_write": False, "is_destructive": False, "menu_key": "settings", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "search_roles", "description": "Roles", "is_write": False, "is_destructive": False, "menu_key": "settings", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "search_salary_configs", "description": "Salary configs", "is_write": False, "is_destructive": False, "menu_key": "salary_configs", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "search_payroll_tallies", "description": "Payroll tallies", "is_write": False, "is_destructive": False, "menu_key": "financials", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "search_bank_accounts", "description": "Bank accounts", "is_write": False, "is_destructive": False, "menu_key": "bank_accounts", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "get_unsettled_crew", "description": "Unsettled crew", "is_write": False, "is_destructive": False, "menu_key": "financials", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "search_organizations", "description": "Organizations", "is_write": False, "is_destructive": False, "menu_key": "organizations", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "create_expense", "description": "Create expense", "is_write": True, "is_destructive": False, "menu_key": "expenses", "required_action": "Create", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "create_salary_config", "description": "Create salary config", "is_write": True, "is_destructive": False, "menu_key": "salary_configs", "required_action": "Create", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "record_job_payment", "description": "Record payment", "is_write": True, "is_destructive": False, "menu_key": "job_payments", "required_action": "Create", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "update_job", "description": "Update job", "is_write": True, "is_destructive": False, "menu_key": "jobs", "required_action": "Edit", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "create_user", "description": "Create user", "is_write": True, "is_destructive": False, "menu_key": "settings", "required_action": "Create", "parameters_schema": {"type": "object", "properties": {}}},
    ]

    cases = (
        ("Lorry vehicle details", "search_vehicles", {"query": "Lorry"}),
        ("5KA001 — 5 kalappai", "search_implements", {"query": "5KA001"}),
        ("implement master list", "search_implements", {"kind": "masters"}),
        ("vehicle brands list", "search_vehicle_masters", {"masterType": "brands"}),
        ("JOB-0005 hours details?", "search_jobs", {"query": "JOB-0005"}),
        ("JOB-0005 payment give details", "search_job_payments", {"query": "JOB-0005"}),
        ("JOB-0005 waiting charges list", "search_waiting_charges", {"query": "JOB-0005"}),
        ("TN36AB8461 diesel?", "search_expenses", {"query": "TN36AB8461"}),
        ("expense categories list", "search_expense_categories", {}),
        ("maintenance types list", "search_maintenance_types", {}),
        ("TN36AB8461 maintenance give details", "get_maintenance_records", {"query": "TN36AB8461"}),
        ("Ravi driver give details", "search_drivers", {"query": "Ravi"}),
        ("Ravi salary config give details", "search_salary_configs", {"query": "Ravi"}),
        ("Ravi payout history", "search_payroll_tallies", {"query": "Ravi"}),
        ("Ravi bank account details", "search_bank_accounts", {"query": "Ravi"}),
        ("Owner role list", "search_users", {"roleName": "Owner"}),
        ("organizations list", "search_organizations", {}),
        ("unsettled crew wages", "get_unsettled_crew", {}),
    )

    for prompt, exp_tool, exp_args in cases:
        resp = client.post(
            "/api/v1/chat/turn",
            headers={"X-Internal-Service-Token": "unit-test-secret"},
            json={
                "message": prompt,
                "preferred_provider": "auto",
                "reference_date": "2026-12-28",
                "permitted_tools": tools,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "tool_calls", f"{prompt} -> {data}"
        tc = data["tool_calls"][0]
        assert tc["tool_name"] == exp_tool, f"{prompt}: expected {exp_tool}, got {tc}"
        for k, v in exp_args.items():
            assert tc["arguments"].get(k) == v, f"{prompt}: {k} expected {v}, got {tc['arguments']}"

    assert cloud_stub.calls == 0


def test_advanced_training_dates_typos_context_and_formulas(tmp_path: Path) -> None:
    """Tests relative dates, Tanglish spelling typos, multi-turn 'this vehicle' context, and extended math formulas."""
    cloud_stub = _CountingCloudStub()
    settings = Settings(
        _env_file=None,
        TRAMSAI_INTERNAL_KEY="unit-test-secret",
        APPROVED_DOCS_DIR=str(tmp_path),
        ENABLE_INBUILT_LOCAL_AI=True,
        ALLOW_MOCK_LLM_FOR_TESTS=True,
    )
    app = create_app(settings_override=settings, extra_providers={"gemini": cloud_stub})
    client = TestClient(app)

    tools = [
        {"name": "search_expenses", "description": "Expenses", "is_write": False, "is_destructive": False, "menu_key": "expenses", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "search_rate_cards", "description": "Rate cards", "is_write": False, "is_destructive": False, "menu_key": "rate_cards", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "create_expense", "description": "Create expense", "is_write": True, "is_destructive": False, "menu_key": "expenses", "required_action": "Create", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "create_maintenance_reading", "description": "Maintenance", "is_write": True, "is_destructive": False, "menu_key": "maintenance", "required_action": "Create", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "get_salary_calculation", "description": "Salary calc", "is_write": False, "is_destructive": False, "menu_key": "financials", "required_action": "View", "parameters_schema": {"type": "object", "properties": {}}},
    ]

    # 1. Last month ("pona maasam") & day-before-yesterday ("mundhanaal") date resolution
    r_prev_month = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "pona maasam desiel expence evlo?",
            "preferred_provider": "auto",
            "reference_date": "2026-12-28",
            "permitted_tools": tools,
        },
    ).json()
    assert r_prev_month["tool_calls"][0]["tool_name"] == "search_expenses"
    assert r_prev_month["tool_calls"][0]["arguments"]["fromDate"] == "2026-11-01"
    assert r_prev_month["tool_calls"][0]["arguments"]["toDate"] == "2026-11-30"
    assert r_prev_month["tool_calls"][0]["arguments"]["query"] == "diesel"

    r_dby = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "mundhanaal desiel 1800 TN36AB8461 UPI",
            "preferred_provider": "auto",
            "reference_date": "2026-12-28",
            "permitted_tools": tools,
        },
    ).json()
    assert r_dby["tool_calls"][0]["tool_name"] == "create_expense"
    assert r_dby["tool_calls"][0]["arguments"]["expenseDate"] == "2026-12-26"
    assert r_dby["tool_calls"][0]["arguments"]["vehicleNumber"] == "TN36AB8461"

    # 2. Multi-turn context coreference ("rate card for this vehicle")
    r_ctx = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "rate card for this vehicle",
            "preferred_provider": "auto",
            "reference_date": "2026-12-28",
            "history": [
                {"role": "user", "content": "TN36AZ5470 — Ashok Leyland (Lorry)"},
                {"role": "assistant", "content": "Fleet Vehicles (1): TN36AZ5470 (Lorry)"},
            ],
            "permitted_tools": tools,
        },
    ).json()
    assert r_ctx["tool_calls"][0]["tool_name"] == "search_rate_cards"
    assert r_ctx["tool_calls"][0]["arguments"]["vehicleNumber"] == "TN36AZ5470"

    # 3. Extended standalone math formulas (mileage, % crew share, discount balance, worked-days salary)
    formula_expectations = (
        ("calculate 250 km 50 liters mileage rate 96", ("5 km/litre", "₹4,800.00", "₹19.20/km")),
        ("calculate job amount 8000 driver 20% 300 bata", ("₹1,600.00", "₹1,900.00")),
        ("calculate 6 hours rate 1200 waiting 300 discount 500 paid 5000", ("₹7,000.00", "₹2,000.00")),
        ("calculate monthly salary 15000 worked 24 days in 30 days", ("₹12,000.00",)),
    )
    for prompt, expected_snippets in formula_expectations:
        res = client.post(
            "/api/v1/chat/turn",
            headers={"X-Internal-Service-Token": "unit-test-secret"},
            json={
                "message": prompt,
                "preferred_provider": "auto",
                "reference_date": "2026-12-28",
                "permitted_tools": tools,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "final_answer"
        for snippet in expected_snippets:
            assert snippet in body["reply"], f"{prompt} missing {snippet}: {body['reply']}"

    assert cloud_stub.calls == 0


def test_job_missing_rate_followup_thermal_bill_ocr_and_attached_photo_zero_token(tmp_path: Path) -> None:
    """Tests multi-turn job rate follow-up, Indian fuel thermal slip OCR, and zero-token attached photo actions."""
    from app.ocr.local_bill_ocr import parse_trams_ocr_text

    cloud_stub = _CountingCloudStub()
    settings = Settings(
        _env_file=None,
        TRAMSAI_INTERNAL_KEY="unit-test-secret",
        APPROVED_DOCS_DIR=str(tmp_path),
        ENABLE_INBUILT_LOCAL_AI=True,
        ALLOW_MOCK_LLM_FOR_TESTS=True,
    )
    app = create_app(settings_override=settings, extra_providers={"gemini": cloud_stub})
    client = TestClient(app)

    tools = [
        {"name": "create_job", "description": "Create job", "is_write": True, "is_destructive": False, "menu_key": "jobs", "required_action": "Create", "parameters_schema": {"type": "object", "properties": {}}},
        {"name": "create_expense", "description": "Create expense", "is_write": True, "is_destructive": False, "menu_key": "expenses", "required_action": "Create", "parameters_schema": {"type": "object", "properties": {}}},
    ]

    # 1. Single-turn "Murugan TN36AZ5470 trip 1500" -> qty=1, unitType=Trip, ratePerUnit=1500
    r_trip = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "add job Murugan TN36AZ5470 trip 1500",
            "preferred_provider": "auto",
            "reference_date": "2026-12-28",
            "permitted_tools": tools,
        },
    ).json()
    assert r_trip["status"] == "tool_calls"
    assert r_trip["tool_calls"][0]["tool_name"] == "create_job"
    assert r_trip["tool_calls"][0]["arguments"]["quantity"] == 1
    assert r_trip["tool_calls"][0]["arguments"]["unitType"] == "Trip"
    assert r_trip["tool_calls"][0]["arguments"]["ratePerUnit"] == 1500

    # 2. Multi-turn follow-up: user initially omitted rate, .NET asked for trip rate, user replies "1500"
    r_followup = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "1500",
            "preferred_provider": "auto",
            "reference_date": "2026-12-28",
            "history": [
                {"role": "user", "content": "add job Murugan TN36AZ5470 1 trip"},
                {
                    "role": "assistant",
                    "content": "No rate card is configured for TN36AZ5470 (Trip). Before creating this job for Murugan (1 Trip), please enter the rate/amount per Trip (e.g. 1500) OR add a Rate Card first:",
                },
            ],
            "permitted_tools": tools,
        },
    ).json()
    assert r_followup["status"] == "tool_calls"
    assert r_followup["tool_calls"][0]["tool_name"] == "create_job"
    assert r_followup["tool_calls"][0]["arguments"]["customerName"] == "Murugan"
    assert r_followup["tool_calls"][0]["arguments"]["vehicleNumber"] == "TN36AZ5470"
    assert r_followup["tool_calls"][0]["arguments"]["unitType"] == "Trip"
    assert r_followup["tool_calls"][0]["arguments"]["ratePerUnit"] == 1500

    # 3. Indian petrol bunk thermal slip OCR ("SALE / VOL / 28.12.2026 / Veh No: TN 36 AB 8461 / IOCL")
    slip = parse_trams_ocr_text(
        "IOCL HIGHWAY FUEL STATION\nDATE: 28.12.2026\nVeh No: TN 36 AB 8461\nPRODUCT: XTRAMILE DIESEL\nVOL: 25.00 L\nRATE: 94.00\nSALE: Rs. 2350.00\nMODE: UPI",
        expected_kind="auto",
    )
    assert slip["meter_type"] == "expense_bill"
    assert slip["vendor_name"] == "IndianOil"
    assert slip["bill_date"] == "2026-12-28"
    assert slip["vehicle_hint"] == "TN36AB8461"
    assert slip["fuel_liters"] == 25.0
    assert slip["bill_amount"] == 2350.0
    assert slip["payment_mode"] == "UPI"

    # 4. Attached analyzed photo in chat triggers create_expense at 0 cloud tokens
    r_media = client.post(
        "/api/v1/chat/turn",
        headers={"X-Internal-Service-Token": "unit-test-secret"},
        json={
            "message": "save expense from this bill",
            "preferred_provider": "auto",
            "reference_date": "2026-12-28",
            "media_context": {
                "media_asset_id": 12,
                "asset_kind": "ExpenseBill",
                "extracted_summary": '{"MeterType":"expense_bill","DocumentTitle":"Diesel - IndianOil","BillAmount":2350,"BillDate":"2026-12-28","PaymentMode":"UPI","CategoryHint":"Fuel","MatchedVehicleNumber":"TN36AB8461","VendorName":"IndianOil"}',
                "raw_ocr_text": "",
                "injection_detected": False,
            },
            "permitted_tools": tools,
        },
    ).json()
    assert r_media["status"] == "tool_calls"
    assert r_media["tool_calls"][0]["tool_name"] == "create_expense"
    assert r_media["tool_calls"][0]["arguments"]["amount"] == 2350
    assert r_media["tool_calls"][0]["arguments"]["vehicleNumber"] == "TN36AB8461"
    assert cloud_stub.calls == 0
