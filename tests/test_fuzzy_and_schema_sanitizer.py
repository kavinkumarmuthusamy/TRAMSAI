import asyncio

import pytest

from app.config import Settings
from app.language.fuzzy_corrector import correct_fleet_text
from app.language.normalizer import normalize_user_query
from app.orchestrator.inbuilt_solver import try_resolve_inbuilt
from app.orchestrator.local_learner import format_tool_outputs_locally
from app.providers.base import (
    AiProviderInterface,
    ProviderInvocationError,
    ProviderTurnResult,
    sanitize_schema_for_llm,
)
from app.providers.registry import ProviderRegistry, summarize_provider_error
from app.schemas import (
    AiChatTurnRequest,
    AiHistoryTurn,
    AiToolDefinition,
    AiToolExecutionOutput,
    AiUsageMetrics,
)


def _all_tools() -> list[AiToolDefinition]:
    names = [
        "search_vehicles",
        "search_vehicle_masters",
        "search_implements",
        "search_drivers",
        "search_customers",
        "get_client_details",
        "search_expenses",
        "get_expense_summary",
        "search_jobs",
        "search_rate_cards",
        "search_users",
        "search_roles",
        "get_maintenance_records",
        "search_entities",
    ]
    return [
        AiToolDefinition(
            name=n,
            description=f"Tool {n}",
            is_write=False,
            is_destructive=False,
            menu_key="vehicles",
            required_action="View",
            parameters_schema={"type": "object", "properties": {}},
        )
        for n in names
    ]


def _ask_inbuilt(message: str):
    lang = normalize_user_query(message, "auto", "2026-12-31")
    req = AiChatTurnRequest(
        message=message,
        language="auto",
        reference_date="2026-12-31",
        tenant_id=1,
        user_id=1,
        permitted_tools=_all_tools(),
    )
    return try_resolve_inbuilt(req, lang, [])


def test_sanitize_schema_injects_items_for_array_without_items() -> None:
    raw_schema = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "description": "List of implement cards",
            },
            "nested": {
                "type": "object",
                "properties": {
                    "tags": {"type": "array"},
                    "dates": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "required": ["items"],
    }
    cleaned = sanitize_schema_for_llm(raw_schema)
    assert cleaned["properties"]["items"]["items"] == {"type": "object"}
    assert cleaned["properties"]["nested"]["properties"]["tags"]["items"] == {"type": "object"}
    assert cleaned["properties"]["nested"]["properties"]["dates"]["items"] == {"type": "string"}


def test_summarize_provider_error_masks_raw_json_and_classifies() -> None:
    gemini_err = 'Gemini returned HTTP 400: { "error": { "code": 400, "message": "* GenerateContentRequest.tools[0].function_declarations[46].parameters" } }'
    openai_err = 'OpenAI (ChatGPT) returned HTTP 429: { "error": { "message": "You have no credits remaining." } }'
    claude_err = 'Claude returned HTTP 400: {"type":"error","error":{"type":"invalid_request_error","message":"Your credit balance is too low"}}'
    deepseek_err = 'DeepSeek returned HTTP 402: {"error":{"message":"Insufficient Balance (request_id: abc)"}}'

    assert summarize_provider_error(gemini_err) == "Request format error"
    assert summarize_provider_error(openai_err) == "Quota limit reached"
    assert summarize_provider_error(claude_err) == "Credits unavailable"
    assert summarize_provider_error(deepseek_err) == "Insufficient balance"
    for sample in (gemini_err, openai_err, claude_err, deepseek_err):
        summary = summarize_provider_error(sample)
        assert "{" not in summary
        assert "}" not in summary


def test_fuzzy_corrector_repairs_spelling_and_protects_names_and_codes() -> None:
    assert correct_fleet_text("list of vehical") == "list of vehicle"
    assert correct_fleet_text("vevical list") == "vehicle list"
    assert correct_fleet_text("vehicel detials") == "vehicle details"
    assert correct_fleet_text("implemantation list") == "implement list"
    assert correct_fleet_text("adtional acument") == "additional document"
    assert correct_fleet_text("brnd list") == "brand list"
    assert correct_fleet_text("clint murugan detials") == "client murugan details"
    assert correct_fleet_text("drivr ravi") == "driver ravi"
    assert correct_fleet_text("salry sumry") == "salary summary"
    assert correct_fleet_text("maintance recode") == "maintenance record"
    assert correct_fleet_text("red card") == "rate card"
    assert correct_fleet_text("our meter") == "hour meter"
    assert correct_fleet_text("color pie") == "kalappai"
    assert correct_fleet_text("we call list") == "vehicle list"
    assert correct_fleet_text("swarj tracter") == "Swaraj tractor"

    # Protect plates, codes, dates, URLs, and proper names
    preserved = correct_fleet_text(
        "TN36AT4609 Swaraj Mahindra Murugan Ravi Erode Coimbatore JOB-0005 5KA001 IMP-0003 2026-12-31 https://trams.app/x/vehical"
    )
    for token in (
        "TN36AT4609",
        "Swaraj",
        "Mahindra",
        "Murugan",
        "Ravi",
        "Erode",
        "Coimbatore",
        "JOB-0005",
        "5KA001",
        "IMP-0003",
        "2026-12-31",
        "https://trams.app/x/vehical",
    ):
        assert token in preserved


def test_inbuilt_solver_handles_typos_brands_clients_drivers_and_docs() -> None:
    for q in ("list of vehical", "vevical list", "vehicel details"):
        res = _ask_inbuilt(q)
        assert res is not None, q
        assert res.tool_calls[0].tool_name == "search_vehicles"
        assert res.tool_calls[0].arguments.get("query", "") == ""

    res_imp = _ask_inbuilt("implemantation list")
    assert res_imp is not None
    assert res_imp.tool_calls[0].tool_name == "search_implements"
    assert not res_imp.tool_calls[0].arguments.get("query")

    res_kal = _ask_inbuilt("kalapai implemantation")
    assert res_kal is not None
    assert res_kal.tool_calls[0].tool_name == "search_implements"
    assert "kalappai" in str(res_kal.tool_calls[0].arguments.get("query", "")).lower()

    for q, expected_brand in (
        ("swarj vehical", "Swaraj"),
        ("swaraj", "Swaraj"),
        ("mahidra tracter", "Mahindra"),
    ):
        res_b = _ask_inbuilt(q)
        assert res_b is not None, q
        assert res_b.tool_calls[0].tool_name == "search_vehicles"
        assert res_b.tool_calls[0].arguments.get("query") == expected_brand

    res_brnd = _ask_inbuilt("list of brnd")
    assert res_brnd is not None
    assert res_brnd.tool_calls[0].tool_name == "search_vehicle_masters"
    assert res_brnd.tool_calls[0].arguments.get("masterType") == "brands"

    res_cat = _ask_inbuilt("catgory list")
    assert res_cat is not None
    assert res_cat.tool_calls[0].tool_name == "search_vehicle_masters"
    assert res_cat.tool_calls[0].arguments.get("masterType") == "categories"

    res_cli = _ask_inbuilt("clint murugan detials")
    assert res_cli is not None
    assert res_cli.tool_calls[0].tool_name == "get_client_details"
    assert str(res_cli.tool_calls[0].arguments.get("customerName", "")).lower() == "murugan"

    res_cli_list = _ask_inbuilt("clint list")
    assert res_cli_list is not None
    assert res_cli_list.tool_calls[0].tool_name == "search_customers"
    assert not res_cli_list.tool_calls[0].arguments.get("query")

    for q in ("drivr ravi", "driver ravi details"):
        res_drv = _ask_inbuilt(q)
        assert res_drv is not None, q
        assert res_drv.tool_calls[0].tool_name == "search_drivers"
        assert str(res_drv.tool_calls[0].arguments.get("query", "")).lower() == "ravi"

    res_drv_list = _ask_inbuilt("list of drivr")
    assert res_drv_list is not None
    assert res_drv_list.tool_calls[0].tool_name == "search_drivers"
    assert not res_drv_list.tool_calls[0].arguments.get("query")

    res_doc = _ask_inbuilt("adtional acument")
    assert res_doc is not None
    assert res_doc.status == "final_answer"
    assert res_doc.usage.total_tokens == 0
    assert "Documents" in res_doc.reply

    res_doc_veh = _ask_inbuilt("adtional acument TN36AT4609")
    assert res_doc_veh is not None
    assert res_doc_veh.tool_calls[0].tool_name == "search_vehicles"
    assert res_doc_veh.tool_calls[0].arguments.get("query") == "TN36AT4609"


class _FailingProvider(AiProviderInterface):
    supports_vision = True
    supports_tools = True

    def __init__(self, key: str, name: str, err_msg: str) -> None:
        self.provider_key = key
        self.display_name = name
        self._err_msg = err_msg

    @property
    def model_name(self) -> str:
        return f"{self.provider_key}-test"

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
        raise ProviderInvocationError(self._err_msg)

    async def extract_meter_json(self, *, instruction_prompt: str, mime_type: str, image_base64: str):
        raise ProviderInvocationError(self._err_msg)


def test_complete_chat_with_failover_returns_clean_error_without_raw_json() -> None:
    settings = Settings(allow_mock_llm_for_tests=True, ai_auto_failover=True)
    registry = ProviderRegistry(
        settings,
        extra_providers={
            "gemini": _FailingProvider("gemini", "Gemini", 'Gemini returned HTTP 400: {"error":{"message":"function_declarations[46]"}}'),
            "openai": _FailingProvider("openai", "OpenAI (ChatGPT)", 'OpenAI returned HTTP 429: {"error":{"message":"You have no credits remaining."}}'),
        },
    )

    with pytest.raises(ProviderInvocationError) as exc_info:
        asyncio.run(
            registry.complete_chat_with_failover(
                preferred_provider="gemini",
                allow_failover=True,
                system_prompt="sys",
                user_message="hi",
                history=[],
                tools=[],
                tool_round_outputs=[],
            )
        )

    msg = str(exc_info.value)
    assert "{" not in msg
    assert "Request format error" in msg
    assert "Quota limit reached" in msg


def test_fuzzy_brand_and_client_entity_routing_and_formatting() -> None:
    # Brand spelling slips like saraj / sawraj normalize cleanly
    for q in ("saraj vehical", "sawraj vehicle", "swaraz tracter"):
        res = _ask_inbuilt(q)
        assert res is not None, q
        assert res.tool_calls[0].tool_name == "search_vehicles"
        assert res.tool_calls[0].arguments.get("query") == "Swaraj"

    res_brand = _ask_inbuilt("brnd saraj")
    assert res_brand is not None
    assert res_brand.tool_calls[0].tool_name == "search_vehicle_masters"
    assert res_brand.tool_calls[0].arguments.get("masterType") == "brands"
    assert res_brand.tool_calls[0].arguments.get("query") == "Swaraj"

    # Client name variations route cleanly without hardcoding personal names in Python
    for q, expected in (
        ("client kavinkumar", "kavinkumar"),
        ("clint kavein kumar", "kavein kumar"),
        ("client kavin", "kavin"),
        ("client kumar", "kumar"),
    ):
        res_c = _ask_inbuilt(q)
        assert res_c is not None, q
        assert res_c.tool_calls[0].tool_name == "get_client_details"
        assert str(res_c.tool_calls[0].arguments.get("customerName", "")).lower() == expected

    # Bare 1-3 word entity names route to dynamic server-side fuzzy search_entities
    for bare in ("kavinkumar", "kavein kumar", "kavin", "kumar"):
        res_e = _ask_inbuilt(bare)
        assert res_e is not None, bare
        assert res_e.tool_calls[0].tool_name == "search_entities"
        assert str(res_e.tool_calls[0].arguments.get("query", "")).lower() == bare

    # Greetings / stopwords must NOT trigger entity search
    for non_entity in ("hi", "hello", "thanks", "ok"):
        assert _ask_inbuilt(non_entity) is None, non_entity

    # Local formatter renders search_entities results cleanly
    lang = normalize_user_query("kavein kumar", "auto", "2026-12-31")
    req = AiChatTurnRequest(
        message="kavein kumar",
        language="auto",
        reference_date="2026-12-31",
        tenant_id=1,
        user_id=1,
        permitted_tools=_all_tools(),
        tool_round_outputs=[
            AiToolExecutionOutput(
                call_id="local_inbuilt_1",
                tool_name="search_entities",
                succeeded=True,
                output_json='{"Items":[{"Type":"Brand","Id":1,"Title":"Swaraj","Subtitle":"Active"},{"Type":"Client","Id":2,"Title":"Kavin Kumar","Subtitle":"9876543210"}],"TotalCount":2}',
            )
        ],
    )
    formatted = format_tool_outputs_locally(req, lang, [])
    assert "Brand: Swaraj" in formatted.reply
    assert "Client: Kavin Kumar" in formatted.reply
