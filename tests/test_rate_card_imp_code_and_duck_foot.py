from app.language.normalizer import normalize_user_query
from app.orchestrator.inbuilt_solver import try_resolve_inbuilt
from app.schemas import AiChatTurnRequest, AiToolDefinition


def _make_tools() -> list[AiToolDefinition]:
    return [
        AiToolDefinition(name="create_rate_card", description="create rate card", is_write=True, menu_key="rate_cards", required_action="Create"),
        AiToolDefinition(name="search_rate_cards", description="search rate cards", is_write=False, menu_key="rate_cards", required_action="View"),
        AiToolDefinition(name="create_job", description="create job", is_write=True, menu_key="jobs", required_action="Create"),
    ]


def test_rate_card_reads_imp_code_and_ignores_duck_foot_for_hours() -> None:
    msg = "IMP-0008 — 9 Tyne Rigid Duck Foot Cultivator use all tractor in same rate rs 900 / 1 hr"
    req = AiChatTurnRequest(
        message=msg,
        language="en",
        company_name="Demo Fleet",
        user_display_name="Owner",
        reference_date="2027-01-02",
        permitted_tools=_make_tools(),
    )
    res = try_resolve_inbuilt(req, normalize_user_query(msg, "en", "2027-01-02"), [])
    assert res is not None and res.status == "tool_calls"
    call = res.tool_calls[0]
    assert call.tool_name == "create_rate_card"
    assert call.arguments["implementName"] == "IMP-0008"
    assert call.arguments["vehicleTypeName"] == "Tractor"
    assert call.arguments["unitType"] == "Hours"
    assert call.arguments["ratePerUnit"] == 900


def test_rate_card_per_multi_hour_and_bare_implement_without_imp_code() -> None:
    msg1 = "Duck Foot Cultivator rs 1800 / 2 hrs"
    req1 = AiChatTurnRequest(
        message=msg1,
        language="en",
        company_name="Demo Fleet",
        user_display_name="Owner",
        reference_date="2027-01-02",
        permitted_tools=_make_tools(),
    )
    res1 = try_resolve_inbuilt(req1, normalize_user_query(msg1, "en", "2027-01-02"), [])
    assert res1 is not None and res1.status == "tool_calls"
    args1 = res1.tool_calls[0].arguments
    assert args1["unitType"] == "Hours"
    assert args1["ratePerUnit"] == 900
    assert "duck foot" in str(args1.get("implementName", "")).lower()

    msg2 = "Add rate card EQP-101 Hours 1000, Acre 1500, Waiting 200"
    req2 = AiChatTurnRequest(
        message=msg2,
        language="en",
        company_name="Demo Fleet",
        user_display_name="Owner",
        reference_date="2027-01-02",
        permitted_tools=_make_tools(),
    )
    res2 = try_resolve_inbuilt(req2, normalize_user_query(msg2, "en", "2027-01-02"), [])
    assert res2 is not None and res2.status == "tool_calls"
    args2 = res2.tool_calls[0].arguments
    assert args2["implementName"] == "EQP-101"
    assert args2["unitType"] == "Hours"
    assert args2["ratePerUnit"] == 1000
    assert args2["waitingChargePerHour"] == 200
    assert len(args2["rateItems"]) == 2
