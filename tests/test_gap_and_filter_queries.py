from app.language.normalizer import normalize_user_query
from app.orchestrator.inbuilt_solver import try_resolve_inbuilt
from app.schemas import AiChatTurnRequest, AiToolDefinition


def _make_tools() -> list[AiToolDefinition]:
    return [
        AiToolDefinition(name="query_unified_report", description="joined report", is_write=False, menu_key="reports", required_action="View"),
        AiToolDefinition(name="search_implements", description="search implements", is_write=False, menu_key="implements", required_action="View"),
        AiToolDefinition(name="search_vehicles", description="search vehicles", is_write=False, menu_key="vehicles", required_action="View"),
        AiToolDefinition(name="search_jobs", description="search jobs", is_write=False, menu_key="jobs", required_action="View"),
        AiToolDefinition(name="search_rate_cards", description="search rate cards", is_write=False, menu_key="rate_cards", required_action="View"),
        AiToolDefinition(name="get_client_details", description="client details", is_write=False, menu_key="jobs", required_action="View"),
    ]


def _run(msg: str):
    req = AiChatTurnRequest(
        message=msg,
        language="en",
        company_name="Demo Fleet",
        user_display_name="Owner",
        reference_date="2027-01-02",
        permitted_tools=_make_tools(),
    )
    return try_resolve_inbuilt(req, normalize_user_query(msg, "en", "2027-01-02"), [])


def test_unmapped_rate_card_implement_and_vehicle_lists() -> None:
    r1 = _run("implementation list give not maped the rate")
    assert r1 is not None and r1.status == "tool_calls"
    assert r1.tool_calls[0].tool_name == "query_unified_report"
    assert r1.tool_calls[0].arguments["gapType"] == "implements_without_rate"

    r2 = _run("vevical list without rate card")
    assert r2 is not None and r2.status == "tool_calls"
    assert r2.tool_calls[0].arguments["gapType"] == "vehicles_without_rate"


def test_unit_charge_assets_cancelled_jobs_and_client_unpaid_jobs() -> None:
    r_hr = _run("hr charge vevical or implemantation list")
    assert r_hr is not None and r_hr.status == "tool_calls"
    assert r_hr.tool_calls[0].arguments["gapType"] == "assets_by_rate_unit"
    assert r_hr.tool_calls[0].arguments["unitType"] == "Hours"

    r_cancel = _run("job cancle list")
    assert r_cancel is not None and r_cancel.status == "tool_calls"
    assert r_cancel.tool_calls[0].arguments["reportType"] == "jobs"
    assert r_cancel.tool_calls[0].arguments["jobStatus"] == "Cancelled"

    r_unpaid = _run("kavin client not pay job list")
    assert r_unpaid is not None and r_unpaid.status == "tool_calls"
    assert r_unpaid.tool_calls[0].arguments["paymentStatus"] == "unpaid"
    assert r_unpaid.tool_calls[0].arguments["customerName"].lower() == "kavin"


def test_operational_gap_queries() -> None:
    assert _run("idle vehicle list").tool_calls[0].arguments["gapType"] == "idle_vehicles"
    assert _run("unused implement list").tool_calls[0].arguments["gapType"] == "idle_implements"
    assert _run("vehicles without maintenance list").tool_calls[0].arguments["gapType"] == "vehicles_without_maintenance"
    assert _run("drivers without salary config").tool_calls[0].arguments["gapType"] == "drivers_without_salary_config"
    assert _run("expired license drivers list").tool_calls[0].arguments["gapType"] == "drivers_expiring_license"
    assert _run("jobs without driver").tool_calls[0].arguments["gapType"] == "jobs_without_crew"
    assert _run("expenses without vehicle").tool_calls[0].arguments["gapType"] == "expenses_without_asset"
    assert _run("inactive vehicle list").tool_calls[0].arguments["gapType"] == "inactive_assets"


def test_fuzzy_misspellings_and_clarification_chip_reentry() -> None:
    r_typo = _run("houly charg impl list")
    assert r_typo is not None and r_typo.status == "tool_calls"
    assert r_typo.tool_calls[0].arguments["gapType"] == "assets_by_rate_unit"
    assert r_typo.tool_calls[0].arguments["unitType"] == "Hours"

    r_pin = _run("Show unpaid jobs for customerId 12 client Kavin Kumar")
    assert r_pin is not None and r_pin.status == "tool_calls"
    assert r_pin.tool_calls[0].arguments["customerId"] == 12
    assert r_pin.tool_calls[0].arguments["paymentStatus"] == "unpaid"

    r_veh_pin = _run("Show report for vehicleId 5 (TN36AB8461)")
    assert r_veh_pin is not None and r_veh_pin.status == "tool_calls"
    assert r_veh_pin.tool_calls[0].arguments["vehicleId"] == 5


def test_clean_user_facing_gap_format_and_cloud_sanitizer() -> None:
    from app.orchestrator.chat_service import _sanitize_user_reply
    from app.orchestrator.local_learner import _format_single_tool_output
    from app.schemas import AiToolExecutionOutput

    raw_json = (
        '{"CalcType":"unified_cross_table_report","ReportType":"implements_without_rate","GroupBy":"none",'
        '"Scope":"Kavin","AppliedFilters":{"GapType":"implements_without_rate"},'
        '"GapSummaryNote":"Found 4 implement(s) with no active rate card mapped.",'
        '"GapRows":['
        '{"Category":"Implement (Rotavator)","CodeOrPlate":"IMP-0004","NameOrLabel":"Medium Rotavator","StatusLabel":"No Rate Card Mapped","Detail":"Own | Active"},'
        '{"Category":"Implement (Kalappai)","CodeOrPlate":"IMP-0007","NameOrLabel":"Spring Cultivator","StatusLabel":"No Rate Card Mapped","Detail":"Own | Active"}'
        ']}'
    )
    out = _format_single_tool_output(AiToolExecutionOutput(call_id="c1", tool_name="query_unified_report", succeeded=True, output_json=raw_json))
    assert "**Implements Without Rate Card (2)**" in out
    assert "IMP-0004" in out and "Rotavator" in out
    assert "IMP-0007" in out and "Kalappai" in out
    for forbidden in ("Joined", "Kavin", "GapType", "implements_without_rate", "Applied Filters", "Implement (", "No Rate Card Mapped"):
        assert forbidden not in out, f"Leaked '{forbidden}' in:\n{out}"

    noisy_cloud = (
        "**Joined Implements Without Rate Report — Kavin**\n"
        "- **Applied Filters:** GapType: `implements_without_rate`\n"
        "1. IMP-0004 — Medium Rotavator (Implement (Rotavator)) | Own | Active"
    )
    cleaned = _sanitize_user_reply(noisy_cloud, "Kavin", "implementation name give not maped the rate")
    assert "Joined" not in cleaned
    assert "Kavin" not in cleaned
    assert "GapType" not in cleaned
    assert "implements_without_rate" not in cleaned
    assert "(Rotavator)" in cleaned
    assert "Implement (" not in cleaned


