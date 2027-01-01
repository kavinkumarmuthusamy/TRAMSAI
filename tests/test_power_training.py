from app.language.fuzzy_corrector import correct_fleet_text
from app.language.normalizer import normalize_user_query
from app.orchestrator.inbuilt_solver import try_resolve_inbuilt
from app.orchestrator.local_learner import try_resolve_locally
from app.schemas import (
    AiApprovedFeedbackHint,
    AiChatTurnRequest,
    AiHistoryTurn,
    AiToolDefinition,
)


def _tools() -> list[AiToolDefinition]:
    defs = [
        ("search_vehicles", False),
        ("search_vehicle_masters", False),
        ("search_implements", False),
        ("search_drivers", False),
        ("search_customers", False),
        ("get_client_details", False),
        ("search_expenses", False),
        ("get_expense_summary", False),
        ("search_jobs", False),
        ("search_job_payments", False),
        ("search_rate_cards", False),
        ("get_maintenance_records", False),
        ("get_reports_summary", False),
        ("query_unified_report", False),
        ("search_entities", False),
        ("create_implement", True),
        ("create_expense", True),
        ("create_job", True),
        ("update_job", True),
        ("create_rate_card", True),
        ("create_maintenance_reading", True),
    ]
    return [
        AiToolDefinition(
            name=n,
            description=n,
            is_write=w,
            menu_key="vehicles",
            required_action="Create" if w else "View",
            parameters_schema={"type": "object", "properties": {}},
        )
        for n, w in defs
    ]


def _ask(msg: str, history: list[AiHistoryTurn] | None = None, ref: str = "2026-12-31"):
    lang = normalize_user_query(msg, "auto", ref)
    req = AiChatTurnRequest(
        message=msg,
        language="auto",
        reference_date=ref,
        history=history or [],
        permitted_tools=_tools(),
    )
    return try_resolve_inbuilt(req, lang, [])


def test_fuzzy_typos_in_asset_and_expense_writes() -> None:
    r_imp = _ask("add 2 rotavater own")
    assert r_imp is not None and r_imp.tool_calls[0].tool_name == "create_implement"
    assert r_imp.tool_calls[0].arguments["implementCategory"] == "Rotavator"
    assert r_imp.tool_calls[0].arguments["count"] == 2

    r_exp = _ask("expence 1500 cash")
    assert r_exp is not None and r_exp.tool_calls[0].tool_name == "create_expense"
    assert r_exp.tool_calls[0].arguments["amount"] == 1500
    assert r_exp.tool_calls[0].arguments["paymentMode"] == "Cash"

    r_spring = _ask("add 3 spring kalapai rental")
    assert r_spring is not None and r_spring.tool_calls[0].tool_name == "create_implement"
    assert r_spring.tool_calls[0].arguments["implementCategory"] == "Spring Cultivator"
    assert r_spring.tool_calls[0].arguments["ownershipType"] == "Rental"
    assert r_spring.tool_calls[0].arguments["count"] == 3


def test_multi_turn_pronoun_and_context_propagation() -> None:
    job_hist = [
        AiHistoryTurn(role="user", content="show JOB-0009"),
        AiHistoryTurn(role="assistant", content="JOB-0009 — Demo Client (Scheduled)"),
    ]
    r_ext = _ask("extend that job 2 days", history=job_hist)
    assert r_ext is not None and r_ext.tool_calls[0].tool_name == "update_job"
    assert r_ext.tool_calls[0].arguments["jobKey"] == "JOB-0009"
    assert r_ext.tool_calls[0].arguments["addDays"] == 2

    r_done = _ask("mark it completed", history=job_hist)
    assert r_done is not None and r_done.tool_calls[0].tool_name == "update_job"
    assert r_done.tool_calls[0].arguments["jobKey"] == "JOB-0009"
    assert r_done.tool_calls[0].arguments["jobStatus"] == "Completed"

    veh_hist = [
        AiHistoryTurn(role="user", content="show TN36AB8461"),
        AiHistoryTurn(role="assistant", content="TN36AB8461 — Tractor (Active)"),
    ]
    r_rc = _ask("this vehicle rate card hours 1200", history=veh_hist)
    assert r_rc is not None and r_rc.tool_calls[0].tool_name == "create_rate_card"
    assert r_rc.tool_calls[0].arguments["vehicleNumber"] == "TN36AB8461"
    assert r_rc.tool_calls[0].arguments["ratePerUnit"] == 1200

    r_maint = _ask("its maintenance history", history=veh_hist)
    assert r_maint is not None and r_maint.tool_calls[0].tool_name == "get_maintenance_records"
    assert r_maint.tool_calls[0].arguments["query"] == "TN36AB8461"


def test_rich_natural_and_indian_dates() -> None:
    r_30 = _ask("last 30 days diesel expense")
    assert r_30 is not None and r_30.tool_calls[0].tool_name == "search_expenses"
    assert r_30.tool_calls[0].arguments["fromDate"] == "2026-12-02"
    assert r_30.tool_calls[0].arguments["toDate"] == "2026-12-31"

    r_dm = _ask("from 1 dec to 15 dec expense")
    assert r_dm is not None
    assert r_dm.tool_calls[0].arguments["fromDate"] == "2026-12-01"
    assert r_dm.tool_calls[0].arguments["toDate"] == "2026-12-15"

    r_dmy = _ask("15/12/2026 expense")
    assert r_dmy is not None
    assert r_dmy.tool_calls[0].arguments["fromDate"] == "2026-12-15"

    r_q_this = _ask("this quarter expense")
    assert r_q_this is not None
    assert r_q_this.tool_calls[0].arguments["fromDate"] == "2026-10-01"
    assert r_q_this.tool_calls[0].arguments["toDate"] == "2026-12-31"

    r_q_last = _ask("last quarter expense")
    assert r_q_last is not None
    assert r_q_last.tool_calls[0].arguments["fromDate"] == "2026-07-01"
    assert r_q_last.tool_calls[0].arguments["toDate"] == "2026-09-30"

    r_fy = _ask("last financial year profit report")
    assert r_fy is not None and r_fy.tool_calls[0].tool_name == "get_reports_summary"
    assert r_fy.tool_calls[0].arguments["reportType"] == "financial"
    assert r_fy.tool_calls[0].arguments["fromDate"] == "2025-04-01"
    assert r_fy.tool_calls[0].arguments["toDate"] == "2026-03-31"

    r_annual = _ask("annual expense report")
    assert r_annual is not None
    assert r_annual.tool_calls[0].arguments["fromDate"] == "2026-01-01"
    assert r_annual.tool_calls[0].arguments["toDate"] == "2026-12-31"

    r_job = _ask("add job DemoClient TN36AB8461 4 hrs 15/12/2026")
    assert r_job is not None and r_job.tool_calls[0].tool_name == "create_job"
    assert r_job.tool_calls[0].arguments["jobStartDate"] == "2026-12-15"


def test_pending_payments_who_owes_and_clean_count_queries() -> None:
    for q in ("pending payments", "who owes me money", "client dues"):
        r = _ask(q)
        assert r is not None, q
        assert r.tool_calls[0].tool_name == "get_reports_summary"
        assert r.tool_calls[0].arguments["reportType"] == "customer_outstanding"

    r_cnt_v = _ask("how many vehicles")
    assert r_cnt_v is not None and r_cnt_v.tool_calls[0].tool_name == "search_vehicles"
    assert r_cnt_v.tool_calls[0].arguments.get("query", "") == ""

    r_cnt_d = _ask("how many drivers")
    assert r_cnt_d is not None and r_cnt_d.tool_calls[0].tool_name == "search_drivers"
    assert not r_cnt_d.tool_calls[0].arguments.get("query")


def test_zero_token_calculator_math_gst_fuel_and_units() -> None:
    r_math = _ask("1200 * 4 + 350")
    assert r_math is not None and r_math.status == "final_answer"
    assert "5,150" in r_math.reply and r_math.usage.total_tokens == 0

    r_gst = _ask("5000 + 18% gst")
    assert r_gst is not None and "900.00" in r_gst.reply and "5,900.00" in r_gst.reply

    r_gst_rev = _ask("gst inclusive 5900 18%")
    assert r_gst_rev is not None and "5,000.00" in r_gst_rev.reply and "900.00" in r_gst_rev.reply

    r_fuel = _ask("fuel needed for 300 km at 6 kmpl rate 95")
    assert r_fuel is not None and "50 litres" in r_fuel.reply and "4,750.00" in r_fuel.reply

    r_area = _ask("2 acres to cents")
    assert r_area is not None and "200.00 cents" in r_area.reply

    r_time = _ask("2.5 hours in minutes")
    assert r_time is not None and "150.00 minutes" in r_time.reply

    r_wt = _ask("3 tons to kg")
    assert r_wt is not None and "3,000.00 kg" in r_wt.reply


def test_help_greetings_learner_fuzzy_and_expanded_brands() -> None:
    for h in ("help", "what can you do", "vanakkam", "namaste"):
        r = _ask(h)
        assert r is not None and r.status == "final_answer" and r.usage.total_tokens == 0

    # Keep short conversational stops returning None for existing tests
    for non_entity in ("hi", "hello", "thanks", "ok"):
        assert _ask(non_entity) is None

    assert correct_fleet_text("newholland rotovater panding") == "New Holland rotavator pending"
    assert "profit" in normalize_user_query("munafa kitna hua", "auto", "2026-12-31").normalized_english_hint.lower()

    r_rep = _ask("newholland tractor report")
    assert r_rep is not None and r_rep.tool_calls[0].tool_name == "query_unified_report"
    assert r_rep.tool_calls[0].arguments["brandName"] == "New Holland"

    # Learned skill with clean brand/vehicle matches misspelled query with 0 tokens
    hint = AiApprovedFeedbackHint(
        prompt_example="show Swaraj tractor",
        corrected_guidance='[LOCAL_SKILL]{"kind":"tool_recipe","toolName":"search_vehicles","isWrite":false,"argumentsTemplate":{"query":"Swaraj"}}',
    )
    typo_msg = "show sawraj tracter"
    req = AiChatTurnRequest(
        message=typo_msg,
        reference_date="2026-12-31",
        permitted_tools=_tools(),
        approved_feedback_hints=[hint],
    )
    hit = try_resolve_locally(req, normalize_user_query(typo_msg, "auto", "2026-12-31"), [])
    assert hit is not None
    assert hit.usage.provider_key == "local-cache"
    assert hit.tool_calls[0].arguments["query"] == "Swaraj"
