from datetime import date
import re
import time

from app.language.normalizer import LanguageAnalysis
from app.schemas import (
    AiChatTurnRequest,
    AiChatTurnResponse,
    AiRagCitation,
    AiToolCall,
    AiUsageMetrics,
)

_CALC_TRIGGERS = {
    "calculate", "calc", "calculation", "calculations", "compute", "formula",
    "prorate", "proration", "margin", "profit", "loss", "overdue", "remaining",
    "kanakku", "hisab", "evlo",
}

_MUTATION_WORDS = {"add", "create", "save", "podu", "pannu", "podunga", "delete", "remove", "set", "insert", "enter"}

_MONTH_NAMES = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def _calc_reply(reply: str, lang: LanguageAnalysis, citations: list[AiRagCitation], started: float) -> AiChatTurnResponse:
    elapsed = max(1, int((time.perf_counter() - started) * 1000))
    return AiChatTurnResponse(
        status="final_answer",
        reply=reply,
        detected_language=lang.detected_language,
        citations=citations,
        usage=AiUsageMetrics(
            provider_key="local-inbuilt",
            model_name="trams-inbuilt-calculator",
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            estimated_cost_usd=0.0,
            latency_ms=elapsed,
        ),
    )


def _calc_tool(
    tool_name: str,
    args: dict[str, object],
    lang: LanguageAnalysis,
    citations: list[AiRagCitation],
    started: float,
) -> AiChatTurnResponse:
    elapsed = max(1, int((time.perf_counter() - started) * 1000))
    return AiChatTurnResponse(
        status="tool_calls",
        reply="",
        detected_language=lang.detected_language,
        tool_calls=[AiToolCall(call_id="local_inbuilt_1", tool_name=tool_name, arguments=args)],
        citations=citations,
        usage=AiUsageMetrics(
            provider_key="local-inbuilt",
            model_name="trams-inbuilt-nlp",
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            estimated_cost_usd=0.0,
            latency_ms=elapsed,
        ),
    )


def _inr(val: float) -> str:
    return f"₹{val:,.2f}"


def _try_formula_salary(low: str) -> str | None:
    m_month = re.search(r"(?:monthly(?:\s*(?:base|fixed|salary))?|salary\s*monthly)\s*[:=-]?\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low)
    m_daily = re.search(r"(\d+(?:\.\d+)?)\s*(?:daily(?:\s*wage)?|override)\s*(?:days?|d)?\s*(?:at|rate|@|rs\.?|₹)?\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low)
    if not m_daily:
        m_daily = re.search(r"(\d+(?:\.\d+)?)\s*days?\s*(?:@|at|rate|wage)?\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low)
    if not (m_month or m_daily):
        return None

    monthly_base = float(m_month.group(1).replace(",", "")) if m_month else 0.0
    daily_days = float(m_daily.group(1)) if m_daily else 0.0
    daily_rate = float(m_daily.group(2).replace(",", "")) if m_daily else 0.0
    if monthly_base <= 0 and daily_rate <= 0:
        return None

    m_dim = re.search(r"(?:in|of|month(?:\s*days)?)\s*(\d{2})\s*days?\b", low)
    days_in_month = max(1, min(31, int(m_dim.group(1)))) if m_dim else 30

    bata_m = re.search(r"(?:(\d+(?:,\d{3})*(?:\.\d+)?)\s*bata|bata\s*[:=-]?\s*(\d+(?:,\d{3})*(?:\.\d+)?))", low)
    bata = float((bata_m.group(1) or bata_m.group(2)).replace(",", "")) if bata_m else 0.0
    bonus_m = re.search(r"(?:(\d+(?:,\d{3})*(?:\.\d+)?)\s*bonus|bonus\s*[:=-]?\s*(\d+(?:,\d{3})*(?:\.\d+)?))", low)
    bonus = float((bonus_m.group(1) or bonus_m.group(2)).replace(",", "")) if bonus_m else 0.0
    ded_m = re.search(r"(?:withdrawal|advance|fine|deduct(?:ion)?)\s*[:=-]?\s*(\d+(?:,\d{3})*(?:\.\d+)?)|(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:withdrawal|advance|fine)", low)
    ded = float((ded_m.group(1) or ded_m.group(2)).replace(",", "")) if ded_m else 0.0

    eff_monthly_days = max(0.0, days_in_month - daily_days)
    prorated_monthly = round(monthly_base * eff_monthly_days / days_in_month, 2) if monthly_base > 0 else 0.0
    daily_earned = round(daily_days * daily_rate, 2)
    gross = round(prorated_monthly + daily_earned + bata + bonus, 2)
    net = round(gross - ded, 2)

    lines = ["**Salary Pro-ration & Payout Calculation:**"]
    if monthly_base > 0:
        lines.append(f"- **Monthly Base Pro-ration:** `{_inr(monthly_base)} × ({eff_monthly_days:g} / {days_in_month} days)` = **{_inr(prorated_monthly)}**")
    if daily_earned > 0:
        lines.append(f"- **Daily Wage Earned:** `{daily_days:g} day(s) × {_inr(daily_rate)}` = **{_inr(daily_earned)}**")
    if bata > 0:
        lines.append(f"- **Bata / Allowance:** +{_inr(bata)}")
    if bonus > 0:
        lines.append(f"- **Bonus:** +{_inr(bonus)}")
    if ded > 0:
        lines.append(f"- **Withdrawals / Fines:** -{_inr(ded)}")
    lines.append(f"- **Gross Pay:** {_inr(gross)} | **Net Payable Balance:** **{_inr(net)}**")
    return "\n".join(lines)


def _try_formula_maintenance_or_profit(low: str, words: set[str]) -> str | None:
    # Maintenance service due calculation: "current 14850 next 15500"
    cur_m = re.search(r"current\s*(?:reading|km|meter|hrs?|hours?)?\s*[:=-]?\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low)
    nxt_m = re.search(r"next\s*(?:service|due)?\s*(?:reading|km|meter|hrs?|hours?)?\s*[:=-]?\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low)
    if cur_m and nxt_m:
        cur_v = float(cur_m.group(1).replace(",", ""))
        nxt_v = float(nxt_m.group(1).replace(",", ""))
        rem = nxt_v - cur_v
        status = "OVERDUE" if rem <= 0 else ("Due Soon" if rem <= 250 else "On Track")
        return (
            "**Maintenance Service Due Calculation:**\n"
            f"- **Formula:** `Next ({nxt_v:g}) - Current ({cur_v:g}) = {rem:g}`\n"
            f"- **Status:** **{status}** ({abs(rem):g} unit(s) {'past due' if rem <= 0 else 'remaining'})"
        )

    # Profit / loss calculation: "revenue 25000 expense 6500 salary 3000"
    rev_m = re.search(r"(?:revenue|income|billing|billed|job\s*amount)\s*[:=-]?\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low)
    exp_m = re.search(r"(?:expense|expenses|cost)\s*[:=-]?\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low)
    sal_m = re.search(r"(?:salary|wage|payroll)\s*[:=-]?\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low)
    if rev_m and (exp_m or sal_m):
        rev = float(rev_m.group(1).replace(",", ""))
        exp = float(exp_m.group(1).replace(",", "")) if exp_m else 0.0
        sal = float(sal_m.group(1).replace(",", "")) if sal_m else 0.0
        net = rev - exp - sal
        margin = (net / rev * 100.0) if rev > 0 else 0.0
        return (
            "**Operating Net Profit Calculation:**\n"
            f"- **Revenue:** {_inr(rev)} | **Expenses:** -{_inr(exp)} | **Salary/Wages:** -{_inr(sal)}\n"
            f"- **Net Profit:** **{_inr(net)}** (**Margin:** `{margin:.1f}%`)"
        )

    # Job billing + waiting calculation: "5 hours rate 1200 waiting 2 hours 200"
    qty_m = re.search(r"(\d+(?:\.\d+)?)\s*(hours?|hrs?|days?|acres?|trips?|kms?|km|litres?|liters?|l)\s*(?:at|@|rate)?\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low)
    if qty_m and words & (_CALC_TRIGGERS | {"waiting", "rate", "cost", "total"}):
        q = float(qty_m.group(1))
        r = float(qty_m.group(3).replace(",", ""))
        unit = qty_m.group(2)
        base = round(q * r, 2)
        wait_m = re.search(r"waiting\s*(\d+(?:\.\d+)?)\s*(?:hours?|hrs?)?\s*(?:at|@|rate)?\s*(\d+(?:,\d{3})*(?:\.\d+)?)?", low)
        wait_amt = 0.0
        if wait_m:
            wq = float(wait_m.group(1))
            wr = float(wait_m.group(2).replace(",", "")) if wait_m.group(2) else 1.0
            wait_amt = round(wq * wr, 2) if wait_m.group(2) else wq
        total = round(base + wait_amt, 2)
        lines = [
            f"**{unit.capitalize()} Cost / Billing Calculation:**",
            f"- **Base:** `{q:g} {unit} × {_inr(r)}` = **{_inr(base)}**",
        ]
        if wait_amt > 0:
            lines.append(f"- **Waiting Charge:** +{_inr(wait_amt)}")
        lines.append(f"- **Total:** **{_inr(total)}**")
        return "\n".join(lines)

    return None


def try_resolve_calculation_query(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    citations: list[AiRagCitation],
    words: set[str],
    veh_plate: str | None,
    nums: list[float],
    date_args: dict[str, str],
    permitted: set[str],
    started: float,
) -> AiChatTurnResponse | None:
    """Zero-token handler for TRAMS Maintenance, Expense, Salary, and Profit formula/DB calculations."""
    text = req.message or ""
    low = text.lower()
    has_calc = bool(words & _CALC_TRIGGERS)
    has_maint_due = bool(words & {"due", "overdue", "interval"} and words & {"maintenance", "maintance", "service"})
    has_proration = bool(words & {"prorate", "proration"})
    if not (has_calc or has_maint_due or has_proration):
        return None
    if (words & _MUTATION_WORDS) and not (words & {"calculate", "calc", "calculation", "formula", "profit", "margin"}):
        return None

    # 1. Standalone numeric formula calculation (0 tokens, no DB needed when explicit operands given)
    if not veh_plate and len(nums) >= 2:
        sal_ans = _try_formula_salary(low)
        if sal_ans:
            return _calc_reply(sal_ans, lang, citations, started)
        other_ans = _try_formula_maintenance_or_profit(low, words)
        if other_ans:
            return _calc_reply(other_ans, lang, citations, started)

    # 2. Live PostgreSQL Salary & Payroll Pro-ration Calculation
    if words & {"salary", "wage", "wages", "payroll", "bata", "prorate", "proration"} and "get_salary_calculation" in permitted:
        ref = date.fromisoformat(req.reference_date) if re.match(r"^\d{4}-\d{2}-\d{2}$", req.reference_date) else date.today()
        month_num = next((m for k, m in _MONTH_NAMES.items() if k in words), ref.month)
        yr_m = re.search(r"\b(20\d{2})\b", text)
        year_num = int(yr_m.group(1)) if yr_m else ref.year
        staff_clean = re.sub(
            r"\b(?:calculate|calc|calculation|compute|salary|wage|wages|payroll|monthly|daily|bata|prorate|proration|pro-ration|formula|for|of|the|this|month|year|all|staff|driver|loader|unloader|operator|helper|how|much|is|total|net|balance|kanakku|hisab|evlo|aagum)\b",
            " ",
            re.sub(r"\b\d+\b", " ", text),
            flags=re.IGNORECASE,
        )
        for mname in _MONTH_NAMES:
            staff_clean = re.sub(rf"\b{mname}\b", " ", staff_clean, flags=re.IGNORECASE)
        staff_clean = re.sub(r"[:,\-?]+", " ", staff_clean)
        staff_clean = re.sub(r"\s+", " ", staff_clean).strip()

        args: dict[str, object] = {"year": year_num, "month": month_num}
        if len(staff_clean) >= 2:
            args["staffName"] = staff_clean
        return _calc_tool("get_salary_calculation", args, lang, citations, started)

    # 3. Live Maintenance Interval Due & Maintenance Cost Calculation
    if (
        words & {"maintenance", "maintance", "maintainance", "service"}
        and not (words & {"expense", "expenses", "selavu", "profit", "income", "revenue"})
        and "get_maintenance_due_calculation" in permitted
    ):
        args = dict(date_args)
        if veh_plate:
            args["vehicleNumber"] = veh_plate
        return _calc_tool("get_maintenance_due_calculation", args, lang, citations, started)

    # 4. Live Expense (Fuel + Maintenance + General) & Net Operating Profit Calculation
    if (
        words & {"expense", "expenses", "selavu", "diesel", "petrol", "fuel", "profit", "loss", "margin", "income", "revenue"}
        and "get_expense_and_profit_calculation" in permitted
    ):
        args = dict(date_args)
        if veh_plate:
            args["vehicleNumber"] = veh_plate
        elif "diesel" in words:
            args["query"] = "diesel"
        return _calc_tool("get_expense_and_profit_calculation", args, lang, citations, started)

    return None
