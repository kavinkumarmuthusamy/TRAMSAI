import ast
from datetime import date
import operator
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


_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


def _safe_eval_expr(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_expr(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _safe_eval_expr(node.operand)
        return val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _safe_eval_expr(node.left)
        right = _safe_eval_expr(node.right)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("division by zero")
        return float(_SAFE_BINOPS[type(node.op)](left, right))
    raise ValueError("unsupported expression")


def _try_formula_gst_units_or_math(raw_text: str, low: str) -> str | None:
    # 1. GST calculator: "5000 + 18% gst", "18% gst on 5000", "gst inclusive 5900 18%"
    if "gst" in low:
        pct_m = re.search(r"(\d+(?:\.\d+)?)\s*%", low)
        if pct_m:
            rate = float(pct_m.group(1))
            no_pct = low[:pct_m.start()] + " " + low[pct_m.end():]
            amt_matches = [float(x.replace(",", "")) for x in re.findall(r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\b", no_pct)]
            if amt_matches and 0 < rate <= 50:
                amt = amt_matches[0]
                is_incl = any(k in low for k in ("inclusive", "incl", "exclude", "reverse", "included", "remove gst"))
                if is_incl:
                    base = round(amt / (1.0 + rate / 100.0), 2)
                    gst = round(amt - base, 2)
                    return (
                        "**GST Reverse Calculation (Inclusive):**\n"
                        f"- **Total (Incl. {rate:g}% GST):** {_inr(amt)}\n"
                        f"- **Base Amount:** **{_inr(base)}** | **GST ({rate:g}%):** {_inr(gst)} *(CGST {_inr(gst / 2)} + SGST {_inr(gst / 2)})*"
                    )
                gst = round(amt * rate / 100.0, 2)
                total = round(amt + gst, 2)
                return (
                    "**GST Calculation:**\n"
                    f"- **Base Amount:** {_inr(amt)} | **GST ({rate:g}%):** **{_inr(gst)}** *(CGST {_inr(gst / 2)} + SGST {_inr(gst / 2)})*\n"
                    f"- **Total (Incl. GST):** **{_inr(total)}**"
                )

    # 2. Trip fuel estimator: "fuel needed for 300 km at 6 kmpl", "diesel cost for 250 km at 5 kmpl rate 95"
    kmpl_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:kmpl|km/l|km\s*per\s*l(?:itre|iter)?)\b", low)
    dist_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:kms?|kilometers?|kilometres?)\b", low)
    if kmpl_m and dist_m:
        kmpl = float(kmpl_m.group(1))
        km = float(dist_m.group(1))
        if kmpl > 0 and km > 0:
            liters = round(km / kmpl, 2)
            rate_m = re.search(r"(?:rate|price|rs\.?|₹|at)\s*(\d+(?:\.\d+)?)\s*(?:per\s*l|/l)?$", low)
            cost_line = ""
            if rate_m and float(rate_m.group(1)) != kmpl and float(rate_m.group(1)) != km:
                fuel_cost = round(liters * float(rate_m.group(1)), 2)
                cost_line = f"\n- **Estimated Fuel Cost (@ {_inr(float(rate_m.group(1)))}/L):** **{_inr(fuel_cost)}**"
            return (
                "**Trip Fuel Estimate:**\n"
                f"- **Formula:** `{km:g} km ÷ {kmpl:g} kmpl` = **{liters:g} litres**{cost_line}"
            )

    # 3. Fleet & Agri unit conversions (Tamil Nadu cent/acre included)
    conv_m = re.search(
        r"(\d+(?:\.\d+)?)\s*(acres?|cents?|hectares?|ha|hours?|hrs?|hr|minutes?|mins?|min|kms?|kilometers?|miles?|tons?|tonnes?|quintals?|kgs?|kilograms?)\s+(?:to|in|into|=)\s+(acres?|cents?|hectares?|ha|sq\s*ft|sqft|hours?|hrs?|hr|minutes?|mins?|min|kms?|kilometers?|miles?|tons?|tonnes?|quintals?|kgs?|kilograms?)\b",
        low,
    )
    if conv_m:
        val = float(conv_m.group(1))
        src = re.sub(r"\s+", "", conv_m.group(2))
        dst = re.sub(r"\s+", "", conv_m.group(3))
        area_sqft = {"acre": 43560.0, "acres": 43560.0, "cent": 435.6, "cents": 435.6, "hectare": 107639.104, "hectares": 107639.104, "ha": 107639.104, "sqft": 1.0}
        time_min = {"hour": 60.0, "hours": 60.0, "hr": 60.0, "hrs": 60.0, "minute": 1.0, "minutes": 1.0, "min": 1.0, "mins": 1.0}
        dist_km = {"km": 1.0, "kms": 1.0, "kilometer": 1.0, "kilometers": 1.0, "mile": 1.60934, "miles": 1.60934}
        wt_kg = {"ton": 1000.0, "tons": 1000.0, "tonne": 1000.0, "tonnes": 1000.0, "quintal": 100.0, "quintals": 100.0, "kg": 1.0, "kgs": 1.0, "kilogram": 1.0, "kilograms": 1.0}
        for table, label in ((area_sqft, "Area"), (time_min, "Time"), (dist_km, "Distance"), (wt_kg, "Weight")):
            if src in table and dst in table:
                out = val * table[src] / table[dst]
                return f"**{label} Conversion:** `{val:g} {conv_m.group(2)}` = **{out:,.2f} {conv_m.group(3)}**"

    # 4. Safe pure arithmetic evaluator (e.g. "1200 * 4 + 350", "(5000 - 1200) / 4")
    expr_candidate = re.sub(r"\b(?:calculate|calc|compute|what\s+is|equals?|=|\?)\b", " ", raw_text or "", flags=re.IGNORECASE).strip()
    expr_candidate = expr_candidate.replace(",", "").replace("×", "*").replace("÷", "/")
    if (
        len(expr_candidate) <= 64
        and re.fullmatch(r"[\d\s+\-*/%().]+", expr_candidate)
        and re.search(r"[+\-*/%]", expr_candidate)
        and re.search(r"\d", expr_candidate)
        and not re.fullmatch(r"20\d{2}-\d{1,2}-\d{1,2}", expr_candidate)
        and not re.fullmatch(r"\d{1,2}[-/]\d{1,2}[-/]20\d{2}", expr_candidate)
    ):
        try:
            tree = ast.parse(expr_candidate, mode="eval")
            res = _safe_eval_expr(tree)
            fmt = f"{int(res):,}" if res.is_integer() else f"{res:,.2f}"
            return f"**Calculation:** `{expr_candidate}` = **{fmt}**"
        except (SyntaxError, ValueError, ZeroDivisionError):
            return None

    return None


def _try_formula_salary(low: str) -> str | None:
    m_month = re.search(r"(?:monthly(?:\s*(?:base|fixed|salary))?|salary\s*monthly)\s*[:=-]?\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low)
    m_daily = re.search(r"(\d+(?:\.\d+)?)\s*(?:daily(?:\s*wage)?|override)\s*(?:days?|d)?\s*(?:at|rate|@|rs\.?|₹)?\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low)
    if not m_daily:
        m_daily = re.search(r"(\d+(?:\.\d+)?)\s*days?\s*(?:@|at|rate|wage)\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low)
    m_worked = re.search(r"(?:worked|present(?:\s*days)?)\s*[:=-]?\s*(\d+(?:\.\d+)?)\s*(?:days?|d)?\b|(\d+(?:\.\d+)?)\s*days?\s*(?:worked|present)\b", low)
    if not (m_month or m_daily):
        return None

    monthly_base = float(m_month.group(1).replace(",", "")) if m_month else 0.0
    daily_days = float(m_daily.group(1)) if m_daily else 0.0
    daily_rate = float(m_daily.group(2).replace(",", "")) if m_daily else 0.0
    worked_days = float(m_worked.group(1) or m_worked.group(2)) if (m_worked and not m_daily) else None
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

    if worked_days is not None:
        eff_monthly_days = max(0.0, min(float(days_in_month), worked_days))
    else:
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

    # Fuel mileage & cost per km: "250 km 50 liters mileage" or "50 liters at 95"
    lit_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:litres?|liters?|ltrs?|ltr|l)\b", low)
    dist_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:kms?|kilometers?|kilometres?)\b", low)
    if lit_m and dist_m and words & (_CALC_TRIGGERS | {"mileage", "average", "avg", "diesel", "petrol", "fuel"}):
        liters = float(lit_m.group(1))
        km = float(dist_m.group(1))
        if liters > 0 and km > 0:
            mileage = round(km / liters, 2)
            rate_l_m = re.search(r"(?:rate|at|@|price)\s*(?:rs\.?|inr|₹)?\s*(\d+(?:\.\d+)?)\b", low)
            cost_line = ""
            if rate_l_m:
                l_rate = float(rate_l_m.group(1))
                total_fuel = round(liters * l_rate, 2)
                cpk = round(total_fuel / km, 2)
                cost_line = f"\n- **Total Fuel Spend:** **{_inr(total_fuel)}** | **Cost per KM:** **{_inr(cpk)}/km**"
            return (
                "**Vehicle Mileage Calculation:**\n"
                f"- **Formula:** `{km:g} km / {liters:g} L` = **{mileage:g} km/litre**{cost_line}"
            )

    # Percentage driver share + bata: "job 8000 driver 20% 300 bata"
    pct_m = re.search(r"(\d+(?:\.\d+)?)\s*%", low)
    base_amt_m = re.search(r"(?:job(?:\s*amount)?|amount|bill|total)\s*[:=-]?\s*(?:rs\.?|inr|₹)?\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low)
    if pct_m and base_amt_m:
        pct = float(pct_m.group(1))
        job_amt = float(base_amt_m.group(1).replace(",", ""))
        share = round(job_amt * pct / 100.0, 2)
        bata_m = re.search(r"(?:(\d+(?:,\d{3})*(?:\.\d+)?)\s*bata|bata\s*[:=-]?\s*(\d+(?:,\d{3})*(?:\.\d+)?))", low)
        bata = float((bata_m.group(1) or bata_m.group(2)).replace(",", "")) if bata_m else 0.0
        return (
            "**Crew Percentage Share & Bata Calculation:**\n"
            f"- **Share:** `{pct:g}% × {_inr(job_amt)}` = **{_inr(share)}**"
            + (f" + **Bata:** {_inr(bata)} = **{_inr(share + bata)}**" if bata > 0 else "")
        )

    # Job billing + waiting + discount + paid -> balance calculation: "6 hours rate 1200 waiting 300 discount 500 paid 5000"
    qty_m = re.search(r"(\d+(?:\.\d+)?)\s*(hours?|hrs?|days?|acres?|trips?|kms?|km|litres?|liters?|l)\s*(?:at|@|rate)?\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low)
    if qty_m and words & (_CALC_TRIGGERS | {"waiting", "rate", "cost", "total", "discount", "balance", "paid"}):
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
        disc_m = re.search(r"discount\s*[:=-]?\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low)
        disc_amt = float(disc_m.group(1).replace(",", "")) if disc_m else 0.0
        paid_m = re.search(r"paid\s*[:=-]?\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low)
        paid_amt = float(paid_m.group(1).replace(",", "")) if paid_m else None
        total = round(max(0.0, base + wait_amt - disc_amt), 2)
        lines = [
            f"**{unit.capitalize()} Cost / Billing Calculation:**",
            f"- **Base:** `{q:g} {unit} × {_inr(r)}` = **{_inr(base)}**",
        ]
        if wait_amt > 0:
            lines.append(f"- **Waiting Charge:** +{_inr(wait_amt)}")
        if disc_amt > 0:
            lines.append(f"- **Discount:** -{_inr(disc_amt)}")
        lines.append(f"- **Net Total:** **{_inr(total)}**")
        if paid_amt is not None:
            bal = round(max(0.0, total - paid_amt), 2)
            lines.append(f"- **Paid:** {_inr(paid_amt)} | **Remaining Balance:** **{_inr(bal)}**")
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

    # 0. Instant zero-token GST, trip fuel estimator, unit conversions & safe arithmetic (works even without calc keywords)
    if not veh_plate and not (words & _MUTATION_WORDS):
        quick_ans = _try_formula_gst_units_or_math(text, low)
        if quick_ans:
            return _calc_reply(quick_ans, lang, citations, started)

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
