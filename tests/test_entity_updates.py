from app.language.normalizer import normalize_user_query
from app.orchestrator.inbuilt_solver import try_resolve_inbuilt
from app.schemas import AiChatTurnRequest, AiToolDefinition


def _make_tools() -> list[AiToolDefinition]:
    return [
        AiToolDefinition(name="update_vehicle", description="update vehicle", is_write=True, menu_key="vehicles", required_action="Edit"),
        AiToolDefinition(name="update_implement", description="update implement", is_write=True, menu_key="implements", required_action="Edit"),
        AiToolDefinition(name="update_rate_card", description="update rate card", is_write=True, menu_key="rate_cards", required_action="Edit"),
        AiToolDefinition(name="update_user", description="update user", is_write=True, menu_key="settings", required_action="Edit"),
        AiToolDefinition(name="create_rate_card", description="create rate card", is_write=True, menu_key="rate_cards", required_action="Create"),
        AiToolDefinition(name="update_vehicle_meter_reading", description="update meter", is_write=True, menu_key="vehicles", required_action="Edit"),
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


def test_update_vehicle_all_fields() -> None:
    res = _run("update vehicle TN36AB8461 model 855 FE fuel Diesel km 13200 status Maintenance ownership Own")
    assert res is not None and res.status == "tool_calls"
    tc = res.tool_calls[0]
    assert tc.tool_name == "update_vehicle"
    assert tc.arguments["vehicleNumber"] == "TN36AB8461"
    assert tc.arguments["modelName"] == "855 FE"
    assert tc.arguments["fuelName"] == "Diesel"
    assert tc.arguments["currentKilometers"] == 13200
    assert tc.arguments["vehicleStatus"] == "Maintenance"
    assert tc.arguments["ownershipType"] == "Own"


def test_update_implement_by_code() -> None:
    res = _run("edit implement IMP-0008 name 9 Tyne Duck Foot status Maintenance ownership Rental")
    assert res is not None and res.status == "tool_calls"
    tc = res.tool_calls[0]
    assert tc.tool_name == "update_implement"
    assert tc.arguments["implementCode"] == "IMP-0008"
    assert tc.arguments["implementName"] == "9 Tyne Duck Foot"
    assert tc.arguments["status"] == "Maintenance"
    assert tc.arguments["ownershipType"] == "Rental"


def test_update_rate_card_all_fields() -> None:
    res = _run("update rate card IMP-0008 name Duck Foot Special rate rs 950 / 1 hr waiting 250 status Inactive")
    assert res is not None and res.status == "tool_calls"
    tc = res.tool_calls[0]
    assert tc.tool_name == "update_rate_card"
    assert tc.arguments["targetQuery"] == "IMP-0008"
    assert tc.arguments["rateCardName"] == "Duck Foot Special"
    assert tc.arguments["unitType"] == "Hours"
    assert tc.arguments["ratePerUnit"] == 950
    assert tc.arguments["waitingChargePerHour"] == 250
    assert tc.arguments["isActive"] == "Inactive"


def test_update_customer_and_driver() -> None:
    c_res = _run("edit customer Alex Carter phone 9876543210 address Erode status Inactive")
    assert c_res is not None and c_res.status == "tool_calls"
    c_tc = c_res.tool_calls[0]
    assert c_tc.tool_name == "update_user"
    assert c_tc.arguments["targetQuery"] == "Alex Carter"
    assert c_tc.arguments["phoneNo"] == "9876543210"
    assert c_tc.arguments["address"] == "Erode"
    assert c_tc.arguments["isActive"] == "Inactive"

    d_res = _run("update driver Jordan Lee license TN3620200012345 expiry 2030-05-01 experience 8 role Operator")
    assert d_res is not None and d_res.status == "tool_calls"
    d_tc = d_res.tool_calls[0]
    assert d_tc.tool_name == "update_user"
    assert d_tc.arguments["targetQuery"] == "Jordan Lee"
    assert d_tc.arguments["licenseNo"] == "TN3620200012345"
    assert d_tc.arguments["licenseExpiryDate"] == "2030-05-01"
    assert d_tc.arguments["experienceYears"] == 8
    assert d_tc.arguments["roleName"] == "Operator"
