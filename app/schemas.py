from typing import Any, Literal
from pydantic import BaseModel, Field


class AiToolDefinition(BaseModel):
    name: str
    description: str
    is_write: bool = False
    is_destructive: bool = False
    menu_key: str
    required_action: str
    parameters_schema: dict[str, Any] = Field(default_factory=dict)


class AiHistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=4000)


class AiToolCall(BaseModel):
    call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class AiToolExecutionOutput(BaseModel):
    call_id: str
    tool_name: str
    succeeded: bool = True
    output_json: str = "{}"


class AiClarificationOption(BaseModel):
    label: str
    value: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class AiRagCitation(BaseModel):
    source_file: str
    section: str
    snippet: str
    score: float = 0.0


class AiUsageMetrics(BaseModel):
    provider_key: str
    model_name: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: int = 0


class AiMediaContext(BaseModel):
    media_asset_id: int | None = None
    asset_kind: str = "meter_photo"
    extracted_summary: str = ""
    raw_ocr_text: str = ""
    injection_detected: bool = False


class AiApprovedFeedbackHint(BaseModel):
    prompt_example: str
    corrected_guidance: str


class AiChatTurnRequest(BaseModel):
    company_name: str = Field(default="Organization", max_length=150)
    user_display_name: str = Field(default="User", max_length=150)
    user_roles: list[str] = Field(default_factory=list)
    message: str = Field(..., min_length=1, max_length=2500)
    language: str = Field(default="auto", max_length=20)
    preferred_provider: str | None = Field(default=None, max_length=40)
    reference_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    permitted_tools: list[AiToolDefinition] = Field(default_factory=list)
    denied_capabilities: list[str] = Field(default_factory=list)
    history: list[AiHistoryTurn] = Field(default_factory=list)
    tool_round_outputs: list[AiToolExecutionOutput] = Field(default_factory=list)
    media_context: AiMediaContext | None = None
    approved_feedback_hints: list[AiApprovedFeedbackHint] = Field(default_factory=list)
    use_rag: bool = True
    allow_failover: bool | None = None


class AiChatTurnResponse(BaseModel):
    status: Literal["final_answer", "tool_calls", "clarification", "denied"]
    reply: str = ""
    detected_language: str = "en"
    normalized_query_hint: str = ""
    tool_calls: list[AiToolCall] = Field(default_factory=list)
    clarification_options: list[AiClarificationOption] = Field(default_factory=list)
    citations: list[AiRagCitation] = Field(default_factory=list)
    usage: AiUsageMetrics
    injection_warning: str | None = None
    fallback_notice: str | None = None


class AiProviderStatusItem(BaseModel):
    provider_key: str
    display_name: str
    model_name: str
    enabled: bool
    supports_vision: bool
    supports_tools: bool
    reason: str | None = None


class AiInputImage(BaseModel):
    mime_type: str = Field(default="image/jpeg", max_length=60)
    image_base64: str = Field(..., min_length=16)


class AiMeterExtractRequest(BaseModel):
    preferred_provider: str | None = None
    expected_kind: str = Field(default="auto", max_length=30)
    language: str = Field(default="en", max_length=20)
    vehicle_hint: str | None = Field(default=None, max_length=80)
    mime_type: str = Field(default="image/jpeg", max_length=60)
    image_base64: str = Field(default="")
    images: list[AiInputImage] = Field(default_factory=list, max_length=3)
    raw_ocr_text: str | None = Field(default=None, max_length=6000)
    generate_studio_image: bool = False
    allow_failover: bool | None = None

    def resolved_images(self) -> list[AiInputImage]:
        if self.images:
            return self.images[:3]
        if self.image_base64.strip():
            return [AiInputImage(mime_type=self.mime_type, image_base64=self.image_base64)]
        return []


class AiDetectedImplementItem(BaseModel):
    image_index: int = 0
    implement_category: str | None = None
    implement_name: str | None = None
    compatible_vehicle_type: str | None = "Tractor"
    ownership_type: str | None = "Own"
    description: str | None = None
    default_count: int = 1
    catalog_image_url: str | None = None
    catalog_image_candidates: list[str] = Field(default_factory=list)
    catalog_with_vehicle_candidates: list[str] = Field(default_factory=list)


class AiMeterExtractionResponse(BaseModel):
    meter_type: Literal[
        "hour_meter",
        "odometer",
        "fuel_gauge",
        "expense_bill",
        "driver_license",
        "vehicle",
        "implement",
        "unknown",
    ] = "unknown"
    detected_asset_kind: str | None = None
    document_title: str | None = None
    reading_value: float | None = None
    unit: str | None = None
    confidence: float = 0.0
    vehicle_hint: str | None = None
    vehicle_category_hint: str | None = None
    vehicle_type_hint: str | None = None
    brand_hint: str | None = None
    model_hint: str | None = None
    fuel_type_hint: str | None = None
    plate_color: str | None = None
    rto_state: str | None = None
    rto_office: str | None = None
    plate_series_type: str | None = None
    fuel_signals: list[str] = Field(default_factory=list)
    top_speed_hint: float | None = None
    typical_power_or_capacity: str | None = None
    service_interval_hint: str | None = None
    contributing_providers: list[str] = Field(default_factory=list)
    supports_implements_hint: bool | None = None
    ownership_type_hint: str | None = None
    manufacturing_year_hint: int | None = None
    implement_category_hint: str | None = None
    implement_name_hint: str | None = None
    asset_description_hint: str | None = None
    missing_fields: list[str] = Field(default_factory=list)
    per_image_notes: list[str] = Field(default_factory=list)
    primary_image_index: int = 0
    subject_bbox: list[int] | None = None
    studio_image_base64: str | None = None
    studio_mime_type: str | None = None
    catalog_image_url: str | None = None
    catalog_image_candidates: list[str] = Field(default_factory=list)
    catalog_with_vehicle_candidates: list[str] = Field(default_factory=list)
    catalog_verified_by_ai: bool = False
    image_selection_summary: str | None = None
    detected_items: list[AiDetectedImplementItem] = Field(default_factory=list)
    bill_amount: float | None = None
    subtotal_amount: float | None = None
    tax_amount: float | None = None
    vendor_name: str | None = None
    bill_number: str | None = None
    bill_date: str | None = None
    payment_mode: str | None = None
    category_hint: str | None = None
    fuel_liters: float | None = None
    price_per_liter: float | None = None
    maintenance_type_hint: str | None = None
    next_service_reading: float | None = None
    driver_name: str | None = None
    license_no: str | None = None
    license_expiry_date: str | None = None
    line_items: list[str] = Field(default_factory=list)
    detected_text: str = ""
    warnings: list[str] = Field(default_factory=list)
    injection_detected: bool = False
    requires_review: bool = True
    usage: AiUsageMetrics
    fallback_notice: str | None = None


class AiWarmupResponse(BaseModel):
    status: str = "Ready"
    rag_chunks_loaded: int = 0
    enabled_providers: list[str] = Field(default_factory=list)
    failover_enabled: bool = True
    fallback_order: str = ""
    checked_at_utc: str = ""
    provider_probe_used: bool = False
    active_provider_key: str | None = None
    active_model_name: str | None = None
    probe_reply: str | None = None
    fallback_notice: str | None = None


class AiAssetEnrichRequest(BaseModel):
    asset_kind: Literal["auto", "vehicle", "implement"] = "auto"
    query: str | None = Field(default=None, max_length=300)
    vehicle_number: str | None = Field(default=None, max_length=40)
    plate_color: str | None = Field(default=None, max_length=30)
    brand_name: str | None = Field(default=None, max_length=80)
    model_name: str | None = Field(default=None, max_length=120)
    vehicle_category_name: str | None = Field(default=None, max_length=80)
    vehicle_type_name: str | None = Field(default=None, max_length=80)
    fuel_name: str | None = Field(default=None, max_length=60)
    implement_category: str | None = Field(default=None, max_length=100)
    implement_name: str | None = Field(default=None, max_length=150)
    implement_photo_mode: Literal["without_vehicle", "with_vehicle"] = "without_vehicle"
    preferred_provider: str | None = Field(default=None, max_length=40)
    use_multi_ai: bool = True


class AiAssetEnrichResponse(BaseModel):
    asset_kind: Literal["vehicle", "implement", "unknown"] = "vehicle"
    vehicle_number: str | None = None
    rto_state: str | None = None
    rto_office: str | None = None
    plate_color: str | None = None
    plate_series_type: str | None = None
    brand_name: str | None = None
    model_name: str | None = None
    vehicle_category_name: str | None = None
    vehicle_type_name: str | None = None
    fuel_type_name: str | None = None
    fuel_signals: list[str] = Field(default_factory=list)
    supports_implements: bool | None = None
    recommended_top_speed: float | None = None
    manufacturing_year_hint: int | None = None
    ownership_type_hint: str | None = None
    typical_power_or_capacity: str | None = None
    service_interval_hint: str | None = None
    implement_category: str | None = None
    implement_name: str | None = None
    compatible_vehicle_type: str | None = None
    description: str | None = None
    confidence: float = 0.0
    contributing_providers: list[str] = Field(default_factory=list)
    consensus_notes: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    suggested_prompts: list[str] = Field(default_factory=list)
    catalog_image_url: str | None = None
    catalog_image_candidates: list[str] = Field(default_factory=list)
    catalog_with_vehicle_candidates: list[str] = Field(default_factory=list)
    catalog_verified_by_ai: bool = False
    image_selection_summary: str | None = None
    vin_decoded: dict[str, str] | None = None
    knowledge_summary: str | None = None
    fallback_notice: str | None = None
    usage: AiUsageMetrics


class AiOpenDataSourceItem(BaseModel):
    source_id: str
    name: str
    category: str
    auth: str
    benefit: str
    example_prompt: str


class AiOpenDataLookupRequest(BaseModel):
    kind: Literal["weather", "route", "pincode", "vin", "models", "wiki", "currency", "holidays"]
    query: str = Field(default="", max_length=200)
    origin: str | None = Field(default=None, max_length=120)
    destination: str | None = Field(default=None, max_length=120)
    mileage_kmpl: float | None = Field(default=None, gt=0, le=200)
    fuel_price_inr: float | None = Field(default=None, gt=0, le=500)
    amount: float | None = Field(default=None, gt=0, le=100000000)
    from_currency: str | None = Field(default=None, max_length=6)
    to_currency: str | None = Field(default=None, max_length=6)
    year: int | None = Field(default=None, ge=2000, le=2100)
    country_code: str = Field(default="IN", max_length=4)


class AiOpenDataLookupResponse(BaseModel):
    found: bool
    source_id: str
    source_name: str
    title: str
    data: dict[str, Any] = Field(default_factory=dict)
    message: str | None = None



class AiRagSearchResponse(BaseModel):
    query: str
    citations: list[AiRagCitation] = Field(default_factory=list)


class AiExcelAnalyzeRequest(BaseModel):
    file_name: str = Field(default="pasted_notes.txt", min_length=1, max_length=200)
    file_base64: str = Field(default="")
    raw_text: str | None = Field(default=None, max_length=200000)
    sheet_name: str | None = Field(default=None, max_length=120)
    target_module: str | None = Field(default=None, max_length=40)
    column_mapping: dict[str, str] | None = None


class AiExcelFieldDef(BaseModel):
    key: str
    label: str
    required: bool = False
    data_type: str = "string"


class AiExcelParsedRow(BaseModel):
    row_index: int
    raw: dict[str, str] = Field(default_factory=dict)
    mapped: dict[str, Any] = Field(default_factory=dict)
    is_valid: bool = True
    errors: list[str] = Field(default_factory=list)


class AiExcelAnalyzeResponse(BaseModel):
    file_name: str
    sheets: list[str] = Field(default_factory=list)
    selected_sheet: str = ""
    columns: list[str] = Field(default_factory=list)
    detected_module: str
    module_label: str
    required_menu_key: str
    module_confidence: float = 0.0
    column_mapping: dict[str, str] = Field(default_factory=dict)
    available_fields: list[AiExcelFieldDef] = Field(default_factory=list)
    rows: list[AiExcelParsedRow] = Field(default_factory=list)
    total_rows: int = 0
    valid_rows: int = 0
    invalid_rows: int = 0
    max_confirm_batch: int = 50
    injection_detected: bool = False
    warnings: list[str] = Field(default_factory=list)
