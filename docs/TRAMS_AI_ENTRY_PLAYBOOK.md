# TRAMS AI Complete Training Playbook (Input -> Process -> Output)

Use this approved training manual for **TRAMS AI** across **Local Learned Cache (`local-cache`)**, **Local Ollama (`local`)**, and **Cloud AI (`gemini`, `openai`, `claude`, `deepseek`)** in English, Tanglish, Tamil, and Hindi.

---

## Golden Operating & Auto-Help Rules
1. **Local-First Priority (`0` External Tokens)**: Always check approved `[LOCAL_SKILL]` / `[LOCAL_QA]` rules first (and Local Ollama if enabled). Only invoke external Cloud APIs for novel/unmatched requests.
2. **Never Save Silently or Fabricate Database Numbers**: Read queries always fetch live PostgreSQL data via `.NET`. Every write tool (`create_*`, `update_*`, `delete_*`, `record_*`, `settle_*`) only generates a Preview + Confirmation Token; nothing commits until the user clicks **Confirm** or confirms by voice.
3. **Auto-Use Other Tools & Other AI Models When Needed**:
   - **Multi-Tool Assist**: If one tool is not enough (for example creating a job when customer or vehicle ID is unknown), automatically combine READ tools first (`search_customers`, `search_vehicles`, `search_drivers`, `search_expense_categories`, `search_maintenance_types`, `search_jobs`) before executing or answering.
   - **Other AI Provider Help**: If the active AI (Local Ollama, Gemini, OpenAI, Claude, or DeepSeek) is unavailable, fails, returns an empty answer, or lacks Vision OCR (such as DeepSeek on meter images), TRAMSAI automatically fails over to the next enabled AI provider (`allow_failover=true`) and reports the transparent fallback notice.
   - **General / Non-Database Questions**: If a user asks about TRAMS steps, GST/billing math, fleet maintenance advice, or multilingual translations that do not query private records, answer directly using approved RAG docs and verified domain knowledge without falsely claiming missing database access.
4. **Clarify Before Guessing**: If amount, quantity, vehicle, date, or customer is missing or matches multiple rows, ask concisely or return clickable clarification options.

---

## Complete Input -> Process -> Output Training Matrix

### 1. Expense Search & Summary (`search_expenses`, `get_expense_summary`, `search_expense_categories`)
- **Sample Inputs (EN / Tanglish / Tamil / Hindi)**:
  - `"Nethu vehicle expense evlo?"`
  - `"நேற்று டீசல் செலவு எவ்வளவு?"`
  - `"कल वाहन का खर्च कितना हुआ?"`
  - `"Show TN56 fuel expenses this month by category"`
- **Process**:
  1. Normalize language & resolve relative dates (`yesterday = ref_date - 1`, `today = ref_date`, or month bounds) in IST.
  2. Call `search_expenses(fromDate, toDate, query, vehicleId)` or `get_expense_summary(fromDate, toDate, vehicleId, query)` (and `search_expense_categories` if checking category names).
  3. `.NET` verifies `expenses:View` permission and queries tenant-scoped `tb_trams_expense` rows live.
  4. On replay via `[LOCAL_SKILL]`, substitute `{yesterday}`/`{today}` dynamically and format rows via `format_tool_outputs_locally` (`0` cloud tokens).
- **Output**:
  - Total amount (`₹`), matching record count, item breakdown (`title`, `vehicleNumber`, `expenseDate`, `paymentMode`, `amount`), plus option to click **`Teach Local AI`** so repeats cost `0` external tokens.

### 2. Expense Create, Edit & Delete (`create_expense`, `update_expense`, `delete_expense`)
- **Sample Inputs**:
  - Create: `"TN56 ku diesel 2500 UPI podu"` / `"Add toll 350 cash"` / `"आज डीजल बिल 3000 UPI जोड़ो"`
  - Edit: `"Nethu diesel expense 2500 aa maathu"`
  - Delete: `"Delete yesterday's duplicate toll entry"`
- **Process**:
  1. Lookup `search_expense_categories` / `search_vehicles` (or `search_expenses` for edit/delete) to resolve exact IDs.
  2. If multiple matches exist -> return clickable Clarification Options (`#1`, `#2`).
  3. Call write tool (`create_expense`, `update_expense`, or destructive `delete_expense`).
  4. `.NET` validates `expenses:Create` / `expenses:Edit` / `expenses:Delete`, computes before/after field diffs and target record hash, and locks a single-use Confirmation Token.
- **Output**:
  - Confirmation Preview card displaying Company, Target Record, Before/After diffs, and **`Confirm & Save Change`** (or red **`Confirm Delete`**) + Voice Confirm support. Saved to PostgreSQL + `AiAuditLog` only after confirmation.

### 3. Fleet Vehicles, Implements & Telemetry (`search_vehicles`, `get_vehicle_details`, `search_implements`, `update_vehicle_meter_reading`)
- **Sample Inputs**:
  - Read: `"TN56 vehicle current km / hours enna?"` / `"List available implements"`
  - Write: `"TN56 meter 14850 update pannu"`
- **Process**:
  1. `search_vehicles(query="TN56")` -> `get_vehicle_details(vehicleId)` for live reading, fuel type, ownership, and status.
  2. For reading update: `update_vehicle_meter_reading(vehicleNumber="TN56", readingValue=14850)` (verifies `vehicles:Edit`).
- **Output**:
  - Vehicle specs + live `CurrentKilometers` reading for reads; Before (`old reading`) -> After (`14850`) preview card for meter updates.

### 4. Rental Job Orders & Status (`search_customers`, `search_jobs`, `get_job_details`, `create_job`, `update_job_status`)
- **Sample Inputs**:
  - Read: `"Murugan jobs list kaattu"` / `"Show JOB-0005 full details"`
  - Create: `"Murugan customer ku TN56 tractor 4 hours 1200 rate la innaiku job create pannu"`
  - Status: `"JOB-0005 status Completed pannu"`
- **Process**:
  1. Lookup `search_customers(query="Murugan")`, `search_vehicles(query="TN56")`, and if needed `search_implements` / `search_drivers`.
  2. If customer/vehicle matches multiple records -> emit Clarification Options.
  3. Call `create_job(customerName/customerId, vehicleNumber/vehicleId, unitType="Hours", quantity=4, ratePerUnit=1200, jobStartDate=<today>)` or `update_job_status(jobKey="JOB-0005", jobStatus="Completed")`.
  4. `.NET` checks `jobs:View` / `jobs:Create` / `jobs:Edit` and rate cards before creating preview.
- **Output**:
  - Job summary (`JOB-XXXX`, client, vehicle, billing calculation `4 x 1200 = ₹4,800`, status) with confirmation card on writes.

### 5. Customer Payments (`search_job_payments`, `record_job_payment`)
- **Sample Inputs**:
  - Read: `"JOB-0005 balance evlo irukku?"` / `"Show Murugan payment status"`
  - Write: `"JOB-0005 ku 5000 UPI payment vanthuchu"` / `"Murugan balance 3000 cash collect pannu"`
- **Process**:
  1. `search_jobs(query=...)` & `search_job_payments(jobId/query)` verify pending balance and `job_payments:View`.
  2. `record_job_payment(jobKey, customerName, collectedAmount, paymentType, discount, settlementStatus)` checks `job_payments:Create`.
- **Output**:
  - Collection breakdown (paid vs pending balance) on read, or Payment Preview Card showing exact job, payment mode, and collected INR amount before saving.

### 6. Users (`Client`, `Driver`, `Loader/Unloader`, `Staff`), Crew Wages & Salary Configs (`create_user`, `create_salary_config`, `search_drivers`, `get_unsettled_crew`, `settle_crew_payout`)
- **Sample Inputs**:
  - Add User/Member: `"Add client Murugan 9876543210"` / `"Add driver Ravi 9876500001"` / `"Add loader Mani 9876511111"`
  - Salary Config: `"Set Ravi driver daily wage 800 200 bata"` / `"Mani loader salary config per day 600"`
  - Read: `"Which drivers have expiring licenses?"` / `"Pending driver salary list kaattu"`
  - Payout: `"Ravi driver ku 1500 salary plus 200 bata settle pannu"`
- **Process**:
  1. `create_user` verifies `settings:Create` (and `drivers:Create` when attaching a Driver profile) and shows the Orange Confirmation Card.
  2. `create_salary_config` verifies `salary_configs:Create`; `settle_crew_payout` verifies `financials:Create` (supports Driver, Loader/Unloader, Operator, Helper, Conductor).
- **Output**:
  - Orange Confirmation Card preview before saving Client/Driver/Loader accounts, Salary rules, or Crew payouts to PostgreSQL.

### 7. Maintenance Service Logs (`search_maintenance_types`, `get_maintenance_records`, `create_maintenance_reading`)
- **Sample Inputs**:
  - Read: `"TN56 last oil change eppo pannom?"` / `"List service types"`
  - Write: `"TN56 oil change service innaiku reading 14900 next 15500 log pannu"`
- **Process**:
  1. Lookup `search_vehicles("TN56")` and `search_maintenance_types("Oil Change")` (`maintenance:View`).
  2. Call `create_maintenance_reading(vehicleNumber="TN56", maintenanceTypeName="Oil Change", serviceDate=<today>, serviceReading=14900, nextServiceReading=15500)` (`maintenance:Create`).
- **Output**:
  - Service history table on read; Maintenance Log Preview Card on write.

### 8. Reports & Analytics (`get_reports_summary`)
- **Sample Inputs**:
  - `"Show dashboard summary"`, `"Indha maasam vehicle utilization report epdi irukku?"`, `"Driver payroll summary"`
- **Process**:
  1. Checks `reports:View` permission.
  2. Calls `get_reports_summary(reportType="dashboard" | "financial" | "vehicle_utilization" | "driver_payroll", fromDate, toDate)`.
- **Output**:
  - Concise KPI summary and top vehicle/driver highlights cleanly formatted without guessing missing periods.

### 9. Photo Upload OCR: Meter, Fuel Gauge & Expense Bill (`POST /api/ai/meter-readings/analyze` & `/prepare-save`)
- **Inputs**: Mobile/desktop photo (`image/jpeg`, `image/png`, `image/webp`) of a Tractor Hour Meter, Truck Odometer, Fuel Gauge, or Petrol/Repair Receipt + optional `vehicleHint`.
- **Process**:
  1. `.NET` uploads photo privately to **Cloudinary** (metadata stored in `tb_trams_ai_media_asset`, never raw base64 in DB).
  2. Python (`extract_meter_or_document`) routes strictly to a Vision-capable model (automatic failover from non-vision models to Gemini/OpenAI/Claude Vision).
  3. Extracts `meter_type`, `reading_value`, `unit`, `confidence`, `bill_amount`, `vendor_name`, `bill_date`, `category_hint`, and scans text for prompt-injection attacks (`injection_detected`).
  4. `.NET` fuzzy-matches `MatchedVehicleId` & current vehicle reading and shows the **Human Review Modal** (`RequiresReview = true`).
- **Output**:
  - User verifies/edits Vehicle, Reading Value, or Expense Amount -> clicks **Prepare Save Preview** -> Confirmation Card -> saved cleanly to PostgreSQL.

### 10. General Help, Unmatched Topics & Automatic Other-AI Failover
- **Inputs**:
  - `"How do I onboard a new driver in TRAMS?"` (App How-To)
  - `"Explain tractor 500-hour servicing checklist"` (Domain Advice)
  - Or requests where primary model fails/times out/hits rate limit.
- **Process**:
  1. Retrieval checks `ApprovedRagStore` (`AIDOCUMENT.md`, `TRAMS_API_Module_Reference.md`, `TRAMS_A_to_Z_Project_Document.md`, `TRAMS_AI_ENTRY_PLAYBOOK.md`).
  2. If the active model fails or returns empty text without tools while `allow_failover=true`, `ProviderRegistry` seamlessly delegates to the next healthy AI (`Local Ollama -> Gemini -> OpenAI -> Claude -> DeepSeek`) and sets `fallback_notice`.
  3. Answer is given clearly in the user's language (`EN` / `Tanglish` / `Tamil` / `Hindi`).
- **Output**:
  - Helpful verified answer with RAG source citations (or fallback notice if another AI model stepped in), plus option to **`Teach Local AI`** so repeated FAQ answers execute with `0` tokens via `[LOCAL_QA]`.

### 11. Rate Card Entry (`search_rate_cards`, `create_rate_card`)
- **Sample Inputs**:
  - `"Swaraj Nova (Tractor) Vehicle Number: TN36AB8461 and kalappai Implement Category and hour rate is 1000"`
  - `"Add rate card"` (prompts for: 1. Vehicle / Model, 2. Implement / Implement Category if applicable, 3. Client / Customer Name or General, 4. Unit Type, 5. Rate per Unit in INR)
- **Process**:
  1. Checks `rate_cards:Create`. Resolves Vehicle / Vehicle Type (`Swaraj Nova` / `TN36AB8461` / `Tractor`), optional Implement Category or Asset (`kalappai` / `IMP-0001`), optional Customer (or `General`), Unit Type (`Hours`, `Days`, `Kilometers`, `Acre`, `Trip`, `Load`, `Ton`, `Bag`, `Feet`, `Fixed`), and Rate per Unit (`₹1000`).
  2. Generates the **Orange Confirmation Card** with arranged field rows (`Rate Card Name`, `Vehicle`, `Implement Category`, `Client / Scope`, `Unit Type`, `Rate per Unit`).
- **Output**:
  - Saved to `tb_trams_rate_card` and `tb_trams_rate_card_item` in PostgreSQL only after user clicks **Confirm & Save Change** or confirms by voice.
