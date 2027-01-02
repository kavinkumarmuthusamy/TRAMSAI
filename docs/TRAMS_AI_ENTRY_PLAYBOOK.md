# TRAMS AI Complete Training Playbook (Input -> Process -> Output)

Use this approved training manual for **TRAMS AI** across **Local Learned Cache (`local-cache`)**, **Built-In Engine (`local-inbuilt`)**, **Local Ollama (`local`)**, and **Cloud AI (`gemini`, `openai`, `claude`, `deepseek`)** in English, Tanglish, Tamil, and Hindi.

![Token-Saving Local-First & Feedback Sequence](./images/trams-token-saving-sequence-flow.jpg)

![Write Safety & Meter OCR Pipeline](./images/trams-write-safety-meter-ocr.jpg)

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

### 4. Rental Job Orders, Multi-Day Dispatch & Updates (`search_customers`, `search_jobs`, `get_job_details`, `get_client_details`, `create_job`, `update_job`, `update_job_status`)
- **Sample Inputs**:
  - Client & Unpaid Jobs: `"Murugan client details"`, `"Murugan unpaid jobs"`, `"Client not paid jobs list"`
  - Create (Single or Multi-Day): `"Murugan customer ku TN56 tractor 4 hours 1200 rate la innaiku job create pannu"` / `"Create job for Murugan TN56 2026-12-26 to 2026-12-28 5 hours rate 1000"` / `"Create job for Murugan TN56 3 days 8 hours rate 1000"`
  - Update / Extend Across Days: `"Update JOB-0005 add 2 days"` / `"Extend JOB-0005 to 2026-12-29 end reading 1265 Completed"`
- **Process**:
  1. Lookup `get_client_details` / `search_customers` / `search_jobs(unpaidOnly=true)` for client billing details & unpaid job lists.
  2. Call `create_job` (supports single day OR multi-day `jobEndDate` / `numberOfDays` up to 31 days) or `update_job` (extends daily logs, updates dates, status, readings, quantity, rate, or location) after validating schedules and permissions (`jobs:Create` / `jobs:Edit`).
- **Output**:
  - Client statement with billed/paid/pending totals & unpaid job list, or Orange Confirmation Card showing all added/updated days and total INR before saving.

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
  - Write (Vehicle or Implement, reading optional): `"TN56 oil change service innaiku reading 14900 next 15500 log pannu"` / `"Maintance recode add TN56 oil change"` / `"5 kalappai maintenance service reading 200 next 500"`
- **Process**:
  1. Supports Vehicle OR Implement Asset (`implementName`), accepts optional `serviceReading`, and enforces `nextServiceReading >= serviceReading` when both are provided (`maintenance:Create`).
- **Output**:
  - Service history table on read; Maintenance Log Preview Card on write.

### 8. Financial, Outstanding, Operations & AI Training Reports (`get_reports_summary`, `get_ai_training_report`)
- **Sample Inputs**:
  - `"Show dashboard summary"`, `"Financial report"`, `"Client outstanding unpaid report"`, `"Expense report"`, `"Indha maasam vehicle utilization report"`, `"Driver payroll report"`, `"AI training report"`
- **Process**:
  1. Checks `reports:View` (`expenses:View` for expense summary, `jobs:View` for `customer_outstanding`, `ai_usage:View` for AI training/usage metrics).
  2. Calls `get_reports_summary(reportType="dashboard" | "financial" | "vehicle_utilization" | "driver_payroll" | "customer_outstanding" | "expenses", fromDate, toDate, query)` or `get_ai_training_report(days=30)`.
- **Output**:
  - Concise INR breakdown (`0` cloud tokens via `local_learner`) or AI usage/zero-token training savings summary.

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
  - `"add the rate card 5 kalappai ( hour -rs 1000)"` (Implement Asset or Category ONLY — no vehicle required; applies to all vehicles using that implement/category!)
  - `"add rate card kalappai hour 1000, acre 1500, waiting 200"` (Multi-unit rate lines!)
  - `"Swaraj Nova (Tractor) Vehicle Number: TN36AB8461 and kalappai Implement Category and hour rate is 1000"` (Optional paired Vehicle + Implement)
  - `"Add rate card"` (Prompts cleanly: ANY 1 of Vehicle Type / Vehicle / Implement Category / Implement Asset is compulsory; Client is optional/General; 1, 2 or more billing rate lines supported)
- **Process**:
  1. Checks `rate_cards:Create`. Resolves ANY 1 target (`VehicleType`, `Vehicle`, `ImplementationMaster` category like `kalappai`, or `ImplementAsset` like `5 kalappai` / `5KA001`) via explicit args or `targetQuery` across all 4 tables, plus optional Vehicle + Implement pairing and optional Client.
  2. Builds 1 or more `RateCardItem` unit lines (`unitType`/`ratePerUnit` or `rateItems`) plus optional `waitingChargePerHour` and generates the **Orange Confirmation Card**.
- **Output**:
  - Saved to `tb_trams_rate_card` and `tb_trams_rate_card_item` in PostgreSQL only after user clicks **Confirm & Save Change** or confirms by voice.

---

### 12. Screen Validation Rules Enforced Before Confirmation Card
TRAMS AI (`AiWritePreviewService` + local parsers) rejects invalid requests upfront with clear screen-matching messages instead of building broken confirmation cards:
- **Expenses**: `title` <= 150 chars, `amount` >= ₹0.01, `paymentMode` <= 50 chars, `vendorName` <= 150, `billNumber` <= 100, `description` <= 500; optional `Vehicle` and `Implement Asset` are mutually exclusive.
- **Maintenance**: `Vehicle` XOR `Implement Asset` (at least one required, never both); `serviceReading >= 0`, `nextServiceReading >= 0`, and **`nextServiceReading >= serviceReading`**.
- **Vehicle Meter**: `readingValue >= 0`; emits a review warning row when lowering below `CurrentKilometers`.
- **Jobs & Status**: `EndReading >= StartReading` (>= 0); `Completed` job with `StartReading` requires `EndReading`; `Scheduled` requires `jobStartDate >= today` and blocks same-vehicle same-date double-booking; blocks `Inactive`/`Maintenance` vehicles; validates named implements exist and are compatible; matches Rate Card strictly by requested `unitType` (`Trip`, `Hours`, `Acre`, etc.) — **if no matching rate card exists and the user did not enter a rate/amount**, TRAMS AI pauses cleanly and asks the user either for the per-trip/unit amount (`1500` in the next reply completes the job automatically) OR to add/update a Rate Card first; enforces mandatory RateCard `MinUnits`; `Cancelled` jobs cannot be modified and jobs with payments or settled crew payouts cannot be cancelled.
- **Job Payments**: `collectedAmount >= 0`, `discount >= 0`, sum `> 0` and **`<= remaining balance`**; blocked on `Cancelled` or already-settled jobs.
- **Users / Drivers**: `phoneNo` and `alternatePhoneNo` must match 10-digit Indian mobile (`^[6-9]\d{9}$`, `+91`/leading `0` normalized); explicit `email` must be valid format (`<= 150`); optional Driver `licenseNo` must be 6–50 chars (`[A-Z0-9\s-]`); `experienceYears` must be `0–80`.
- **Salary Configs & Payouts**: `salaryAmount >= 0.01` (`<= 100` for `Percentage_Of_Job_Amount`); `defaultBata >= 0`; `effectiveTo >= effectiveFrom`; **`isTemporaryOverride = true` requires BOTH a Staff User (`userId`/`crewName`) AND `effectiveTo`**; `settle_crew_payout` validates `amount >= 0.01`, `incentive >= 0`, and pending unsettled `jobCrewId` ownership.
- **Rate Cards**: ANY 1 of 4 targets (`VehicleType`, `Vehicle`, `ImplementMaster`, `ImplementAsset`), optional Vehicle+Implement pairing, optional Customer (`General` default), `waitingChargePerHour >= 0`, `MinUnits >= 0`, positive `UnitRate`, and no duplicate `(ChargeType, UnitType)` lines.

---

### 13. Maintenance, Expense, Salary & Profit Calculations (`get_salary_calculation`, `get_expense_and_profit_calculation`, `get_maintenance_due_calculation`)
TRAMS AI performs both **live database calculations** (at `0` cloud tokens via `.NET` read tools) and **standalone formula calculations** (for custom/hypothetical numbers):
- **Monthly Salary & Payroll Pro-ration (`get_salary_calculation`)**:
  - `EffectiveMonthlyDays = max(0, DaysInMonth - DailyWageOverrideDays)`
  - `ProratedMonthlyPay = round(MonthlyFixedBase * EffectiveMonthlyDays / DaysInMonth, 2)`
  - `GrossCalculatedPay = ProratedMonthlyPay + DailyWageEarned + OtherJobWagesEarned + BataTotal`
  - `NetBalanceDue = max(0, GrossCalculatedPay - PaidAndDeducted)` (tracks Salary + Bonus + Incentives - Withdrawals - Fines + pending Unsettled Job Wages).
- **Maintenance Service Interval & Spend (`get_maintenance_due_calculation`)**:
  - `RemainingToService = NextServiceReading - CurrentKilometers` -> `OVERDUE` if `<= 0`, `Due Soon` if `<= 250`, else `OK`.
  - Sums maintenance-linked expenses (`VehicleMaintenanceRecordId != null` or Maintenance/Repair/Spare/Service categories) when `expenses:View` is permitted.
- **Expense Breakdown & Net Operating Profit (`get_expense_and_profit_calculation`)**:
  - Splits total spend into **Fuel**, **Maintenance/Repair**, and **Other/General**, grouped by category, payment mode, and vehicle.
  - When `reports:View` and `financials:View` are permitted, calculates `NetOperatingProfit = TotalJobRevenue - TotalExpenseAmount - CrewPayrollNetPaid`.

---

### 14. Cross-Table Joined Reporting & Multi-Filter Engine (`query_unified_report`)
For complex reports that combine multiple modules or filter across specific dimensions in **one unified query**, TRAMS AI calls `query_unified_report` (EF Core LINQ joins across `Jobs`, `Users/Customers`, `JobVehicleLogs`, `Vehicles/VehicleTypes/Brands/FuelTypes`, `ImplementAssets/ImplementationMasters`, `RateCards`, `JobBillingItems`, `AdditionalJobs`, `JobCrewAssignments/Drivers/Roles/SalaryConfigs`, `JobPayments`, `Expenses/ExpenseCategories`, `VehicleMaintenanceRecords/MaintenanceTypes`, `AmountTallies`, and `TenantMasters` — zero raw model-generated SQL):
- **Report Modes (`reportType`)**: `comprehensive` (all permitted tables), `jobs`, `vehicle`, `client`, `crew`, `implement`, `expenses`, `maintenance`, `payments`, `unpaid`, `profit`.
- **Cross-Table Groupings (`groupBy`)**: `none`, `client`, `vehicle`, `driver`, `implement`, `category`, `date`.
- **Particular Multi-Filters**: `fromDate`, `toDate`, `customerName`, `vehicleNumber`, `vehicleTypeName`, `brandName`, `fuelTypeName`, `implementName`, `implementCategory`, `crewName`, `roleName`, `jobKey`, `jobStatus`, `paymentStatus` (`unpaid`/`paid`/`partial`), `paymentMode` (`UPI`/`Cash`/`Bank`), `expenseCategory`, `maintenanceType`, `workLocation`, `query`, and `tenantName` (Developer only).
- **Security**: Enforces `reports:View` at the gate plus per-slice module RBAC (`jobs:View`, `job_payments:View`, `vehicles:View`, `implements:View`, `drivers:View`, `expenses:View`, `maintenance:View`, `financials:View`) and Driver-only self-scoping.

---

### 15. Everyday Natural Prompts, Fast Smart Replies & UI Prompt/Card Editing
Normal fleet owners, drivers, and supervisors do **not** need robotic commands or form jargon. Everyday casual shorthand works instantly at `0` cloud tokens:
- **Casual Expenses**: `"Diesel 2500 TN56 UPI"`, `"Toll 350 cash"`, `"Puncture 300"`, `"Tea snacks 150"`, `"TN56 oil 800 cash"` -> instant Orange Confirmation Card (`create_expense`).
- **Casual Payments**: `"Murugan 5000 kodutharu UPI"`, `"JOB-0005 3000 paid"`, `"Murugan balance evlo?"` -> records payment or returns unpaid client statement.
- **Casual Rental Jobs**: `"Murugan TN56 4 hours 1200"`, `"Selvam TN56 3 days"` -> instant `create_job` preview (`create_job`).
- **Casual Meter & Service**: `"TN56 14850 km"`, `"TN56 oil change"` -> `update_vehicle_meter_reading` or `create_maintenance_reading`.
- **Casual People & Payroll**: `"Client Murugan 9876543210"`, `"Driver Ravi 9876500001"`, `"Ravi advance 1000"`, `"Mani 500 bata"` -> `create_user` or `settle_crew_payout`.
- **UI Prompt Edit & Confirmation Card Edit**:
  - Click **Edit** (`Pencil`) on any sent chat message or voice transcript to load it back into the prompt box (`Edit & Send`), or tap any **Quick Fill** chip to prefill and adjust values before sending.
  - Inside any non-destructive **Orange Confirmation Card**, click **Edit Details** / **Edit** to adjust fields (Amount, Title, Payment Mode, Vehicle, Dates, Units, Status, etc.) directly and call `POST /api/ai/actions/{proposalId}/revise` with full server-side RBAC, validation, and fresh confirmation token before saving.

---

### 16. Universal Question, Verification & Entity Lookup Playbook (All Modules — Strict Match Accuracy)
Whenever a user asks a **question**, types `"give that details"`, `"check"`, `"matched?"`, `"any irukka?"`, or copies a record label from an earlier AI reply (such as `"TN36AZ5470 — Ashok Leyland (Lorry)"`, `"5KA001 — 5 kalappai"`, `"JOB-0005"`):
1. **Read First — Never Hijack to Write Forms**:
   - Phrases like `"TN36AZ5470 — Ashok Leyland (Lorry) rate card"`, `"TN36AZ5470 rate card have give that details"`, `"salary config give details"`, `"JOB-0005 payment details"`, or `"give driver details"` ALWAYS execute the module's **READ** tool (`search_rate_cards`, `search_salary_configs`, `search_job_payments`, `search_drivers`, etc.) — never an entry creation prompt.
2. **All-Module Lookup & Filter Matrix**:
   - **Rate Cards (`search_rate_cards`)**: `"TN36AZ5470 rate card"`, `"TN36AB8461 rate card"`, `"Lorry rate card"`, `"5 kalappai rate card"`, `"rate card list"` -> resolves direct vehicle cards, matching `VehicleType` cards, or attachable implement cards (`IsImplement == true`). If a `Lorry` has no card while only a `Tractor` card exists, returns `0` matches with an explicit non-match explanation.
   - **Vehicles & Masters (`search_vehicles`, `search_vehicle_masters`)**: `"vevhicel list"`, `"TN36AZ5470 — Ashok Leyland (Lorry)"`, `"Lorry details"`, `"vehicle brands"`, `"vehicle types"`, `"fuel types"`, `"vehicle categories"`.
   - **Implements & Masters (`search_implements`)**: `"5KA001 — 5 kalappai"`, `"IMP-0001 details"`, `"implement masters list"`, `"kalappai implement"`.
   - **Jobs, Payments & Waiting Charges (`search_jobs`, `search_job_payments`, `search_waiting_charges`)**: `"JOB-0005"`, `"JOB-0005 hours details?"`, `"JOB-0005 payments"`, `"payment collection today"`, `"JOB-0005 waiting charges"`.
   - **Expenses & Categories (`search_expenses`, `get_expense_summary`, `search_expense_categories`)**: `"TN36AB8461 diesel?"`, `"yesterday diesel expense evlo?"`, `"expense summary this month"`, `"expense categories list"`.
   - **Maintenance & Service Types (`get_maintenance_records`, `search_maintenance_types`)**: `"TN36AB8461 maintenance details"`, `"IMP-0001 service history"`, `"maintenance types list"`.
   - **Drivers, Users, Clients, Roles, Salary, Payroll & Bank (`search_drivers`, `search_users`, `get_client_details`, `search_roles`, `search_salary_configs`, `search_payroll_tallies`, `search_bank_accounts`, `get_unsettled_crew`)**: `"Ravi driver details"`, `"expiring licenses"`, `"Murugan balance evlo?"`, `"Owner role users"`, `"Loader list"`, `"Ravi salary config"`, `"Ravi payout history"`, `"Ravi bank account"`, `"unsettled crew wages"`.
   - **Organizations & System Logs (`search_organizations`, `search_system_logs`)**: `"organizations list"`, `"login history"`, `"data audits"`, `"error logs"` (strict Developer RBAC).
3. **Strict Non-Substitution Rule**:
   - When `TotalCount == 0` for a specific vehicle, implement, job, client, or driver query, state clearly that no matching record was found for that target — never show another record from the database as if it matched.

---

### 17. Role Permissions, Multi-Turn Context & Smart Formula FAQ
- **Multi-Turn Follow-ups**: Users can ask about `"this vehicle"`, `"same vehicle"`, `"its rate card"`, or `"same job payments"` right after discussing a vehicle or job, and TRAMS AI resolves the active vehicle plate (`TN36AB8461`) or job key (`JOB-0005`) automatically.
- **Relative Date Intelligence**: Supports `today` (`innaiku`), `yesterday` (`nethu`), `day before yesterday` (`mundhanaal`), `this week`, `last week` (`pona vaaram`), `this month` (`indha maasam`), `last month` (`pona maasam`), named months (`November`), and explicit `YYYY-MM-DD` ranges.
- **Role Scope & Data Privacy**:
  - **Driver Role**: Can view only their assigned rental jobs (`search_jobs`), their own unsettled/settled payroll & salary calculations (`get_salary_calculation`), and enter approved operational items if granted; company revenue, other drivers' pay, and full client ledgers remain hidden.
  - **Owner / Admin / Dispatcher**: Full company-scoped access across permitted menus (`rate_cards`, `vehicles`, `implements`, `jobs`, `expenses`, `maintenance`, `financials`, `reports`).
  - **Developer Role**: System-wide access plus cross-organization queries (`tenantName`) and system/data audit logs (`search_system_logs`).
- **Additional Instant Formulas (`0` tokens)**:
  - **Vehicle Mileage & Fuel Cost/km**: `Mileage = Distance (km) / Fuel (litres)` and `Cost per km = Total Fuel Cost / Distance (km)`.
  - **Job Billing with Discount & Balance**: `Net Total = max(0, (Qty * Rate) + Waiting - Discount)`, `Balance = max(0, Net Total - Paid)`.
  - **Driver Percentage Share + Bata**: `Crew Earning = (Job Amount * Percentage / 100) + Bata`.

---

### 18. Multi-Photo (1–3) Vehicle & Implement Onboarding + Studio Cutout (`create_vehicle`, `create_implement`)
- **Sample Inputs (1 to 3 Photos Uploaded Together)**:
  - Vehicle Bundle: Photo 1 (`Mahindra NOVO 755 DI` / `Swaraj 855 FE` tractor) + Photo 2 (`TN36BT9246` / `TN36AT4609` bolted plate) + Photo 3 (Hour Meter `1732.5` / `9110.5 HOURS`).
  - Implement Photo: `SV Rotavator`, `3 Tyne / 5 Tyne Kalappai`, `Spring Cultivator`, or `Private Carrier Tractor Trailer` photographed outdoors against greenery or tarps.
- **Process**:
  1. `TRAMSAPI` (`POST /api/ai/meter-readings/analyze`) accepts 1–3 photos (`files`), stores them privately in Cloudinary, and sends them together to `TRAMSAI`.
  2. `TRAMSAI` combines multi-angle Vision extraction, **Indian RTO & Plate-Color Fuel Decoding (`rto_decoder.py`)**, Indian tractor/EV/CNG/truck knowledge base (`asset_cracker.py`), and **3rd-Party Multi-AI Consensus (`POST /api/v1/assets/enrich` & `POST /api/ai/assets/enrich`)** across enabled providers (`gemini`, `openai`, `claude`, `deepseek`, `local`):
     - Confirms single & joined fuel combinations (`Electric` for green plates, `Diesel`, `Petrol`, `CNG`, `LPG`, `Petrol + CNG`, `Petrol + LPG`, `Petrol + Electric`, `Diesel + Electric`).
     - Decodes Indian State + RTO Office (e.g. `TN36` -> `Gobichettipalayam, Tamil Nadu`, `BH` Bharat Series) & ownership cues (`Black` plate -> `Rental`, `Yellow` -> Commercial).
     - Enriches Category, Vehicle Type, Brand, Model, Supports Implements, Recommended Top Speed, Power/Capacity, and Service Interval from even **one single clue** across the AI Photo Modal, Chat (`enrich_asset_specs`), and `+ Add Vehicle` / `+ Add Implement` screens (`onAsyncEffect`).
  3. `studio_image.py` pre-crops around the machine subject (`subject_bbox`), removes cluttered foliage/tarp backgrounds via Render-safe ONNX (`silueta.onnx` lazy-cached with bundled offline `u2netp.onnx` + GrabCut fallback), enhances clarity (`CLAHE` + sharpening), and centers onto a `960x720` transparent catalog PNG uploaded back to Cloudinary.
- **Output & Save**:
  - The review modal lets users toggle **Studio Cutout** vs **Original Photo #1/#2/#3**, switch **Plate Color** or **Single/Joined Fuel Chips**, inspect **3rd-Party AI & RTO Badges**, trigger **AI Collect Missing Specs**, and review/confirm the **Orange Confirmation Card** (`create_vehicle` or `create_implement`). After confirmation, `TRAMSAPI` creates approved missing masters safely (never conflating `"Petrol + CNG"` with `"Petrol"`) and saves the chosen permanent photo and `TopSpeed` onto the new `Vehicle` or `ImplementAsset`.



---

## 18. Open-Source Data APIs & Clean Brand Photo Onboarding (`v3.1`)

TRAMS AI integrates **8 zero-API-key open-source / public government APIs** routed zero-token via `app/orchestrator/inbuilt_open_data.py` and `app/services/open_data_apis.py` (15–60 min TTL cache):

1. **Open-Meteo Weather & Field Suitability (`open-meteo`)** — Live temp, rain chance, wind & 3-day forecast + ploughing/rotavating/earthmoving/lorry suitability notes (`"Coimbatore weather today"`, `"Erode mazhai varuma?"`).
2. **OpenStreetMap Nominatim + OSRM Routing (`osrm-nominatim`)** — Driving distance (km), travel time, one-way & round-trip estimated fuel liters & ₹ cost (`"Distance from Erode to Coimbatore lorry mileage 4.5"`).
3. **India Post PIN Code API (`india-post`)** — Verified District, State, Division & Post Offices (`"Pincode 600001 details"`).
4. **NHTSA vPIC Vehicle Spec API (`nhtsa-vpic`)** — 17-character VIN/Chassis decoding (also auto-triggered in `enrich_asset_specs`) and brand model lists (`"Decode VIN 1HGBH41JXMN109186"`, `"John Deere models"`).
5. **Wikipedia Open REST v1 (`wikipedia-rest`)** — Verified summaries for machinery, implements, brands, EVs & AdBlue (`"What is a rotavator?"`).
6. **Frankfurter ECB FX Rates (`frankfurter-ecb`)** — Live currency conversion for imported spares & equipment (`"250 USD to INR"`).
7. **Nager.Date Public Holidays (`nager-date`)** — Public holiday calendar with India national calendar fallback for crew roster/holiday bata planning (`"Public holidays 2026 India"`).
8. **Wikimedia + Wikipedia + Bing Brand Image Finder (`wikimedia-catalog`)** — Clean public HTTPS brand/model reference photos during onboarding (no background-removed studio cutouts; SVGs/logos/watermarks/private IPs filtered out).

### Key Routing & UX Rules
- Open-data queries run before paid cloud LLMs (`provider_key="open-data"`, `0` tokens) only when no database write/entity collision exists.
- `AiMeterPhotoModal` keeps `generateStudioImage=false` and lets users pick between **Brand Photo (Internet)** (with up to 4 candidates + refresh) and **Uploaded Photo (`#1..#3`)**, validated with SSRF protection in `.NET` before persisting.
- Secondary-provider quota/billing errors (`HTTP 429` / `400`) are suppressed from `fallback_notice` whenever at least one configured AI provider succeeds.
- Neutral placeholders with `Tab · Try` autofill (`SampleTextField`) and dynamic company/trained starter cards prevent hardcoded personal names or plates across UI/API/AI prompts.

---

## 19. Cross-Table Gap Audits, Fuzzy Disambiguation, All-Column Edits & Universal Edit Prefill (`v4.0`)

![TRAMS AI — Cross-Table Gap Audits, Fuzzy Correction & Disambiguation](./images/trams-gap-joins-disambiguation.jpg)

### 19.1 11 Zero-Token Cross-Table Gap & Anti-Join Queries (`gapType`)
Executed via `query_unified_report` inside `AiRepository.UnifiedReports.Gaps.cs` with strict tenant isolation & live RBAC (`rate_cards:View`, `salary_configs:View`, etc.):
- `implements_without_rate` — `"implementation list give not maped the rate"`
- `vehicles_without_rate` — `"vevical list without rate card"`
- `assets_by_rate_unit` (`unitType`) — `"hr charge vevical or implemantation list"`
- `idle_vehicles` / `idle_implements` — assets with zero active jobs in period
- `vehicles_without_maintenance` — vehicles with zero logged service records
- `drivers_without_salary_config` — active crew missing both user-specific & role-default rules
- `drivers_expiring_license` — missing, expired, or expiring-within-30-days licenses
- `jobs_without_crew` — non-cancelled jobs without driver/crew assignment
- `expenses_without_asset` — unassigned general expenses
- `inactive_assets` — vehicles & implements in `Maintenance` or `Inactive` status

Plus direct zero-token status/payment filters: `"job cancle list"` (`jobStatus="Cancelled"`), `"scheduled/completed/in progress jobs"`, and `"kavin client not pay job list"` (`paymentStatus="unpaid"`, `customerName="kavin"`).

### 19.2 Fuzzy Spelling Correction & Disambiguation Confirmation Chips
- `fuzzy_corrector.py` repairs field/status typos (`cancle`/`cancled`/`rattu`, `maped`/`unmaped`, `fiels`, `coloum`, `houly`, `chargs`, `ratecard`, `impl`, `inactiv`, `unusd`, `unassignd`, `expierd`) while protecting plates, `IMP-xxxx` codes, and pinned ID tokens (`customerid`, `vehicleid`, `implementassetid`, `userid`, `ratecardid`, `jobid`, `expenseid`).
- `AiFuzzyEntityMatcher` auto-resolves a **single** fuzzy hit with `*Auto-Matched:*` and returns `NeedsClarification: true` with clickable confirmation chips (`ClarificationOptions`) when **multiple** clients, vehicles, or implements match; tapping a chip re-enters zero-token via pinned ID.

### 19.3 Implement Code Guard, All-Column Edits & Universal Edit-Card Prefill
- `inbuilt_rate_card_parser.py` masks `"Duck Foot"` (never misparsed as `Feet`), extracts `IMP-xxxx` / `EQP-xxxx`, computes slash rates (`rs 900 / 1 hr` → `Hours: 900`, `rs 1800 / 2 hrs` → `Hours: 900`), and preserves `targetQuery` on explicit `add rate card ...` unlabeled queries.
- `inbuilt_update_parsers.py` routes `"update vehicle ..."`, `"edit implement IMP-0008 ..."`, `"update rate card ..."`, and `"edit customer/driver/loader ..."` straight to `update_vehicle`, `update_implement`, `update_rate_card`, and `update_user` (`status Maintenance` safe).
- `AiProposalCard.tsx` + `AiWritePreviewService.Edit.cs` prefill **every Preview field** (incl. `Rate Card Name`, `.00` cleanup, and label-match fallback) with live DB `<select>` dropdowns, Rate Card target mutual-exclusivity sync, and inline screen validations.
- `image_selector.py` runs 2-stage pixel + Vision-AI contact-sheet catalog selection with a 6h `_DEAD_URL_CACHE` (eliminating dead 404/watermark images).
- **Verified Snapshot (`2027-01-02`)**: `53` tools (`33` Read / `20` Write), `23` `AiController` endpoints, `TRAMSAPI.Tests` `58/58`, `TRAMSAI` pytest `102 passed`, `TRAMSUI` build `2,231 modules / 0 errors`.
