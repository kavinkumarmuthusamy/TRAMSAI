# TRAMS AI — System Design, Flowcharts & Architecture Guide (`AIDOCUMENT`)

**Document Version:** `4.0` *(Synced with Implemented Codebase)*  
**Last Updated:** `2027-01-02`  
**Stack Covered:** `TRAMSUI` (`React + TypeScript + Vite`) ↔ `TRAMSAPI` (`.NET 10 Clean Architecture` + `PostgreSQL` + `Cloudinary`) ↔ `TRAMSAI` (`Python FastAPI`)  

> [!IMPORTANT]
> **Security First by Design:** Python (`TRAMSAI`) and Cloud LLMs **never connect directly to PostgreSQL** and **never trust tenant IDs, roles, or permissions sent from the browser or model**. All authentication, live RBAC enforcement, tenant scoping, database reads, write previews, confirmation tokens, and audit logging happen exclusively inside `TRAMSAPI` (`.NET 10`).

---

## Table of Contents
1. [Total System Architecture (Diagram + Technical Design)](#1-total-system-architecture-diagram--technical-design)
2. [Local-First Token Saving Decision Flowchart & Chart](#2-local-first-token-saving-decision-flowchart--chart)
3. [Token-Saving Local-First & Feedback Loop (Sequence Flow)](#3-token-saving-local-first--feedback-loop-sequence-flow)
4. [Write Action Safety & Meter OCR Pipeline](#4-write-action-safety--meter-ocr-pipeline)
5. [Multilingual Normalizer & Voice Assistant Pipeline](#5-multilingual-normalizer--voice-assistant-pipeline)
6. [PostgreSQL AI Data Model (7 Tables — `tb_trams_ai_*`)](#6-postgresql-ai-data-model-7-tables--tb_trams_ai_)
7. [Complete 53-Tool Allowlist & RBAC Permission Matrix](#7-complete-53-tool-allowlist--rbac-permission-matrix)
8. [Multi-Provider Failover, Keep-Alive & Environment Configuration](#8-multi-provider-failover-keep-alive--environment-configuration)
9. [API Endpoint Reference & Planned Extensions](#9-api-endpoint-reference--planned-extensions)
10. [Complete Screen Inventory, Validations & Use Cases](#10-complete-screen-inventory-validations--use-cases)
11. [TRAMSUI Responsive Multi-Screen & Quick AI Architecture](#11-tramsui-responsive-multi-screen--quick-ai-architecture)
12. [Free Open-Source Data APIs & 2-Stage Brand Photo Onboarding](#12-free-open-source-data-apis--smart-brand-photo-onboarding)
13. [Cross-Table Gap Audits, Fuzzy Correction, Disambiguation & All-Column Edits (`v4.0`)](#13-cross-table-gap-audits-fuzzy-correction-disambiguation--all-column-edits-v40)
14. [Bulk Data Import, Voice Studio Redesign & Verified Test Coverage](#14-bulk-data-import-voice-studio-redesign--verified-test-coverage)

---

## 1. Total System Architecture (Diagram + Technical Design)

![TRAMS AI — Total System Architecture](./images/trams-total-system-architecture.jpg)

### Technical & Logical Design Principles
1. **Strict Separation of Authority**: `TRAMSUI` captures natural language, voice, documents/spreadsheets, and photos across every workspace screen (`DashboardLayout`, `DriverLayout`, and `AiQuickDrawer`) and displays reviewable diffs (`AiProposalCard` with universal Preview-to-Edit prefill, real lookup `<select>` dropdowns, target mutual-exclusivity sync, and inline screen validations); `TRAMSAPI` (`.NET 10`) authenticates JWTs, resolves live company permissions via `AiPermissionChecker`, owns all **53 allowlisted tools (`33` Read + `20` Write Previews)**, persists audit logs, and commits data via existing business services; `TRAMSAI` (`Python FastAPI`) handles fuzzy NLP normalization, `local-inbuilt` zero-token routing (including 11 gap audits, rate-card slash parsing & all-column edit parsers), `local-cache` replay, approved RAG search, local Ollama execution, cloud failover, 2-stage visual/Vision-AI catalog image selection, and hybrid OCR without ever holding PostgreSQL credentials.
2. **Defense-in-Depth Security**: Browser-supplied or LLM-supplied tenant IDs/roles are never trusted; every read/write executes under the authenticated user's live DB RBAC matrix, and secrets/API keys remain isolated inside server `.env` and encrypted host config.
3. **Interactive Color-Coded Component Map**:

```mermaid
flowchart TB
    classDef ui fill:#ecfdf5,stroke:#059669,color:#064e3b,stroke-width:2px
    classDef dotnet fill:#eff6ff,stroke:#2563eb,color:#1e3a8a,stroke-width:2px
    classDef db fill:#f0fdfa,stroke:#0d9488,color:#134e4a,stroke-width:2px
    classDef python fill:#f5f3ff,stroke:#7c3aed,color:#4c1d95,stroke-width:2px
    classDef localai fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    classDef cloud fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:2px
    classDef guard fill:#fee2e2,stroke:#dc2626,color:#7f1d1d,stroke-width:2px

    subgraph UI["TRAMSUI — React + Vite SPA"]
        CHATUI["AiAssistantPage & AiQuickDrawer\n(Mobile & Desktop + All Operational Screens)"]:::ui
        VOICE["Voice Studio\n(useAiVoiceAssistant + Siri/Gemini Overlay)"]:::ui
        PHOTO["AiMeterPhotoModal\n(Hour Meter / Odometer / Fuel / Bill / DL Review)"]:::ui
        GOV["AiUsageAndGovernanceTab\n(Metrics, Audits, Training Rules)"]:::ui
    end

    subgraph API["TRAMSAPI — .NET 10 Security & Business Core"]
        CTRL["AiController (/api/ai/* · 23 Endpoints)\nJWT Auth + AiLimiter Rate Limit"]:::dotnet
        PERM["AiPermissionChecker\nLive PostgreSQL Role & Menu Check"]:::dotnet
        ORCH["AiChatService\nMulti-Hop Orchestrator + Clarification Chips"]:::dotnet
        TOOLS["AiToolRegistry + Executors\n(33 Read Tools + 20 Write Previews)"]:::dotnet
        CONFIRM["AiWriteConfirmationService\nSingle-Use Token + Version Hash Lock"]:::dotnet
        FEED["AiFeedbackUsageService\nAdmin Approval -> [LOCAL_SKILL] / [LOCAL_QA]"]:::dotnet
        METER["AiMeterService\nParallel Upload + OCR & Review Card Builder"]:::dotnet
        WAKE["AiKeepAliveHostedService\nAuto Wake-Up Monitor (14 min cycle)"]:::dotnet
    end

    subgraph STORAGE["Data & Media Storage"]
        PG[("PostgreSQL\nBusiness Tables + 7 tb_trams_ai_* Tables")]:::db
        CLD[("Cloudinary\nPrivate Signed Asset Storage")]:::db
    end

    subgraph PY["TRAMSAI — Python FastAPI Engine (X-Internal-Service-Token)"]
        NORM["Language Normalizer\n(EN / Tamil / Hindi / Tanglish + Typo & Date Fixes)"]:::python
        RAG["ApprovedRagStore\n(TRAMSAPI/Document & Playbook Markdown Index)"]:::python
        INJ["Security Guard\nInjection Neutralizer & Secret Redactor"]:::guard
        LOCAL1["Stage 1: Local Learner\n(local-cache: [LOCAL_SKILL] & [LOCAL_QA] = 0 Tokens)"]:::localai
        INBUILT["Stage 2: Inbuilt NLP & Hybrid OCR\n(local-inbuilt: All-Module Lookup, Math & Slip OCR)"]:::localai
        LOCAL2["Stage 3: LocalOllamaProvider\n(Self-Hosted Ollama = 0 External Tokens)"]:::localai
        CLOUDF["Stage 4: Cloud ProviderRegistry\nGemini -> OpenAI -> Claude -> DeepSeek"]:::cloud
    end

    CHATUI & VOICE & PHOTO & GOV -->|"HTTPS Bearer JWT + X-Tenant-Id"| CTRL
    CTRL --> PERM --> ORCH
    CTRL --> CONFIRM
    CTRL --> FEED
    CTRL --> METER
    WAKE -.->|"GET /health & /api/v1/warmup"| PY

    ORCH <-->|"Multi-Hop JSON + Tool Outputs"| NORM
    METER -->|"Parallel Upload + Base64 Image"| CLD
    METER -->|"POST /api/v1/ocr/meter"| INJ
    ORCH --> TOOLS
    TOOLS -->|"Authorized Reads & Confirmed Writes"| PG
    FEED -->|"Approved Hints & Usage Logs"| PG
    CONFIRM -->|"Executed Record + Audit Logs"| PG

    NORM --> RAG --> LOCAL1
    LOCAL1 -->|"Unmatched"| INBUILT
    INBUILT -->|"Complex / Novel Query"| LOCAL2
    LOCAL2 -->|"Disabled or Offline"| CLOUDF
```

### Layer Color Guide
- **Emerald / Mint Green:** User-facing SPA (`TRAMSUI`) and zero-token local execution (`local-cache` + optional `LocalOllamaProvider`).
- **Cobalt Blue:** `.NET 10` identity, permission verification, write-proposal state machine, and business services.
- **Deep Violet:** `Python FastAPI` orchestration, multilingual normalization, and RAG retrieval.
- **Warm Amber:** External cloud AI failover chain (`Gemini -> OpenAI -> Claude -> DeepSeek`).
- **Crimson Red:** Prompt-injection neutralization, secret redaction, and RBAC security blocks.

---

## 2. Local-First Token Saving Decision Flowchart & Chart

External cloud API tokens are paid and rate-limited. Every incoming chat message flows through a **3-Stage Token-Saving Funnel** inside [chat_service.py](file:///d:/workspace/NavShift/TRAMSAI/app/orchestrator/chat_service.py) before a single cloud token is spent:

```mermaid
xychart-beta
    title "External Cloud Tokens Consumed Per Query (Illustrative vs Live Usage Log)"
    x-axis ["Local Learned Cache", "Local Ollama LLM", "Cloud Static QA", "Cloud Tool Read (2-Hop)"]
    y-axis "External Cloud API Tokens (0 = Free Locally)" 0 --> 1200
    bar [0, 0, 450, 950]
```
*(Live token counts and `$0.00` local savings per request are recorded dynamically in `tb_trams_ai_usage_log`.)*

```mermaid
flowchart TD
    classDef start fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e,stroke-width:2px
    classDef local fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    classDef rbac fill:#fee2e2,stroke:#dc2626,color:#7f1d1d,stroke-width:2px
    classDef ollama fill:#d1fae5,stroke:#059669,color:#064e3b,stroke-width:2px
    classDef cloud fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:2px
    classDef live fill:#eff6ff,stroke:#2563eb,color:#1e3a8a,stroke-width:2px

    IN(["User Query Arrives in .NET -> Sent to Python"]) --> NORM["Normalize EN / TA / HI / Tanglish\nResolve Relative Dates (today / yesterday / tomorrow)"]:::start
    NORM --> BYPASS{"preferred_provider starts with 'cloud:'?"}

    BYPASS -->|"No (Default Local-First Auto)"| MATCH{"Matches Tenant Approved\n[LOCAL_SKILL] or [LOCAL_QA]?"}
    BYPASS -->|"Yes (Manual Cloud Re-Ask)"| OLL_CHK

    MATCH -->|"Matched [LOCAL_QA] Static Answer"| QA_OUT["Return Verified Answer\nprovider = local-cache | 0 Cloud Tokens"]:::local

    MATCH -->|"Matched [LOCAL_SKILL] Tool Recipe"| SAFE{"Safety Checks Pass?\n1. Tool in permitted_tools\n2. Scope matches (day vs week/month)\n3. No unseen customer/item entities"}
    SAFE -->|"Unauthorized Role (High Confidence)"| DENY["Return status = denied\n0 Cloud Tokens | Zero Data Leak"]:::rbac
    SAFE -->|"Scope or Entity Changed"| OLL_CHK
    SAFE -->|"All Safety Guards Pass"| HOP0["Emit Parameterized Tool Call\nSubstitute {yesterday}/{today}, Vehicle Plate & Safe Number"]:::local

    HOP0 --> DOTLIVE[".NET Executes Tool LIVE Against PostgreSQL\n(Read Summary OR Write Confirmation Card)"]:::live
    DOTLIVE -->|"Read Tool Hop 1"| FMT["local_learner.format_tool_outputs_locally\nFormats Live Rupee Totals & Rows Locally = 0 Cloud Tokens"]:::local

    MATCH -->|"No Match Yet"| OLL_CHK{"LOCAL_LLM_ENABLED = true\nand Ollama Online?"}
    OLL_CHK -->|"Yes"| OLL_RUN["Stage 2: LocalOllamaProvider (/api/chat)\n0 External Cloud Tokens"]:::ollama
    OLL_RUN -->|"Fails / Offline + Failover On"| CLOUD_RUN["Stage 3: Cloud ProviderRegistry\nGemini -> OpenAI -> Claude -> DeepSeek"]:::cloud
    OLL_CHK -->|"No (Default Cloud Render Mode)"| CLOUD_RUN

    CLOUD_RUN --> CLOUD_LIVE[".NET Executes Tools LIVE -> Cloud Formats Reply"]:::live
    CLOUD_LIVE --> LEARN["Save tool recipe draft in AiMessage.MetadataJson\nUser / Admin Clicks 'Teach Local AI' -> Next Repeat Costs 0 Tokens"]:::local
```

> [!TIP]
> **Why Live Numbers Stay 100% Fresh:** Even when a query hits `local-cache`, TRAMS **never serves yesterday's rupee total from cache**. Instead, `[LOCAL_SKILL]` stores a parameterized *tool recipe* (for example `search_expenses` with `{"fromDate": "{yesterday}", "toDate": "{yesterday}"}`). Every replay runs live against PostgreSQL inside `.NET` with the active caller's tenant and RBAC restrictions!

---

## 3. Token-Saving Local-First & Feedback Loop (Sequence Flow)

![TRAMS AI — Token-Saving Local-First & Feedback Loop](./images/trams-token-saving-sequence-flow.jpg)

```mermaid
sequenceDiagram
    actor Admin as "Admin / Fleet Manager"
    participant UI as "TRAMSUI (React)"
    participant DOTNET as "TRAMSAPI (.NET 10)"
    participant DB as "PostgreSQL"
    participant PY as "TRAMSAI (Python)"
    participant CLOUD as "Cloud LLM (Gemini/OpenAI/Claude/DeepSeek)"

    rect rgb(254, 249, 195)
        Note over Admin,CLOUD: Phase 1 — Novel Query Discovered via Cloud AI
        Admin->>UI: "Nethu vehicle expense evlo?"
        UI->>DOTNET: POST /api/ai/chat (preferredProvider="auto")
        DOTNET->>DB: Fetch Live RBAC Snapshot + Top 20 Approved Feedback Hints
        DOTNET->>PY: POST /api/v1/chat/turn (permitted_tools, hints, IST reference_date)
        PY->>PY: local-cache check -> no matching [LOCAL_SKILL] yet
        PY->>CLOUD: Complete chat turn with RAG docs + allowlisted tool schemas
        CLOUD-->>PY: ToolCall search_expenses(fromDate="2026-12-25", toDate="2026-12-25")
        PY-->>DOTNET: status="tool_calls" + token usage metrics
        DOTNET->>DB: Execute search_expenses LIVE (TenantId filtered)
        DOTNET->>PY: Hop 1: /api/v1/chat/turn with live ToolRoundOutputs
        PY->>CLOUD: Summarize live DB result
        CLOUD-->>PY: "Nethu total vehicle expense Rs 1,850."
        DOTNET->>DB: Persist AiMessage.MetadataJson (learnedSkill w/ {yesterday}) + AiUsageLog
        DOTNET-->>UI: Show reply + "Teach Local AI" button
    end

    rect rgb(219, 234, 254)
        Note over Admin,DB: Phase 2 — User Confirm & Admin Promotion to Local AI
        Admin->>UI: Click "Teach Local AI" (or ThumbsUp + Save to Local AI)
        UI->>DOTNET: POST /api/ai/feedback (saveAsLocalSkill=true, messageId)
        DOTNET->>DOTNET: AiPermissionChecker verifies ai_usage:Edit or settings:Edit
        Note right of DOTNET: Unprivileged users stay Pending;\nAdmins activate immediately!
        DOTNET->>DB: Save [LOCAL_SKILL]{"kind":"tool_recipe",...} as Approved in tb_trams_ai_feedback
    end

    rect rgb(209, 250, 229)
        Note over Admin,CLOUD: Phase 3 — Next Day / Repeat Query Costs 0 Cloud Tokens
        Admin->>UI: "Yesterday vehicle expense evlo"
        UI->>DOTNET: POST /api/ai/chat (preferredProvider="auto")
        DOTNET->>DB: Load RBAC + Approved [LOCAL_SKILL] hints
        DOTNET->>PY: Hop 0: /api/v1/chat/turn
        PY->>PY: local-cache hits skill -> verifies search_expenses in permitted_tools
        PY-->>DOTNET: status="tool_calls" (provider="local-cache", total_tokens=0)
        DOTNET->>DB: Execute search_expenses LIVE for new {yesterday} date
        DOTNET->>PY: Hop 1 (pinned PreferredProvider="local-cache")
        PY->>PY: format_tool_outputs_locally() -> Rs formatted summary (0 tokens)
        PY-->>DOTNET: status="final_answer" (provider="local-cache", total_tokens=0)
        DOTNET-->>UI: Render live answer + "Local Learned · 0 Token" pill
    end
```

---

## 4. Write Action Safety & Meter OCR Pipeline

![TRAMS AI — Write Action Safety & Meter OCR Pipeline](./images/trams-write-safety-meter-ocr.jpg)

No chat command or photo upload can silently insert, modify, or delete TRAMS business data. All writes follow a strict **2-Phase Prepare → Review → Confirm** pipeline with optimistic record versioning and duplicate-click protection:

```mermaid
flowchart LR
    classDef input fill:#f3e8ff,stroke:#7c3aed,color:#4c1d95,stroke-width:2px
    classDef guard fill:#fee2e2,stroke:#dc2626,color:#7f1d1d,stroke-width:2px
    classDef preview fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:2px
    classDef exec fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    classDef neutral fill:#f1f5f9,stroke:#64748b,color:#334155,stroke-width:2px

    subgraph OCR_LANE["Image OCR & Review Flow"]
        IMG["Upload Meter / Fuel Gauge /\nExpense Bill Photo"]:::input --> CLD_UP["AiMeterService -> Cloudinary\n+ Python Vision Extraction"]:::input
        CLD_UP --> SCAN["Injection Scan & Neutralization\n(SUSPICIOUS_DIRECTIVE_NEUTRALIZED)"]:::guard
        SCAN --> HUMAN["Human Review Card in UI\n(Verify Vehicle, Reading, Amount)"]:::preview
        HUMAN -->|"POST /api/ai/meter-readings/prepare-save"| PREP
    end

    subgraph CHAT_LANE["Chat Write Tool Flow"]
        WTOOL["AI Emits Write Tool\n(e.g. create_expense, create_job,\nupdate_expense, delete_expense)"]:::input --> PREP
    end

    PREP["AiWritePreviewService\n1. Check Live RBAC Permission\n2. Resolve Record / Ask Clarification\n3. Compute Record Version Hash"]:::preview
    PREP -->|"Pending (Token Hash Stored, 5-min Expiry)"| CARD["Confirmation Card in TRAMSUI\n(Company, Record, Before/After Diff)"]:::preview

    CARD -->|"Cancel Button"| CANC(["Cancelled"]):::neutral
    CARD -->|"Confirm Button / Voice 'Confirm'"| RECHECK["AiWriteConfirmationService\nRe-Check Live RBAC + Token Hash\n+ Entity Version + Atomic Claim"]:::exec

    RECHECK -->|"Record Changed Since Preview"| STALE(["Stale (409 Blocked)"]):::guard
    RECHECK -->|"Permission Revoked"| DEN(["Denied (403 Blocked)"]):::guard
    RECHECK -->|"TTL Passed"| EXP(["Expired (409 Blocked)"]):::guard
    RECHECK -->|"Double Click Replay"| DUP(["Already Claimed (409)"]):::guard
    RECHECK -->|"All Valid"| COMMIT["Execute Existing .NET Service\n+ Write AiAuditLog & DataAudit -> Executed"]:::exec
```

### Valid `AiProposalStatus` State Transitions

```mermaid
stateDiagram-v2
    [*] --> Pending : Preview + Token Created
    Pending --> Executing : Valid Confirm + Atomic Claim
    Pending --> Cancelled : User Cancels
    Pending --> Expired : 5-Min TTL Elapsed
    Pending --> Denied : Live RBAC Revoked
    Pending --> Stale : DB Row Changed Externally
    Executing --> Executed : .NET Service + Audit Saved
    Executing --> Failed : Downstream Error
    Executed --> [*]
    Cancelled --> [*]
    Expired --> [*]
    Denied --> [*]
    Stale --> [*]
    Failed --> [*]
```

- `Pending (1)` → `Executing (2)` → `Executed (3)` *(Atomic compare-and-claim via `TryClaimProposalForExecutionAsync`)*
- `Pending (1)` → `Cancelled (4)` *(Explicit user cancel)*
- `Pending (1)` → `Expired (5)` *(TTL window elapsed)*
- `Pending (1)` → `Denied (6)` *(RBAC permission revoked between preview and confirm)*
- `Pending (1)` → `Stale (7)` *(Target DB row changed externally before confirmation)*
- `Executing (2)` → `Failed (8)` *(Domain validation or downstream service rejection)*

---

## 5. Multilingual Normalizer & Voice Assistant Pipeline

```mermaid
flowchart LR
    classDef voice fill:#ecfdf5,stroke:#059669,color:#064e3b,stroke-width:2px
    classDef lang fill:#eff6ff,stroke:#2563eb,color:#1e3a8a,stroke-width:2px
    classDef tts fill:#f5f3ff,stroke:#7c3aed,color:#4c1d95,stroke-width:2px

    MIC["Browser Web Speech API\n(en-IN / ta-IN / hi-IN / Tanglish)"]:::voice --> NORM["app/language/normalizer.py\nDetects Script + Translates Domain Phrases\n('Nethu' -> yesterday, 'podu' -> add, 'evlo' -> how much)"]:::lang
    NORM --> DATES["IST Date Resolver\n(yesterday=YYYY-MM-DD, today=YYYY-MM-DD)"]:::lang
    DATES --> ORCH["Local Cache / Ollama / Cloud Turn"]:::lang
    ORCH --> TTS["useAiVoiceAssistant.ts\nBrowser SpeechSynthesis + Voice Presets\n+ Voice Confirmation Listener ('Confirm' / 'Cancel')"]:::tts
```

- **Voice Presets & Spoken Confirm**: Users select regional speech language (`Tanglish`, `English`, `Tamil`, `Hindi`) and voice style in `AiAssistantPage.tsx` + `AiVoiceOverlay.tsx`. When a write proposal appears during voice mode, TRAMS reads the company, action summary, and field changes aloud and listens for spoken confirmation (`"Confirm"` / `"Yes"` vs `"Cancel"`).

---

## 6. PostgreSQL AI Data Model (7 Tables — `tb_trams_ai_*`)

Created cleanly via EF Core migration `20261224094528_AddTramsAiModule` with **zero extra migrations needed** for local skill learning:

```mermaid
erDiagram
    tb_trams_ai_conversation {
        bigint conversation_id PK
        bigint tenant_id
        bigint user_id
        varchar title
        varchar language
        varchar provider_key
        varchar model_name
        boolean is_delete
        timestamptz created_at
        timestamptz updated_at
    }

    tb_trams_ai_message {
        bigint message_id PK
        bigint conversation_id FK
        bigint tenant_id
        bigint user_id
        varchar role
        varchar content
        varchar provider_key
        varchar model_name
        varchar metadata_json "Max 2000: stores proposalId & learnedSkill"
        timestamptz created_at
    }

    tb_trams_ai_action_proposal {
        bigint proposal_id PK
        bigint conversation_id FK
        bigint tenant_id
        bigint user_id
        varchar tool_name
        varchar menu_key
        varchar required_action
        varchar target_entity_type
        bigint target_entity_id
        varchar target_record_version
        varchar payload_hash
        varchar confirmation_token_hash
        boolean is_destructive
        int status "AiProposalStatus enum"
        timestamptz expires_at
        timestamptz executed_at
    }

    tb_trams_ai_feedback {
        bigint feedback_id PK
        bigint tenant_id
        bigint user_id
        bigint conversation_id
        bigint message_id
        int rating
        varchar user_prompt
        varchar assistant_response
        varchar corrected_guidance "Max 1500: stores [LOCAL_SKILL] / [LOCAL_QA] / Rule"
        int approval_status "Pending=1, Approved=2, Rejected=3"
        bigint approved_by
        timestamptz approved_at
        boolean is_delete
    }

    tb_trams_ai_usage_log {
        bigint usage_log_id PK
        bigint tenant_id
        bigint user_id
        bigint conversation_id
        int purpose "Chat=1, MeterOcr=2, DocumentOcr=3, Rag=4"
        varchar provider_key
        varchar model_name
        int prompt_tokens
        int completion_tokens
        int total_tokens
        numeric estimated_cost_usd
        int latency_ms
        boolean succeeded
    }

    tb_trams_ai_audit_log {
        bigint ai_audit_log_id PK
        bigint tenant_id
        bigint user_id
        bigint conversation_id
        bigint proposal_id
        varchar event_type
        varchar tool_name
        varchar menu_key
        varchar required_action
        varchar target_entity_type
        bigint target_entity_id
        varchar outcome
        varchar detail
    }

    tb_trams_ai_media_asset {
        bigint media_asset_id PK
        bigint tenant_id
        bigint user_id
        bigint conversation_id
        int asset_kind "MeterPhoto or ExpenseBill"
        varchar storage_url
        varchar public_id
        varchar extraction_json
        boolean injection_detected
        timestamptz expires_at
    }

    tb_trams_ai_conversation ||--o{ tb_trams_ai_message : contains
    tb_trams_ai_conversation ||--o{ tb_trams_ai_action_proposal : proposes
    tb_trams_ai_conversation ||--o{ tb_trams_ai_usage_log : meters
    tb_trams_ai_conversation ||--o{ tb_trams_ai_media_asset : attaches
    tb_trams_ai_action_proposal ||--o{ tb_trams_ai_audit_log : logs
```

> [!NOTE]
> **`AiRetentionHostedService`** periodically purges expired AI conversations, media assets, proposals, and usage logs according to the configured retention window (`_retentionDays`), keeping PostgreSQL and Cloudinary storage lean.

---

## 7. Complete 53-Tool Allowlist & RBAC Permission Matrix

Every tool in [AiToolRegistry.cs](file:///d:/workspace/NavShift/TRAMSAPI/TRAMSAPI.Application/Services/AI/AiToolRegistry.cs), [AiToolRegistry.Extended.cs](file:///d:/workspace/NavShift/TRAMSAPI/TRAMSAPI.Application/Services/AI/AiToolRegistry.Extended.cs), [AiToolRegistry.UnifiedReports.cs](file:///d:/workspace/NavShift/TRAMSAPI/TRAMSAPI.Application/Services/AI/AiToolRegistry.UnifiedReports.cs), [AiToolRegistry.AssetOnboarding.cs](file:///d:/workspace/NavShift/TRAMSAPI/TRAMSAPI.Application/Services/AI/AiToolRegistry.AssetOnboarding.cs), and [AiToolRegistry.EntityUpdates.cs](file:///d:/workspace/NavShift/TRAMSAPI/TRAMSAPI.Application/Services/AI/AiToolRegistry.EntityUpdates.cs) explicitly declares `MenuKey` and `RequiredAction`. Tools missing from a user's live role permissions are excluded before Python/LLM invocation and refused if hallucinated or replayed locally.

### 7.1 Allowlisted Read Tools (`33` Tools — Live Queries via `AiReadToolExecutor`)

| Tool Name | MenuKey | Action | Primary Purpose |
|---|---|---|---|
| `search_expenses` | `expenses` | `View` | Filter expenses by `query`, `fromDate`, `toDate`, `vehicleId`, `paymentMode` |
| `get_expense_summary` | `expenses` | `View` | Sum total spend, count, and category totals |
| `search_expense_categories` | `expenses` | `View` | Resolve expense categories (`Fuel`, `Toll`, `Maintenance`, etc.) |
| `search_vehicles` | `vehicles` | `View` | Look up tractors, lorries, JCBs by plate/model/brand (with pasted label cleanup) |
| `get_vehicle_details` | `vehicles` | `View` | Get full vehicle telemetry & current odometer/hour meter reading |
| `search_implements` | `implements` | `View` | Look up implement assets by code/name, or `kind='masters'` for categories |
| `search_drivers` | `drivers` | `View` | Inspect driver profiles, license numbers & expiry dates |
| `search_customers` | `jobs` | `View` | Resolve `customerId` by customer name or phone |
| `search_maintenance_types` | `maintenance` | `View` | List active service types (Oil Change, Full Service, etc.) |
| `search_jobs` | `jobs` | `View` | Search rental job orders by `query`, `customerName`, `unpaidOnly`, dates, or vehicle |
| `get_job_details` | `jobs` | `View` | Inspect billing items, vehicle logs & crew for one `jobId` |
| `search_job_payments` | `job_payments` | `View` | Check job payment collections & settlement statuses |
| `get_unsettled_crew` | `financials` | `View` | List crew assignments awaiting wage/bata settlement |
| `get_maintenance_records` | `maintenance` | `View` | Search historical service records by vehicle/date |
| `get_reports_summary` | `reports` | `View` | Fetch `dashboard`, `financial`, `vehicle_utilization`, `driver_payroll`, `customer_outstanding`, or `expenses` summaries |
| `search_organizations` | `organizations` | `View` | List organizations/tenants (system Developer scope or own org) |
| `search_users` | `settings` | `View` | Filter staff/role members (`Owner`, `Driver`, `Loader`, `Client`, etc.) |
| `search_roles` | `settings` | `View` | List active security roles |
| `search_vehicle_masters` | `vehicle_types` | `View` | Inspect `categories`, `types`, `brands`, or `fuel_types` masters |
| `search_rate_cards` | `rate_cards` | `View` | Vehicle- and VehicleType-aware rate card lookup (returns explicit non-match explanation on `0` matches) |
| `search_waiting_charges` | `waiting_charges` | `View` | Search waiting charge entries by `jobId` or `query` |
| `search_salary_configs` | `salary_configs` | `View` | Search crew/role salary configuration rules |
| `search_payroll_tallies` | `financials` | `View` | Search payroll payout, bonus, advance & fine tallies |
| `search_bank_accounts` | `bank_accounts` | `View` | Read masked (`****1234`) staff bank account summaries |
| `search_system_logs` | `login_history` | `View` | Query `login_history`, `data_audits`, or `error_logs` (Developer RBAC gated) |
| `get_client_details` | `jobs` | `View` | Full customer profile, billed/paid/balance totals & unpaid job list |
| `get_ai_training_report` | `ai_usage` | `View` | AI request stats, zero-token savings, approved rules & costs |
| `get_salary_calculation` | `financials` | `View` | Monthly base pro-ration, daily overrides, bata & net balance calculation |
| `get_expense_and_profit_calculation` | `expenses` | `View` | Categorized expense spend + operating net profit calculation |
| `get_maintenance_due_calculation` | `maintenance` | `View` | Overdue / Due Soon service reading calculation & maintenance spend |
| `query_unified_report` | `reports` | `View` | Cross-table joined query + **11 `gapType` anti-joins**, `unitType` filter, fuzzy auto-match & `NeedsClarification` chips |
| `search_entities` | `ai_assistant` | `View` | Cross-module fuzzy search for misspelled brand, vehicle, implement, client, driver & user names |
| `enrich_asset_specs` | `ai_assistant` | `View` | Indian RTO plate decode, fuel/EV confirmation, NHTSA vPIC/Wikipedia enrichment & 2-stage brand photo lookup |

### 7.2 Allowlisted Write Tools (`20` Tools — Always Produce Preview + Confirmation Token)

| Tool Name | MenuKey | Action | Destructive | Target Business Operation |
|---|---|---|---|---|
| `create_expense` | `expenses` | `Create` | No | Proposes new expense with auto-resolved category (`Fuel`/`Maintenance`/`Toll`) & vehicle/implement |
| `update_expense` | `expenses` | `Edit` | No | Resolves exact expense & previews before/after values |
| `delete_expense` | `expenses` | `Delete` | **Yes** | Marks soft-deletion preview requiring destructive confirmation |
| `update_vehicle_meter_reading` | `vehicles` | `Edit` | No | Updates vehicle's `CurrentKilometers` / hour meter |
| `create_maintenance_reading` | `maintenance` | `Create` | No | Records service log + service/next-due readings (`Vehicle` XOR `Implement`) |
| `create_job` | `jobs` | `Create` | No | Creates single or multi-day job; enforces implement match + asks missing trip rate or Rate Card first |
| `update_job` | `jobs` | `Edit` | No | Extends job across days or updates dates/status/location/readings/quantity/rate |
| `update_job_status` | `jobs` | `Edit` | No | Updates job status (`Scheduled`, `In_Progress`, `Completed`, `Cancelled`) |
| `record_job_payment` | `job_payments` | `Create` | No | Records customer collection + optional discount within remaining job balance |
| `settle_crew_payout` | `financials` | `Create` | No | Records crew wage, bonus, withdrawal, fine, or bata payout |
| `create_rate_card` | `rate_cards` | `Create` | No | Creates multi-unit rate card across any of the 4 target scopes + optional Vehicle+Implement pairing |
| `create_user` | `settings` | `Create` | No | Creates Customer/Driver/Loader/Owner user (+ Driver license profile when permitted) |
| `create_salary_config` | `salary_configs` | `Create` | No | Configures crew/role salary basis, bata, percentage limits & temporary overrides |
| `create_vehicle` | `vehicles` | `Create` | No | Adds new vehicle from 1–3 photos or chat clue with catalog/uploaded photo saved to Cloudinary |
| `create_implement` | `implements` | `Create` | No | Adds 1–20 identical implement assets with auto-generated unique `ImplementCode` per item |
| `create_implements_batch` | `implements` | `Create` | No | Adds multiple distinct implement cards (each with count 1–20 & photo) in one confirmation card |
| `update_vehicle` | `vehicles` | `Edit` | No | All-column edit: plate, type, brand, model, fuel, km/hours, speed, year, supports implements, ownership, status, notes |
| `update_implement` | `implements` | `Edit` | No | All-column edit: name, category/master, ownership, status, notes |
| `update_rate_card` | `rate_cards` | `Edit` | No | All-column edit: name, target scope, customer, unit type, rate/unit, waiting charge/hr, active status, description |
| `update_user` | `settings` | `Edit` | No | All-column edit for Customer/Driver/Loader/Operator/Owner (+ Driver license, expiry, experience & specialization) |

---

## 8. Multi-Provider Failover, Keep-Alive & Environment Configuration

### 8.1 Provider Capabilities & Cost Tiers

| Provider Key | Implementation | External Tokens | Supports Vision OCR | Supports Tools | Default Failover Priority |
|---|---|---|---|---|---|
| `local-cache` | `app/orchestrator/local_learner.py` | **0** | N/A | **Yes** (Live `.NET` tools) | **Priority 1** (`auto` mode) |
| `local-inbuilt` | `app/orchestrator/inbuilt_solver.py` + `local_bill_ocr.py` | **0** | Offline Regex (`local-ocr`) | **Yes** (All modules + formulas) | **Priority 2** (`auto` mode) |
| `local` | `app/providers/ollama_provider.py` | **0** | Vision models (`llava` / `qwen2.5vl`) | **Yes** | **Priority 3** (if `LOCAL_LLM_ENABLED=true`) |
| `gemini` | `app/providers/gemini.py` | Metered | **Yes** | **Yes** | Fallback / Cloud #1 |
| `openai` | `app/providers/openai_provider.py` | Metered | **Yes** | **Yes** | Fallback #2 |
| `claude` | `app/providers/claude_provider.py` | Metered | **Yes** | **Yes** | Fallback #3 |
| `deepseek` | `app/providers/deepseek_provider.py` | Metered | No | **Yes** | Fallback #4 |

### 8.2 Automatic Wake-Up & Keep-Alive ([AiKeepAliveHostedService.cs](file:///d:/workspace/NavShift/TRAMSAPI/TRAMSAPI.Web/HostedServices/AiKeepAliveHostedService.cs))
Free-tier cloud Python hosts (such as Render) sleep after ~15 minutes of inactivity. `AiKeepAliveHostedService` runs automatically on `.NET` startup + a `PeriodicTimer` (every `_monitor.IntervalMinutes` = 14 min by default) calling `GET /health` and `GET /api/v1/warmup`, while `AiEngineClient.SendWithWakeRetryAsync` performs an automatic health wake retry if a sleeping host returns proxy `502`/`503`/`504`.

### 8.3 Environment Variables (`TRAMSAI/.env.example`)
Keep all API keys strictly in server `.env` / environment variables — **never** commit real `.env` files or place provider keys inside `TRAMSUI`:
- `TRAMSAI_INTERNAL_KEY`: Shared secret matching `TRAMSAPI`'s `AiSettings:InternalApiKey`
- `ENABLE_LOCAL_SKILL_CACHE=true`
- `LOCAL_LLM_ENABLED=false` *(set `true` with `LOCAL_LLM_BASE_URL=http://127.0.0.1:11434` & `LOCAL_LLM_MODEL=llama3.2` when Ollama runs locally)*
- `GEMINI_API_KEY`, `GEMINI_MODEL`, `OPENAI_API_KEY`, `OPENAI_MODEL`, `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`, `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL`
- `ALLOW_PROVIDER_FAILOVER=true`, `FALLBACK_PROVIDER_ORDER=openai,claude,deepseek`
- `APPROVED_DOCS_DIR=../TRAMSAPI/Document` *(RAG reads approved `.md` specs from this directory)*

---

## 9. API Endpoint Reference & Planned Extensions

### Implemented Endpoints (`AiController` — `23` Endpoints under `[Route("api/ai")]`)
- `GET /api/ai/providers` — List configured providers and capabilities
- `GET /api/ai/health-status` & `POST /api/ai/wakeup` — Inspect / trigger Python engine readiness & provider probe
- `GET /api/ai/conversations`, `GET /api/ai/conversations/{conversationId}/messages`, `DELETE /api/ai/conversations/{conversationId}` — Per-tenant & per-user chat threads
- `POST /api/ai/chat` — Multi-hop AI chat orchestrator (rate-limited by `AiLimiter`; supports native clickable `ClarificationOptions` on ambiguous reads & writes)
- `POST /api/ai/actions/{proposalId}/confirm`, `POST /api/ai/actions/{proposalId}/cancel`, & `POST /api/ai/actions/{proposalId}/revise` — Confirm, abort, or edit non-destructive pending write proposals
- `POST /api/ai/assets/enrich` — Progressive Indian RTO decode, fuel/EV check, Wikipedia/vPIC lookup & 2-stage brand photo candidates
- `POST /api/ai/meter-readings/analyze` & `POST /api/ai/meter-readings/prepare-save` — Parallel Cloudinary upload + hybrid OCR + human review → preview card
- `POST /api/ai/excel/analyze` & `POST /api/ai/excel/prepare-import` — Excel/CSV/TSV/Text/Word/PDF/JSON bulk upload analysis, column remap & confirmation card
- `POST /api/ai/feedback`, `GET /api/ai/feedback`, `PATCH /api/ai/feedback/{feedbackId}/review`, `POST /api/ai/training-examples` — Submit 👍/👎 feedback, 1-click **`Teach Local AI`**, admin review, and company entry rules
- `GET /api/ai/usage` & `GET /api/ai/audits` — Token/cost breakdown (Developer-only UI visibility) & compliance audits
- `GET /api/ai/open-data/catalog` & `POST /api/ai/open-data/lookup` — Zero-API-key live weather, route/fuel, PIN, VIN, Wikipedia, FX & holidays lookup

### Planned Extensions *(Future UI Wiring)*
1. **Direct DL / RC Auto-Fill Button inside `DriversPage.tsx` & `VehiclesPage.tsx` Forms**: Reuse `AiMeterPhotoModal` inside individual add/edit modals (already supported directly in Chat / `AiMeterPhotoModal`).
2. **Inline Receipt Scan Button inside `ExpensesPage.tsx` Form Modal**: Wire `AiMeterPhotoModal` directly inside the Create Expense modal alongside Chat Assistant.

---

## 10. Complete Screen Inventory, Validations & Use Cases

Every TRAMS screen in `TRAMSUI` enforces client-side validation (`CrudPanel`, `@/utils` validators, and modal form guards) backed by `TRAMSAPI` DataAnnotations/service checks and mirrored inside TRAMS AI write previews before generating an orange confirmation card.

### 10.1 Public Authentication & Onboarding Screens

| Screen (Route) | Fields & Validation Rules (UI + API) | Primary Use Cases | AI / Auth Notes |
|---|---|---|---|
| **Login** (`/login`, `LoginPage.tsx`) | `identifier`: required, email (`^[^\s@]+@[^\s@]+\.[^\s@]+$`) OR 10-digit Indian mobile (`^[6-9]\d{9}$`, `+91`/leading `0` stripped). `password`: required. `rememberMe`: optional localStorage email/phone recall. | Fleet owner, staff, or driver signs in with email or mobile number and receives JWT + live menu/action permissions. | Routes drivers without admin menus to `/driver`. |
| **Organization Register** (`/register`, `RegisterPage.tsx`) | Step 1 Form: `businessName`, `companyEmail`, `companyPhoneNo`, `ownerName`, `ownerEmail`, `ownerPhoneNo`, `password` (min 8 chars), `confirmPassword` (must match) all required. All phones (`companyPhoneNo`, `ownerPhoneNo`, optional `alternatePhoneNo`) validated by `validateIndianMobile` (`^[6-9]\d{9}$`). Step 2 OTP: `otpCode` exact 6 digits. Step 3 Verified: shows generated `tenantCode`. | Self-service onboarding of a new transport/machinery organization with 6-digit email OTP verification. | Seeds default organization roles & Owner account atomically on OTP verification. |
| **Forgot Password** (`/forgot-password`, `ForgotPasswordPage.tsx`) | Step 1: `email` required. Step 2: `otpCode` (`purpose: 1`) + server `resetToken`. Step 3: `newPassword` (`min 8 chars`), `confirmPassword` (must match). | 3-step OTP-verified self-service password reset. | Clears tokens immediately after password reset. |

### 10.2 Fleet, Asset & Organization Screens

| Screen & Tabs (Route / MenuKey) | Fields & Validation Rules (UI + API) | Primary Use Cases | TRAMS AI Tool Support |
|---|---|---|---|
| **Organizations** (`/organizations`, `organizations`) *(System Developer Only)* | `businessName`: required, max 150. `tenantCode`: auto-generated on save, disabled/omitted on edit. `companyEmail`: optional email, max 150. `companyPhoneNo`: optional 10-digit Indian mobile. `isActive`: boolean (disabled on edit for non-Developer). Root tenant `#1` cannot be deleted. | Developer creates, activates/deactivates, or inspects multi-tenant companies; cross-tenant read filtering in UI & AI. | **Read**: `search_organizations` (Developer only). **Write**: UI only. |
| **Vehicles — Fleet** (`/vehicles`, `vehicles`) | `vehicleNumber`: required, max 50, uppercase (`validateIndianVehicleNumber`: standard Indian RC or `22BH...` Bharat series; unique per tenant). `vehicleTypeId`, `vehicleBrandId`, `fuelTypeId`, `ownershipType`, `vehicleStatus`: all required selects (`vehicleType`/`brand`/`fuel` support inline quick-create). `modelName` (max 100), `manufacturingYear` (whole number 1900–2100), `purchasePrice` (`>= 0`, max 2 decimals via `validateCurrencyAmount`), `currentKilometers` (`>= 0`), `topSpeed` (`>= 0`), `isImplement` (enables implement requirement in Jobs), `imageUrl` (<= 500), `description` (<= 500). | Onboard tractors/lorries/JCBs, manage status (`Active`, `Available`, `Assigned`, `Maintenance`, `Inactive`), upload vehicle photo/RC docs, and track meter readings. | **Read**: `search_vehicles`, `get_vehicle_details`. **Write**: `update_vehicle_meter_reading` (adds warning diff if lowering below current reading; `>= 0` enforced). |
| **Vehicles — Categories, Types, Brands, Fuel Types** (`vehicle_categories`, `vehicle_types`, `vehicle_brands`, `fuel_types`) | `categoryName`, `typeName`, `brandName`: required, max 100. `vehicle_types` also requires `vehicleCategoryId` (quick-create category allowed). `fuelName`: required, max 50. `description`: max 255. `status`: active/inactive on edit. Global records (`tenantId=0`) editable/deletable by Developer only. | Maintain fleet classification masters used across vehicles, rate cards, and salary scopes. | **Read**: `search_vehicle_masters`. **Write**: UI (+ quick-create modals). |
| **Implements — Assets & Masters** (`/implements`, `implements`, `implementation_masters`) | **Asset**: `implementCode` auto-generated sequentially (`IMP-XXXX` / custom); `name` (max 150); `implementMasterId` optional master select (quick-create supported); `ownershipType` & `status` required; `imageUrl` / `description` (max 500). **Master**: `implementationName` required (max 150); `vehicleTypeId` optional compatibility link; `description` (max 255). | Track tillage/attachment assets (`5KA001 — 5 kalappai`, `Rotator`) and compatibility with tractors/machinery. | **Read**: `search_implements`, `search_vehicle_masters`. **Write**: Used by `create_job`, `create_rate_card`, `create_expense`, `create_maintenance_reading`, `create_salary_config`. |

### 10.3 Jobs, Rate Cards, Client Billing & Maintenance Screens

| Screen & Tabs (Route / MenuKey) | Fields & Validation Rules (UI + API) | Primary Use Cases | TRAMS AI Tool Support |
|---|---|---|---|
| **Jobs & Billing — Job Orders** (`/jobs`, `jobs`, `JobFormModal.tsx`) | Header: `customerId` required (must hold Customer/Client role); at least 1 Vehicle Log required. `Scheduled` requires `jobStartDate >= today` (new/changed) & blocks same-vehicle same-date double-booking (`Scheduled`/`In_Progress`). `Cancelled` requires cancelled date; **Cancelled jobs are read-only** and cannot be cancelled if payments or settled crew payouts exist. **Per Vehicle Log**: `vehicleId` required (`Inactive`/`Maintenance` blocked on add); if vehicle `Supports Implements = true`, compatible `implementAssetId` is required (inactive/maintenance/incompatible blocked). `endReading >= startReading` (when `Completed` with `startReading` and no timestamps, `endReading` is required); `endTime >= startTime`. At least 1 Billing Item (`quantity >= 0`, `ratePerUnit >= 0`); mandatory RateCard charge/unit lines & `MinUnits` enforced. Waiting charges require `waitingStartTime`, `waitingEndTime >= waitingStartTime`, `amount >= 0`. Crew assignments forbid duplicate `(userId, roleId)` and protect settled crew rows from edits/removal. | Schedule, dispatch, log multi-day field readings/hours/acres/trips, check particular client unpaid/not-paid jobs & statements, compute waiting charges, auto-calculate crew wages/bata, and invoice customers. | **Read**: `search_jobs` (`customerName`, `unpaidOnly`), `get_job_details`, `get_client_details`, `search_customers`, `search_waiting_charges`. **Write**: `create_job` (supports single or multi-day `jobEndDate` / `numberOfDays` 1–31), `update_job` (extends multiple days, updates dates/status/location/readings/quantity/rate), `update_job_status`. |
| **Jobs & Billing — Rate Cards** (`rate_cards`, `RateCardFormModal.tsx`) | **Applies To Scope**: User selects ANY 1 primary scope tab (`Vehicle Type`, `Vehicle`, `Implement Asset`, or `Implement Master`) — target ID for active scope is **compulsory**; cannot combine `VehicleType` + `Vehicle` or `ImplementMaster` + `ImplementAsset`. Under `Vehicle` or `Vehicle Type`, optional `implementMasterId` and `implementAssetId` pairing is supported. `customerId` is optional (omit for `General` all-customers rate). `rateCardName`: required, max 150 (auto-filled in UI, auto-generated in AI). `waitingChargePerHour` (`>= 0`). At least 1 Billing Rate Line (`UnitRate > 0` in AI / `>= 0` in UI, `MinUnits >= 0`, no duplicate `(ChargeType, UnitType)` pairs). `description`: max 500. | Define multi-unit customer-specific or general rate structures (e.g. `kalappai` Hours + Acre, or `Tractor + 5 kalappai`) for automatic lookup in Jobs. | **Read**: `search_rate_cards`. **Write**: `create_rate_card` (supports all 4 scopes, unlabeled `targetQuery`, Vehicle+Implement pairing, multi-unit `rateItems`, waiting charge, and optional client). |
| **Jobs & Billing — Job Payments** (`job_payments`, `JobsPage.tsx`, `ClientPaymentModal.tsx`) | **Single Job**: `jobId` required (excludes cancelled/zero-balance jobs); `collectedAmount` required `>= 0` (`validateCurrencyAmount`, max 2 decimals); `discount >= 0` (`validateCurrencyAmount`); **Collected + Discount > 0** AND **Collected + Discount <= remaining job balance (+0.01)**; payments blocked on `Cancelled` jobs; `settlementStatus` (`Fully_Paid`/`Partially_Paid`), `paymentType` (`Cash`, `UPI`, `Bank Transfer`, `Cheque`, `Card`). **Batch Client Payment Modal**: selects 1 client + 1 or more unpaid jobs with same `> 0` and `<= selectedTotalDue` guard. | Record full/partial collections with optional discount or settle multiple unpaid jobs from one client in one batch. | **Read**: `search_job_payments`. **Write**: `record_job_payment` (enforces non-negative amounts, non-cancelled job, remaining balance > 0, no overpayment, and auto-detects `Fully_Paid` when clearing balance). |
| **Maintenance — Records & Types** (`/maintenance`, `maintenance`, `maintenance_types`) | **Record**: `assetType` toggle (`vehicle` XOR `implement` — never both, at least one required); `maintenanceTypeId` required (quick-create allowed); `serviceDate` required; `serviceReading >= 0`; `nextServiceReading >= 0` AND **`nextServiceReading >= serviceReading`**; `servicePerformedBy` (max 150), `serviceProviderName` (max 150), `description` (max 500). **Type**: `maintenanceName` required (max 100), `description` (max 255). | Track oil changes, filter servicing, repairs, invoices, and next service due meter alerts for vehicles or implements. | **Read**: `search_maintenance_types`, `get_maintenance_records`. **Write**: `create_maintenance_reading` (supports Vehicle XOR Implement + `nextServiceReading >= serviceReading` + meter photo modal validation). |

### 10.4 Expenses, Payroll, Drivers & Financial Screens

| Screen & Tabs (Route / MenuKey) | Fields & Validation Rules (UI + API) | Primary Use Cases | TRAMS AI Tool Support |
|---|---|---|---|
| **Expenses — Entries & Categories** (`/expenses`, `expenses`, `expense_categories`) | **Expense**: `title` required (max 150); `expenseCategoryId` required (quick-create allowed); `expenseDate` required; `amount` required (`>= 0.01`, max 2 decimals via `validateCurrencyAmount`); `paymentMode` required (`Cash`, `UPI`, `Bank Transfer`, `Card`, `Credit`, max 50). Optional asset link: either `Vehicle` (+ optional `vehicleMaintenanceRecordId`) OR `Implement Asset` (`linkToAsset` XOR) or General (neither). `vendorName` (max 150), `billNumber` (max 100), `description` (max 500). **Category**: `categoryName` required (max 100), `description` (max 255). | Log diesel, toll, repairs, parts, or general overhead; review scanned fuel/repair bills before saving. | **Read**: `search_expenses`, `get_expense_summary`, `search_expense_categories`. **Write**: `create_expense`, `update_expense`, `delete_expense` (now supports Vehicle XOR Implement + max lengths + `>= 0.01`). |
| **Drivers** (`/drivers`, `drivers`) | `userId` required (select existing user, disabled on edit); `licenseNo` optional (`6–50` chars uppercase alphanumeric/space/hyphen via `validateLicenseNo`); `licenseExpiryDate` optional date; `experienceYears` integer `0–80` (`validateWholeNumber`); `specialization` (max 100); license front/back images; `isActive` boolean. | Maintain driver/operator license numbers, expiry alerts, experience, and specialization linked to user accounts. | **Read**: `search_drivers`. **Write**: Automatically created during `create_user` when adding a `Driver`/`Operator` (if `drivers:Create` permitted and license details valid). |
| **Financials — Crew Settlement / Tallies** (`/financials`, `financials`) | `jobCrewId` optional unsettled job wage assignment (must belong to `userId`, not already settled, job not cancelled); `userId` required; `transactionType` required (`Salary`, `Bonus`, `Withdrawal`, `Fine`); `amount` required `>= 0.01` (`validateCurrencyAmount`); `incentive` optional `>= 0` (`validateCurrencyAmount`). | Settle pending job wages/bata or post salary advances, bonuses, withdrawals, and fines for drivers/loaders/crew. | **Read**: `get_unsettled_crew`, `search_payroll_tallies`. **Write**: `settle_crew_payout` (validates `amount >= 0.01`, `incentive >= 0`, valid enum, and `jobCrewId` unsettled ownership). |
| **Financials — Salary & Wage Rules** (`salary_configs`) | `userId` optional (leave blank for Fleet/Role Default — **required when `isTemporaryOverride` is checked**); `roleId` required (crew-eligible roles); `salaryBasis` required (`Daily_Wage`, `Monthly_Fixed`, `Per_Hour`, `Per_Km`, `Per_Trip`, `Per_Ton`, `Per_Bag`, `Per_Acre`, `Percentage_Of_Job_Amount`, `Fixed_Per_Job`); `salaryAmount` required `>= 0.01` (`Percentage_Of_Job_Amount` capped `<= 100%` in AI); `defaultBata >= 0`; optional scopes (`vehicleTypeId`, `vehicleId`, `implementAssetId`); `effectiveFrom` required; `effectiveTo` **required if `isTemporaryOverride`** and **`effectiveTo >= effectiveFrom`**; `notes` (max 255). | Configure per-employee or role-wide pay rates, temporary daily overrides, and monthly pro-ration calculations. | **Read**: `search_salary_configs`. **Write**: `create_salary_config` (supports `vehicleTypeName`, `implementName`, `isTemporaryOverride`, `effectiveTo >= effectiveFrom`, percentage `<= 100%`, bata `>= 0`). |
| **Financials — Bank Accounts** (`bank_accounts`) | `userId` required (disabled on edit); `accountNo` required on create (`6–20` digits via `validateBankAccountNo`, masked UI input, leave blank on edit to keep existing); `ifsc` required (`^[A-Z]{4}0[A-Z0-9]{6}$` via `validateIfscCode`, auto-fills bank/branch via IFSC lookup); `bankName` & `branchName` required (max 100); `mobileNumber` required 10-digit Indian mobile. | Store encrypted staff bank payout details with masked display and automatic IFSC bank/branch resolution. | **Read**: `search_bank_accounts` (masked `****1234` summaries only). **Write**: UI only (sensitive credentials stay outside chat). |

### 10.5 Access Control, Reporting, Governance & TRAMS AI Screens

| Screen & Tabs (Route / MenuKey) | Fields & Validation Rules (UI + API) | Primary Use Cases | TRAMS AI & Security Notes |
|---|---|---|---|
| **Users & Access** (`/settings`, `settings`, `roles`, `user_roles`, `role_permissions`, `menus`, `actions`, `menu_actions`) | **Users**: `name` (req, max 150), `email` (req, valid email, max 150), `phoneNo` (req, 10-digit Indian mobile), `alternatePhoneNo` (opt, 10-digit Indian mobile), `password` (req on create, min 8), `newPassword` (opt on edit, min 8), `address` (max 255), `roleIds`. **Roles**: `roleName` (req, max 50), `description` (max 255). **User Roles**: `userId` & `roleIds` required. **Matrix / System Menus & Actions**: `menuName`/`menuKey`/`actionName` (`^[A-Za-z0-9_.:-]+$`, max 100), `displayOrder` (`0–999`). | Onboard Customers/Drivers/Loaders/Owners, manage custom roles, and toggle granular menu-action permissions in the RBAC matrix. | **Read**: `search_users`, `search_roles`. **Write**: `create_user` (enforces phone regex, email format, driver license rules, non-Developer guard, and auto temp password). |
| **Dashboard, Reports & Audit Logs** (`/`, `/reports`, `/audit-logs`) | Date-range filters (`fromDate <= toDate`), vehicle/driver/source filters, CSV exports. Includes `client-cache`, `errors`, `login_history`, `data_audits`, and `table_catalog`. | Executive KPI monitoring, vehicle profitability, driver payroll, financial/receivables, and compliance/error auditing. | **Read**: `query_unified_report` (single joined query across Jobs, Customers, Vehicles/Types/Brands/Fuel, Implements/Masters, RateCards, Billing, Waiting, Crew/Roles, Payments, Expenses, Maintenance & Tallies with multi-filters + `groupBy`), `get_reports_summary` (`dashboard`, `financial`, `vehicle_utilization`, `driver_payroll`, `customer_outstanding`, `expenses`), `get_salary_calculation`, `get_expense_and_profit_calculation`, `get_maintenance_due_calculation`, `get_ai_training_report`, `search_system_logs` (respects `reports:View`, `financials:View`, `expenses:View`, `maintenance:View`, `ai_usage:View`, `audit_logs:View`). |
| **TRAMS AI Workspace & Driver Portal** (`/ai-assistant`, `/driver/ai`, `AiQuickDrawer`) | **Chat**: responsive `100dvh`, mobile slide-over thread history, 16px zoom-safe composer, Quick Fill, Edit & Send; **Quick AI Drawer**: floating bottom-right launcher across every operational screen (`90dvh` mobile bottom sheet / desktop slide-over); **Proposal Card**: inline **Edit Details** (`/actions/{id}/revise`) + Confirm / Cancel / Voice Confirm; **Meter/Bill Photo Modal**: `<= 8 MB` upload, human review before save; **Usage & Governance Tab**: training rules + audits. | Instant cross-screen Q&A, voice data entry, meter/bill/DL OCR review, confirmation card inline edits, and token/cost governance across phone, tablet, and desktop. | Mirrors every module's UI/API validation in `AiWritePreviewService` before showing the confirmation card. |

---

## 11. TRAMSUI Responsive Multi-Screen & Quick AI Architecture

![TRAMSUI — Responsive Multi-Screen & Quick AI Architecture](./images/trams-ui-responsive-architecture.jpg)

- **`AiQuickDrawer`** (`src/features/ai/AiQuickDrawer.tsx`): Available across every management screen inside `DashboardLayout` and every screen in `DriverLayout` (auto-hides on `/ai-assistant` and `/driver/ai`), automatically prioritizing quick prompts based on `screenContext` (`expenses`, `maintenance`, `vehicles`, `implements`, `jobs`, `financials`, `reports`, `drivers`) with 1-tap `Maximize2` full-screen launch.
- **Viewport Adaptation**: Uses `100dvh`, mobile slide-over conversation drawer (`mobileHistoryOpen`), touch-visible delete controls, horizontally scrollable Before/After and audit tables, stacked mobile action buttons, and iOS zoom-safe `text-base sm:text-sm` composer input.

---

## 12. Free Open-Source Data APIs & Smart Brand Photo Onboarding (`v3.1`)

To deliver real-world fleet, agriculture, routing, onboarding, and finance insights at **₹0 API cost and 0 external LLM tokens**, `TRAMSAI` includes a cached open-source data hub (`app/services/open_data_apis.py`), a zero-token multilingual intent router (`app/orchestrator/inbuilt_open_data.py`), and an internet brand/model photo finder (`app/services/internet_image_search.py`).

### 12.1 Open-Source Data Routing Architecture

```mermaid
flowchart LR
    classDef ui fill:#ecfdf5,stroke:#059669,color:#064e3b,stroke-width:2px
    classDef dotnet fill:#eff6ff,stroke:#2563eb,color:#1e3a8a,stroke-width:2px
    classDef py fill:#f5f3ff,stroke:#7c3aed,color:#4c1d95,stroke-width:2px
    classDef ext fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:2px

    U["User Prompt / Onboarding Modal\n(EN / Tanglish / TA / HI)"]:::ui --> API["TRAMSAPI (.NET 10)\n/api/ai/chat · /api/ai/open-data/* · /api/ai/assets/enrich"]:::dotnet
    API --> ROUTER["inbuilt_open_data.py\nZero-Token Intent Router + 15–60 min TTL Cache"]:::py
    ROUTER --> WX["Open-Meteo\nWeather + Field Suitability"]:::ext
    ROUTER --> RT["Nominatim + OSRM\nRoute km + Fuel Cost Est."]:::ext
    ROUTER --> PIN["India Post PIN API\nDistrict / State / Taluk"]:::ext
    ROUTER --> VIN["NHTSA vPIC\n17-Char VIN + Model Catalog"]:::ext
    ROUTER --> WK["Wikipedia REST v1\nMachinery & Brand Summaries"]:::ext
    ROUTER --> FX["Frankfurter (ECB)\nSpares FX Conversion"]:::ext
    ROUTER --> HOL["Nager.Date (+ IN Fallback)\nPublic Holidays Calendar"]:::ext
    ROUTER --> IMG["Wikimedia + Wikipedia + Bing\nClean Brand/Model Photos"]:::ext
```

### 12.2 Integrated Zero-API-Key Data Sources

| Source ID | Public API | Auth | Benefit for TRAMS Users | Sample Prompt |
|---|---|---|---|---|
| `open-meteo` | Open-Meteo Geocoding + Forecast | None (Open Source) | Live weather, rain probability, wind & tractor/ploughing/outdoor job suitability advisory | `"Coimbatore weather today"` / `"Erode mazhai varuma?"` |
| `osrm-nominatim` | OpenStreetMap Nominatim + OSRM | None (Open Source) | Exact road distance (km), driving time & one-way / round-trip diesel cost estimation | `"Distance from Erode to Coimbatore lorry mileage 4.5"` |
| `india-post` | India Post PIN Code Directory | None (Public Govt) | District, state, division & post-office verification for customer/driver/site onboarding | `"Pincode 600001 details"` |
| `nhtsa-vpic` | NHTSA vPIC Vehicle Database | None (Open Govt) | 17-character VIN/chassis decoding + official make/model lists (auto-runs in `enrich_asset_specs`) | `"Decode VIN 1HGBH41JXMN109186"` / `"John Deere models"` |
| `wikipedia-rest` | Wikipedia Open REST v1 | None (Open Source) | Verified summaries for brands, implements, EVs, AdBlue & rail tech (auto-fills missing descriptions) | `"What is a rotavator?"` |
| `frankfurter-ecb` | Frankfurter ECB Exchange Rates | None (Open Source) | Live USD/EUR/GBP/JPY/AED to INR conversion for imported spare parts & machinery | `"250 USD to INR"` |
| `nager-date` | Nager.Date (+ India National Calendar) | None (Open Source) | Upcoming public holidays for crew rosters, job scheduling & double-bata planning | `"Public holidays 2026 India"` |
| `wikimedia-catalog` | Wikimedia Commons + Wikipedia + Bing Async | None | High-res public HTTPS brand/model photos (skips SVGs, logos, watermarks & private IPs) replacing cutout removal | `"Swaraj 855 FE Tractor"` *(in AI Onboarding modal)* |

### 12.3 Endpoints, Security & Environment Flags
- **`TRAMSAI` Internal Endpoints**: `GET /api/v1/open-data/catalog` and `POST /api/v1/open-data/lookup` (protected by `X-Internal-Service-Token`).
- **`TRAMSAPI` Authenticated Endpoints**: `GET /api/ai/open-data/catalog` and `POST /api/ai/open-data/lookup` (JWT-authenticated + `AiLimiter` rate limit).
- **SSRF & Clean Error Guarantees**:
  - `TRAMSAPI` (`AiSecurityHelper.TryNormalizeSafePublicImageUrl` + `IsPublicRemoteHostAsync`) blocks HTTP, localhost, `.local`, `.internal`, and private/link-local/loopback IP ranges before downloading any selected internet brand photo for Cloudinary storage.
  - `ProviderRegistry` suppresses secondary-provider quota/billing JSON error notices (`fallback_notice = None`) whenever at least one configured cloud provider succeeds.
- **Configuration Flags (`TRAMSAI/.env`)**:
  - `ENABLE_OPEN_DATA_APIS=true`
  - `ENABLE_INTERNET_CATALOG_IMAGES=true`
  - `DEFAULT_FUEL_PRICE_INR=94.0`

---

## 13. Cross-Table Gap Audits, Fuzzy Correction, Disambiguation & All-Column Edits (`v4.0`)

![TRAMS AI — Cross-Table Gap Audits, Fuzzy Correction & Disambiguation](./images/trams-gap-joins-disambiguation.jpg)

### 13.1 11 Cross-Table Missing-Mapping & Operational Gap Queries (`gapType`)
All executed inside `AiRepository.UnifiedReports.Gaps.cs` via `query_unified_report` with strict tenant isolation & live RBAC gating (`rate_cards:View`, `salary_configs:View`, `vehicles:View`, `implements:View`, `jobs:View`, `maintenance:View`, `drivers:View`, `expenses:View`):

| `gapType` | Anti-Join / Filter Logic | Example Natural Prompt |
|---|---|---|
| `implements_without_rate` | `ImplementAssets` with no active direct or category `RateCard` | `"implementation list give not maped the rate"` |
| `vehicles_without_rate` | `Vehicles` with no active direct or `VehicleType` `RateCard` | `"vevical list without rate card"` |
| `assets_by_rate_unit` | Active `RateCards` filtered by `unitType` (`Hours`/`Days`/`Kilometers`/`Acre`/`Trip`/`Load`/`Ton`/`Bag`/`Feet`/`Fixed`) | `"hr charge vevical or implemantation list"` |
| `idle_vehicles` | `Vehicles` with zero non-cancelled jobs in period | `"idle vehicle list"` |
| `idle_implements` | `ImplementAssets` with zero non-cancelled jobs in period | `"unused implement list"` |
| `vehicles_without_maintenance` | `Vehicles` with zero `VehicleMaintenanceRecords` | `"vehicles without maintenance list"` |
| `drivers_without_salary_config` | Active crew missing both user-specific & role-default `SalaryConfig` | `"drivers without salary config"` |
| `drivers_expiring_license` | Active drivers missing `LicenseNo`, expired, or expiring ≤ 30 days | `"expired license drivers list"` |
| `jobs_without_crew` | Non-cancelled jobs with zero `JobCrewAssignments` | `"jobs without driver"` |
| `expenses_without_asset` | `Expenses` linked to neither vehicle nor implement | `"expenses without vehicle"` |
| `inactive_assets` | Vehicles & implements in `Maintenance` or `Inactive` status | `"inactive vehicle list"` |

Plus direct zero-token status/payment filters: `"job cancle list"` (`jobStatus=Cancelled`), `"scheduled/completed/in progress jobs"`, and `"kavin client not pay job list"` (`paymentStatus=unpaid`, `customerName=kavin`).

### 13.2 Field & Data Spelling Correction + Clickable Disambiguation Chips
- **`fuzzy_corrector.py`**: Normalizes domain field/status typos (`vevical`, `implemantation`, `impl`, `cancle`, `cancled`, `rattu`, `maped`, `unmaped`, `fiels`, `coloum`, `speling`, `mistack`, `confuction`, `mached`, `houly`, `chargs`, `ratecard`, `inactiv`, `unusd`, `unassignd`, `expierd`) while protecting vehicle plates, `IMP-xxxx` codes, and pinned ID tokens (`customerid`, `vehicleid`, `implementassetid`, `userid`, `ratecardid`, `jobid`, `expenseid`).
- **`Duck Foot` & Implement Code Guards (`inbuilt_rate_card_parser.py`, `inbuilt_ops_parsers.py`)**: Masks non-unit phrases (`Duck Foot`, `foot pedal/rest/valve/board/step`, `square foot`), extracts `IMP-xxxx` / `EQP-xxxx` codes, divides slash rates (`rs 900 / 1 hr` → `Hours: 900`, `rs 1800 / 2 hrs` → `Hours: 900`), and preserves `targetQuery` on explicit `add rate card ...` unlabeled queries.
- **Disambiguation (`NeedsClarification`)**: `AiRepository.UnifiedReports.Gaps.cs` runs `AiFuzzyEntityMatcher` on `CustomerName`, `VehicleNumber`, and `ImplementName`. A **single** fuzzy hit auto-resolves with an `*Auto-Matched:*` note; **multiple** hits return `NeedsClarification: true` with clickable confirmation chips via `AiChatService.TryExtractReadClarification`, re-entering `inbuilt_gap_queries.py` at 0 tokens using the pinned ID.

### 13.3 Universal Preview-to-Edit Prefill & All-Column Entity Edits
- **`AiProposalCard.tsx` + `AiWritePreviewService.Edit.cs`**: Every Preview row (including `Rate Card Name`) prefills its Edit box (with generic normalized label fallback & `.00` cleanup). Strict operational tools render live DB `<select>` dropdowns from `AiAssistantPage.tsx` lookups (`vehicles`, `vehicleTypes`, `vehicleCategories`, `vehicleBrands`, `fuelTypes`, `implementationMasters`, `implementsList`, `customersList`, `driversList`, `maintenanceTypes`), sync Rate Card target mutual exclusivity, and validate inputs inline matching real screen forms.
- **Zero-Token Edit Parsers (`inbuilt_update_parsers.py`)**: Routes `"update vehicle ..."`, `"edit implement IMP-0008 ..."`, `"update rate card ..."`, and `"edit customer/driver/loader ..."` straight to `update_vehicle`, `update_implement`, `update_rate_card`, and `update_user` (safely ignoring `status Maintenance` so it never collides with maintenance logs).

---

## 14. Bulk Data Import, Voice Studio Redesign & Verified Test Coverage

- **2-Stage Visual + Vision-AI Catalog Image Selector (`image_selector.py`)**: Downloads candidate HTTPS photos, applies pixel checks + 6-hour `_DEAD_URL_CACHE` (eliminating HTTP 404/watermark/off-topic results), scores contact sheets via Vision AI (`accept_any_json=True` failover), and applies exact variant bonuses (replacing background cutout removal).
- **Bulk Data Import (`AiExcelImportModal.tsx`, `AiExcelImportService.cs`)**: Supports `.xlsx`, `.csv`, `.tsv`, `.txt`, `.md`, `.log`, `.json`, `.docx`, and selectable-text `.pdf` (max 5 MB, up to 50 rows per confirmation card) with column remapping and standard RBAC confirmation cards.
- **Theme-Adaptive Voice Studio (`AiVoiceOverlay.tsx`)**: Opaque theme-adaptive backdrop (`rgb(var(--trams-bg))`), sculpted concentric rotating `<svg>` sonic gyro mic core, anchored radial equalizer bars (`<g transform="rotate(... 160 160)">`), mobile-responsive controls, and **neutral placeholders** (no live DB fleet records inside `placeholder=` or try-sample menus).
- **Developer-Only Governance**: `Usage & Audit` tab visibility restricted to Developer role; login page vehicle showcase images served from `public/` with rotating black SUV cutout.
- **Verified Build & Test Snapshot (`2027-01-02`)**:
  - `TRAMSAPI`: `dotnet build` (`0 Warning(s), 0 Error(s)`), `TRAMSAPI.Tests` **`58/58` passed**
  - `TRAMSAI`: `pytest -q` **`102` passed** (`1` Starlette deprecation warning)
  - `TRAMSUI`: `tsc --noEmit && tsc --noEmit -p tsconfig.node.json && vite build` (**2,231 modules, 0 errors**)
- **Deployment Note**: `TRAMSUI` and `TRAMSAI` auto-deploy on push to `main`; `TRAMSAPI` is published manually to activate new backend tools (`update_*`, `gapType`, and `NeedsClarification` chips).




