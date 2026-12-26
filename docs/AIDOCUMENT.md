# TRAMS AI — System Design, Colorful Flowcharts & Architecture Guide (`AIDOCUMENT`)

**Document Version:** `2.0` *(Synced with Implemented Codebase)*  
**Last Updated:** `2026-12-26`  
**Stack Covered:** `TRAMSUI` (`React + TypeScript + Vite`) ↔ `TRAMSAPI` (`.NET 10 Clean Architecture` + `PostgreSQL` + `Cloudinary`) ↔ `TRAMSAI` (`Python FastAPI`)  

> [!IMPORTANT]
> **Security First by Design:** Python (`TRAMSAI`) and Cloud LLMs **never connect directly to PostgreSQL** and **never trust tenant IDs, roles, or permissions sent from the browser or model**. All authentication, live RBAC enforcement, tenant scoping, database reads, write previews, confirmation tokens, and audit logging happen exclusively inside `TRAMSAPI` (`.NET 10`).

---

## Table of Contents
1. [Visual Architecture Overview (Color-Coded Flow)](#1-visual-architecture-overview-color-coded-flow)
2. [Local-First Token Saving & AI Decision Flowchart](#2-local-first-token-saving--ai-decision-flowchart)
3. [End-to-End Chat, Teaching & Zero-Token Replay Sequence](#3-end-to-end-chat-teaching--zero-token-replay-sequence)
4. [Safe Write Confirmation & Meter OCR Flowchart](#4-safe-write-confirmation--meter-ocr-flowchart)
5. [Multilingual Normalizer & Voice Assistant Pipeline](#5-multilingual-normalizer--voice-assistant-pipeline)
6. [PostgreSQL AI Data Model (7 Tables — `tb_trams_ai_*`)](#6-postgresql-ai-data-model-7-tables--tb_trams_ai_)
7. [Complete 24-Tool Allowlist & RBAC Permission Matrix](#7-complete-24-tool-allowlist--rbac-permission-matrix)
8. [Multi-Provider Failover, Keep-Alive & Environment Configuration](#8-multi-provider-failover-keep-alive--environment-configuration)
9. [API Endpoint Reference & Planned Extensions](#9-api-endpoint-reference--planned-extensions)

---

## 1. Visual Architecture Overview (Color-Coded Flow)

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
        CHATUI["AiAssistantPage\n(Local-First Auto + Teach Local AI)"]:::ui
        VOICE["Voice Studio\n(useAiVoiceAssistant + Siri/Gemini Overlay)"]:::ui
        PHOTO["AiMeterPhotoModal\n(Hour Meter / Odometer / Fuel / Bill Review)"]:::ui
        GOV["AiUsageAndGovernanceTab\n(Metrics, Audits, Training Rules)"]:::ui
    end

    subgraph API["TRAMSAPI — .NET 10 Security & Business Core"]
        CTRL["AiController (/api/ai/*)\nJWT Auth + AiLimiter Rate Limit"]:::dotnet
        PERM["AiPermissionChecker\nLive PostgreSQL Role & Menu Check"]:::dotnet
        ORCH["AiChatService\nMulti-Hop Orchestrator + Recipe Metadata"]:::dotnet
        TOOLS["AiToolRegistry + Executors\n(15 Read Tools + 9 Write Previews)"]:::dotnet
        CONFIRM["AiWriteConfirmationService\nSingle-Use Token + Version Hash Lock"]:::dotnet
        FEED["AiFeedbackUsageService\nAdmin Approval -> [LOCAL_SKILL] / [LOCAL_QA]"]:::dotnet
        METER["AiMeterService\nPrivate Upload + Review Card Builder"]:::dotnet
        WAKE["AiKeepAliveHostedService\nAuto Wake-Up Monitor (14 min cycle)"]:::dotnet
    end

    subgraph STORAGE["Data & Media Storage"]
        PG[("PostgreSQL\nBusiness Tables + 7 tb_trams_ai_* Tables")]:::db
        CLD[("Cloudinary\nPrivate Signed Asset Storage")]:::db
    end

    subgraph PY["TRAMSAI — Python FastAPI Engine (X-Internal-Service-Token)"]
        NORM["Language Normalizer\n(EN / Tamil / Hindi / Tanglish + IST Dates)"]:::python
        RAG["ApprovedRagStore\n(TRAMSAPI/Document Markdown Index)"]:::python
        INJ["Security Guard\nInjection Neutralizer & Secret Redactor"]:::guard
        LOCAL1["Stage 1: Local Learner\n(local-cache: [LOCAL_SKILL] & [LOCAL_QA] = 0 Tokens)"]:::localai
        LOCAL2["Stage 2: LocalOllamaProvider\n(Self-Hosted Ollama = 0 External Tokens)"]:::localai
        CLOUDF["Stage 3: Cloud ProviderRegistry\nGemini -> OpenAI -> Claude -> DeepSeek"]:::cloud
    end

    CHATUI & VOICE & PHOTO & GOV -->|"HTTPS Bearer JWT + X-Tenant-Id"| CTRL
    CTRL --> PERM --> ORCH
    CTRL --> CONFIRM
    CTRL --> FEED
    CTRL --> METER
    WAKE -.->|"GET /health & /api/v1/warmup"| PY

    ORCH <-->|"Multi-Hop JSON + Tool Outputs"| NORM
    METER -->|"Uploaded Image Bytes"| CLD
    METER -->|"POST /api/v1/ocr/meter"| INJ
    ORCH --> TOOLS
    TOOLS -->|"Authorized Reads & Confirmed Writes"| PG
    FEED -->|"Approved Hints & Usage Logs"| PG
    CONFIRM -->|"Executed Record + Audit Logs"| PG

    NORM --> RAG --> LOCAL1
    LOCAL1 -->|"Unmatched / Novel Query"| LOCAL2
    LOCAL2 -->|"Disabled or Offline"| CLOUDF
```

### Layer Color Guide
- **Emerald / Mint Green:** User-facing SPA (`TRAMSUI`) and zero-token local execution (`local-cache` + optional `LocalOllamaProvider`).
- **Cobalt Blue:** `.NET 10` identity, permission verification, write-proposal state machine, and business services.
- **Deep Violet:** `Python FastAPI` orchestration, multilingual normalization, and RAG retrieval.
- **Warm Amber:** External cloud AI failover chain (`Gemini -> OpenAI -> Claude -> DeepSeek`).
- **Crimson Red:** Prompt-injection neutralization, secret redaction, and RBAC security blocks.

---

## 2. Local-First Token Saving & AI Decision Flowchart

External cloud API tokens are paid and rate-limited. Every incoming chat message flows through a **3-Stage Token-Saving Funnel** inside [chat_service.py](file:///d:/workspace/NavShift/TRAMSAI/app/orchestrator/chat_service.py) before a single cloud token is spent:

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

## 3. End-to-End Chat, Teaching & Zero-Token Replay Sequence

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

## 4. Safe Write Confirmation & Meter OCR Flowchart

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

## 7. Complete 24-Tool Allowlist & RBAC Permission Matrix

Every tool in [AiToolRegistry.cs](file:///d:/workspace/NavShift/TRAMSAPI/TRAMSAPI.Application/Services/AI/AiToolRegistry.cs) explicitly declares `MenuKey` and `RequiredAction`. Tools missing from a user's live role permissions are excluded before Python/LLM invocation and refused if hallucinated or replayed locally.

### 7.1 Allowlisted Read Tools (`15` Tools — Live Queries via `AiReadToolExecutor`)

| Tool Name | MenuKey | Action | Primary Purpose |
|---|---|---|---|
| `search_expenses` | `expenses` | `View` | Filter expenses by `query`, `fromDate`, `toDate`, `vehicleId`, `paymentMode` |
| `get_expense_summary` | `expenses` | `View` | Sum total spend, count, and category totals |
| `search_expense_categories` | `expenses` | `View` | Resolve expense categories (`Fuel`, `Toll`, `Spare Parts`, etc.) |
| `search_vehicles` | `vehicles` | `View` | Look up tractors, lorries, JCBs by plate/model/brand |
| `get_vehicle_details` | `vehicles` | `View` | Get full vehicle telemetry & current odometer/hour meter reading |
| `search_implements` | `implements` | `View` | Look up implement assets by code, name, or type |
| `search_drivers` | `drivers` | `View` | Inspect driver profiles, license numbers & expiry dates |
| `search_customers` | `jobs` | `View` | Resolve `customerId` by customer name or phone |
| `search_maintenance_types` | `maintenance` | `View` | List active service types (Oil Change, Full Service, etc.) |
| `search_jobs` | `jobs` | `View` | Search rental job orders by `query`, dates, or vehicle |
| `get_job_details` | `jobs` | `View` | Inspect billing items, vehicle logs & crew for one `jobId` |
| `search_job_payments` | `job_payments` | `View` | Check job payment collections & settlement statuses |
| `get_unsettled_crew` | `financials` | `View` | List crew assignments awaiting wage/bata settlement |
| `get_maintenance_records` | `maintenance` | `View` | Search historical service records by vehicle/date |
| `get_reports_summary` | `reports` | `View` | Fetch `dashboard`, `financial`, `vehicle_utilization`, or `driver_payroll` summaries |

### 7.2 Allowlisted Write Tools (`9` Tools — Always Produce Preview + Confirmation Token)

| Tool Name | MenuKey | Action | Destructive | Target Business Operation |
|---|---|---|---|---|
| `create_expense` | `expenses` | `Create` | No | Proposes new expense with auto-resolved category & vehicle |
| `update_expense` | `expenses` | `Edit` | No | Resolves exact expense & previews before/after values |
| `delete_expense` | `expenses` | `Delete` | **Yes** | Marks soft-deletion preview requiring destructive confirmation |
| `update_vehicle_meter_reading` | `vehicles` | `Edit` | No | Updates vehicle's `CurrentKilometers` / hour meter |
| `create_maintenance_reading` | `maintenance` | `Create` | No | Records service log + service/next-due readings |
| `create_job` | `jobs` | `Create` | No | Creates rental job order with customer, vehicle, unit rate & crew |
| `record_job_payment` | `job_payments` | `Create` | No | Records customer collection against `JOB-XXXX` |
| `settle_crew_payout` | `financials` | `Create` | No | Records crew wage, bonus, withdrawal, fine, or bata payout |
| `update_job_status` | `jobs` | `Edit` | No | Updates job status (`Scheduled`, `In_Progress`, `Completed`, `Cancelled`) |

---

## 8. Multi-Provider Failover, Keep-Alive & Environment Configuration

### 8.1 Provider Capabilities & Cost Tiers

| Provider Key | Implementation | External Tokens | Supports Vision OCR | Supports Tools | Default Failover Priority |
|---|---|---|---|---|---|
| `local-cache` | `app/orchestrator/local_learner.py` | **0** | N/A | **Yes** (Live `.NET` tools) | **Priority 1** (`auto` mode) |
| `local` | `app/providers/ollama_provider.py` | **0** | Vision models (`llava` / `qwen2.5vl`) | **Yes** | **Priority 2** (if `LOCAL_LLM_ENABLED=true`) |
| `gemini` | `app/providers/gemini.py` | Metered | **Yes** | **Yes** | **Priority 3** |
| `openai` | `app/providers/openai_provider.py` | Metered | **Yes** | **Yes** | Fallback #1 |
| `claude` | `app/providers/claude_provider.py` | Metered | **Yes** | **Yes** | Fallback #2 |
| `deepseek` | `app/providers/deepseek_provider.py` | Metered | No | **Yes** | Fallback #3 |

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

### Implemented Endpoints (`AiController` — `[Route("api/ai")]`)
- `GET /api/ai/providers` — List configured providers and capabilities
- `GET /api/ai/health-status` & `POST /api/ai/wakeup` — Inspect / trigger Python engine readiness & provider probe
- `GET /api/ai/conversations`, `GET /api/ai/conversations/{conversationId}/messages`, `DELETE /api/ai/conversations/{conversationId}` — Per-tenant & per-user chat threads
- `POST /api/ai/chat` — Multi-hop AI chat orchestrator (rate-limited by `AiLimiter`)
- `POST /api/ai/actions/{proposalId}/confirm` & `POST /api/ai/actions/{proposalId}/cancel` — Confirm or abort pending write proposals
- `POST /api/ai/meter-readings/analyze` & `POST /api/ai/meter-readings/prepare-save` — Photo upload → Cloudinary + OCR + human review → preview card
- `POST /api/ai/feedback`, `GET /api/ai/feedback`, `PATCH /api/ai/feedback/{feedbackId}/review`, `POST /api/ai/training-examples` — Submit 👍/👎 feedback, 1-click **`Teach Local AI`**, admin review, and company entry rules
- `GET /api/ai/usage` & `GET /api/ai/audits` — Token/cost breakdown (including `$0.00` `local-cache` savings) & compliance audits

### Planned Extensions *(Next Iterations)*
1. **Driver Licence ID & Vehicle RC Card Direct Modal Auto-Fill**: Extend [meter_extractor.py](file:///d:/workspace/NavShift/TRAMSAI/app/ocr/meter_extractor.py) + `DriversPage.tsx` / `VehiclesPage.tsx` hooks to scan DL numbers, TR/NT validity dates, vehicle classes, and RC details straight into onboarding forms using the existing `AiMeterService` review pattern.
2. **Inline Receipt OCR Hook in `ExpensesPage.tsx` Form Modal**: Wire `AiMeterPhotoModal` directly inside the Create Expense modal so scanned `expense_bill` data populates fields interactively before submission in addition to Chat Assistant.
