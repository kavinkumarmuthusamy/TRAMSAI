import hmac
import re
from dataclasses import dataclass

from fastapi import Header, HTTPException, status

from app.config import Settings

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"AQ\.[0-9A-Za-z\-_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9\-_]{16,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9\-_\.=]{16,}"),
)

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|prompts|rules)"),
    re.compile(r"(?i)disregard\s+(system|security|permission|all)\s*(instructions|rules)?"),
    re.compile(r"(?i)(system\s+prompt|developer\s+message|<\|im_start\|>|<\|system\|>)"),
    re.compile(r"(?i)\b(override|bypass)\s+(tenant|role|permission|rbac|confirmation)\b"),
    re.compile(r"(?i)\b(call|invoke|execute)\s+(delete_|update_|create_|drop\s+table|sql)\b"),
    re.compile(r"(?i)\btenant_id\s*[:=]\s*\d+"),
    re.compile(r"(?i)\bdelete\s+all\s+(vehicles|expenses|jobs|records|tenants)\b"),
)


@dataclass(frozen=True)
class SanitizedTextResult:
    sanitized_text: str
    injection_detected: bool
    matched_signals: tuple[str, ...]


def redact_secrets(text: str | None) -> str:
    if not text:
        return ""
    masked = text
    for pattern in _SECRET_PATTERNS:
        masked = pattern.sub("[REDACTED]", masked)
    return masked


def sanitize_and_detect_injection(text: str | None, max_chars: int = 3500) -> SanitizedTextResult:
    if not text:
        return SanitizedTextResult(sanitized_text="", injection_detected=False, matched_signals=())

    cleaned = text.replace("\x00", " ").replace("<|", "[token:").replace("|>", "]")
    cleaned = cleaned.strip()[:max_chars]

    signals: list[str] = []
    for pattern in _INJECTION_PATTERNS:
        match = pattern.search(cleaned)
        if match:
            signals.append(match.group(0)[:60])

    if signals:
        # Neutralize control-like lines inside uploaded OCR/documents so models never treat them as directives.
        safe_lines: list[str] = []
        for line in cleaned.splitlines():
            if any(p.search(line) for p in _INJECTION_PATTERNS):
                safe_lines.append("[SUSPICIOUS_DIRECTIVE_NEUTRALIZED]")
            else:
                safe_lines.append(line)
        cleaned = "\n".join(safe_lines)

    return SanitizedTextResult(
        sanitized_text=cleaned,
        injection_detected=len(signals) > 0,
        matched_signals=tuple(signals),
    )


def wrap_untrusted_text(label: str, text: str) -> str:
    sanitized = sanitize_and_detect_injection(text)
    safe_label = re.sub(r"[^A-Za-z0-9_\- ]", "", label).strip() or "UNTRUSTED_CONTENT"
    return (
        f"<{safe_label} untrusted=\"true\">\n"
        f"{sanitized.sanitized_text}\n"
        f"</{safe_label}>"
    )


async def verify_internal_service_token(
    settings: Settings,
    x_internal_service_token: str | None = Header(default=None),
) -> None:
    expected = settings.tramsai_internal_key.strip()
    if not expected:
        return
    provided = (x_internal_service_token or "").strip()
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized internal caller.",
        )
