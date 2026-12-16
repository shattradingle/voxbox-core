"""Redact and bound foreground tool previews."""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

_SENSITIVE_KEY_EXACT = frozenset(
    {
        "password",
        "passwd",
        "passphrase",
        "secret",
        "secrets",
        "token",
        "tokens",
        "api_key",
        "apikey",
        "auth",
        "authorization",
        "cookie",
        "cookies",
        "set_cookie",
        "private_key",
        "credential",
        "credentials",
        "access_token",
        "refresh_token",
        "auth_token",
        "id_token",
        "bearer",
        "jwt",
        "client_secret",
        "session_token",
        "session_key",
        "secret_key",
        "signing_key",
        "encryption_key",
        "ssh_key",
        "pin",
        "otp",
        "totp",
    }
)
_SENSITIVE_KEY_SUFFIXES = (
    "_secret",
    "_password",
    "_passwd",
    "_passphrase",
    "_token",
    "_api_key",
    "_apikey",
    "_private_key",
    "_credential",
    "_credentials",
    "_auth",
    "_cookie",
    "_pin",
    "_otp",
)
_SENSITIVE_CLI_FLAGS = frozenset(
    {
        "--password",
        "--passwd",
        "--passphrase",
        "--secret",
        "--token",
        "--api-key",
        "--apikey",
        "--auth",
        "--authorization",
        "--credential",
        "--pin",
        "--otp",
    }
)
_EXTRA_SECRET_RES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(--?(?:password|passwd|passphrase|secret|token|api[-_]?key|auth|authorization|cookie|credential|pin|otp)\s*[=:]\s*)(\S+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b([A-Z0-9_]*(?:SECRET|PASSWORD|PASSWD|TOKEN|API_KEY|APIKEY|PRIVATE_KEY|CREDENTIAL|AUTH_KEY)[A-Z0-9_]*=)([^\s\"']+|\"[^\"]*\"|'[^']*')"
    ),
    re.compile(
        r"\b(Authorization\s*:\s*(?:Basic|Bearer|Token|Digest)\s+)(\S+)",
        re.IGNORECASE,
    ),
    re.compile(r"(https?://[^:/@\s]+:)([^@\s]+)(@)", re.IGNORECASE),
)

_SEND_ACTION_TOKENS = frozenset({"send", "sendto", "sendmail"})
_COMMS_NOUN_TOKENS = frozenset(
    {
        "email",
        "mail",
        "sms",
        "dm",
        "message",
        "messages",
        "whatsapp",
        "telegram",
        "discord",
        "slack",
        "tweet",
        "post",
        "call",
        "outreach",
        "webhook",
    }
)
_COMMS_VERB_TOKENS = frozenset(
    {
        "reply",
        "forward",
        "post",
        "publish",
        "broadcast",
        "make",
        "place",
        "dial",
        "deliver",
        "dispatch",
    }
)
_PAYMENT_TOKENS = frozenset(
    {
        "pay",
        "payment",
        "payments",
        "payout",
        "payouts",
        "checkout",
        "purchase",
        "buy",
        "charge",
        "billing",
        "refund",
        "wire",
        "remit",
        "stripe",
        "paypal",
    }
)
_SUBMISSION_TOKENS = frozenset({"submit", "submission", "submissions"})


class _ApprovalPreviewError(ValueError):
    """Raised when tool arguments cannot be safely previewed without truncation."""


def _blocked_bridge_reason(tool_name: str) -> str | None:
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", tool_name).lower()
    tokens = set(re.findall(r"[a-z0-9]+", snake))
    if "phone_action" in snake or (
        "phone" in tokens and bool(tokens & {"action", "actions", "tap", "swipe", "type", "adb"})
    ):
        return f"Tool '{tool_name}' is blocked: phone_action is disallowed via approval bridge"
    if tokens & _SEND_ACTION_TOKENS or (
        bool(tokens & _COMMS_NOUN_TOKENS) and bool(tokens & _COMMS_VERB_TOKENS)
    ):
        return f"Tool '{tool_name}' is blocked: external sending is disallowed via approval bridge"
    if (
        tokens & _PAYMENT_TOKENS
        or ("transfer" in tokens and bool(tokens & {"funds", "money", "bank", "wire", "balance"}))
        or ("invoice" in tokens and bool(tokens & {"pay", "charge", "send", "issue"}))
        or ("faster" in tokens and "payments" in tokens)
    ):
        return f"Tool '{tool_name}' is blocked: payment tools are disallowed via approval bridge"
    if tokens & _SUBMISSION_TOKENS:
        return f"Tool '{tool_name}' is blocked: submission tools are disallowed via approval bridge"
    return None


def _is_sensitive_key(key: str) -> bool:
    norm = re.sub(r"[\s-]+", "_", key.strip().lower())
    return norm in _SENSITIVE_KEY_EXACT or norm.endswith(_SENSITIVE_KEY_SUFFIXES)


def _redact_text(text: str) -> str:
    if any(ch in text for ch in ("\x00", "\r", "\x1b")):
        raise _ApprovalPreviewError("Approval preview rejected control characters in arguments")
    from voxbox.brain.speech_gate import redact_secrets

    cleaned, _ = redact_secrets(text)
    for idx, pattern in enumerate(_EXTRA_SECRET_RES):
        repl = r"\1[redacted]\3" if idx == 3 else r"\1[redacted]"
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


def _redact_argv_items(items: list[Any]) -> list[Any]:
    out: list[Any] = []
    redact_next = False
    header_next = False
    for item in items:
        if not isinstance(item, str):
            redact_next = False
            header_next = False
            out.append(_redact_preview_value(item))
            continue
        if redact_next:
            if any(ch in item for ch in ("\x00", "\r", "\x1b")):
                raise _ApprovalPreviewError("Approval preview rejected control characters in arguments")
            out.append("[redacted]")
            redact_next = False
            continue
        if header_next:
            header_next = False
            if re.match(r"^(?:authorization|x-api-key|cookie)\s*:", item, re.IGNORECASE):
                head = item.split(":", 1)[0]
                out.append(f"{head}: [redacted]")
                continue
        lower = item.strip().lower()
        if lower in _SENSITIVE_CLI_FLAGS:
            redact_next = True
            out.append(item)
            continue
        if lower in {"-h", "--header"}:
            header_next = True
            out.append(item)
            continue
        out.append(_redact_text(item))
    return out


def _redact_preview_value(value: Any, *, key_name: str | None = None) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, (list, tuple)):
        items = list(value)
        if key_name == "argv":
            return _redact_argv_items(items)
        return [_redact_preview_value(item) for item in items]
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for raw_k, raw_v in value.items():
            if not isinstance(raw_k, str):
                raise _ApprovalPreviewError("Approval preview requires string argument keys")
            _redact_text(raw_k)
            if _is_sensitive_key(raw_k):
                redacted[raw_k] = "[redacted]"
            else:
                redacted[raw_k] = _redact_preview_value(raw_v, key_name=raw_k)
        return redacted
    raise _ApprovalPreviewError(f"Unsupported argument type in approval preview: {type(value).__name__}")


def _build_approval_summary(
    name: str,
    args: dict[str, Any],
    *,
    cwd: str | None,
    argv: Sequence[str] | None,
    max_chars: int,
) -> str:
    preview_args = dict(args)
    if cwd is not None:
        preview_args["cwd"] = cwd
    if argv is not None:
        preview_args["argv"] = list(argv)
    redacted = _redact_preview_value(preview_args)
    try:
        parts = [
            f"{k}={json.dumps(v, ensure_ascii=True, sort_keys=True, separators=(',', ':'), allow_nan=False)}"
            for k, v in redacted.items()
        ]
    except (TypeError, ValueError) as exc:
        raise _ApprovalPreviewError(f"Unable to serialize approval preview for '{name}': {exc}") from exc
    summary = f"{name}({', '.join(parts)})"
    if len(summary) > max_chars:
        raise _ApprovalPreviewError(
            f"Approval preview for '{name}' exceeds {max_chars} chars; failing closed without truncation"
        )
    return summary
