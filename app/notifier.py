"""WhatsApp notification client supporting local WAHA (Docker) and GOWA bridges."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import httpx


DEFAULT_NOTIFY_MESSAGE = "Your news podcast is ready!"
DEFAULT_SELECT_MESSAGE = "Select today's news topics:\n{url}"
DEFAULT_NOTIFY_CONFIG_FILE = Path(__file__).with_name("notify_config.json")


@dataclass(frozen=True)
class NotificationConfig:
    """Configuration for sending WhatsApp notifications via a local bridge."""

    enabled: bool = True
    provider: str = "waha"
    base_url: str = "http://127.0.0.1:3000"
    api_key: str = ""
    session: str = "default"
    recipient: str = ""
    test_recipient: str = ""
    message: str = DEFAULT_NOTIFY_MESSAGE
    select_message: str = DEFAULT_SELECT_MESSAGE
    timeout: float = 15.0

    @classmethod
    def load(cls, path: Path) -> "NotificationConfig | None":
        if not path.exists():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid notification config format in {path}")
        return cls(
            enabled=bool(raw.get("enabled", True)),
            provider=str(raw.get("provider", "waha") or "waha").strip().lower(),
            base_url=str(raw.get("base_url", "http://127.0.0.1:3000") or "http://127.0.0.1:3000").rstrip("/"),
            api_key=str(raw.get("api_key", "") or "").strip(),
            session=str(raw.get("session", "default") or "default").strip(),
            recipient=str(raw.get("recipient", "") or "").strip(),
            test_recipient=str(raw.get("test_recipient", "") or "").strip(),
            message=str(raw.get("message", DEFAULT_NOTIFY_MESSAGE) or DEFAULT_NOTIFY_MESSAGE),
            select_message=str(
                raw.get("select_message", DEFAULT_SELECT_MESSAGE) or DEFAULT_SELECT_MESSAGE
            ),
            timeout=float(raw.get("timeout", 15.0) or 15.0),
        )


def is_placeholder_recipient(raw: str) -> bool:
    """Return True if a recipient string is empty or still looks like an unfilled placeholder."""
    cleaned = raw.strip()
    if not cleaned:
        return True
    before_at = cleaned.split("@", 1)[0]
    if re.search(r"[A-Za-z]", before_at):
        return True
    digits = re.sub(r"\D+", "", before_at)
    return len(digits) < 7


def format_waha_chat_id(raw_recipient: str) -> str:
    """Normalize a phone number (e.g. '+1-555-123-4567') or chatId to WAHA chatId format."""
    cleaned = raw_recipient.strip()
    if is_placeholder_recipient(cleaned):
        raise ValueError(
            f"Recipient '{raw_recipient}' is not a valid phone number. "
            "Use international format without '+' (e.g. 15551234567)."
        )
    if "@" in cleaned:
        local_part, suffix = cleaned.split("@", 1)
        digits = re.sub(r"\D+", "", local_part)
        return f"{digits}@{suffix}"
    digits = re.sub(r"\D+", "", cleaned)
    return f"{digits}@c.us"


def format_gowa_phone(raw_recipient: str) -> str:
    """Normalize a phone number to GOWA's expected phone JID format."""
    cleaned = raw_recipient.strip()
    if is_placeholder_recipient(cleaned):
        raise ValueError(
            f"Recipient '{raw_recipient}' is not a valid phone number. "
            "Use international format without '+' (e.g. 15551234567)."
        )
    if "@" in cleaned:
        local_part, suffix = cleaned.split("@", 1)
        digits = re.sub(r"\D+", "", local_part)
        return f"{digits}@{suffix}"
    digits = re.sub(r"\D+", "", cleaned)
    return f"{digits}@s.whatsapp.net"


def render_message(template: str, *, title: str = "", url: str = "") -> str:
    """Substitute optional {title} and {url} placeholders without choking on other braces."""
    result = template
    if "{title}" in result:
        result = result.replace("{title}", title)
    if "{url}" in result:
        result = result.replace("{url}", url)
    return result


async def send_whatsapp_notification(
    config: NotificationConfig,
    *,
    target_recipient: str | None = None,
    message_override: str | None = None,
    title: str = "",
    url: str = "",
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[bool, str]:
    """Send a single WhatsApp text message via the configured local bridge.

    Returns `(True, info_message)` on success or `(False, error_message)` on failure.
    Never raises network/HTTP exceptions so callers can keep going gracefully.
    """
    raw_target = (target_recipient if target_recipient is not None else config.recipient).strip()
    if is_placeholder_recipient(raw_target):
        return (
            False,
            "Recipient phone number is not configured yet (update notify_config.json with digits like 15551234567).",
        )

    text = render_message(
        message_override if message_override is not None else config.message,
        title=title,
        url=url,
    )

    headers: dict[str, str] = {"Content-Type": "application/json"}
    if config.provider == "waha":
        endpoint = f"{config.base_url}/api/sendText"
        if config.api_key:
            headers["X-Api-Key"] = config.api_key
        chat_id = format_waha_chat_id(raw_target)
        payload = {
            "session": config.session,
            "chatId": chat_id,
            "text": text,
        }
    elif config.provider == "gowa":
        endpoint = f"{config.base_url}/send/message"
        chat_id = format_gowa_phone(raw_target)
        payload = {
            "phone": chat_id,
            "message": text,
        }
    else:
        return (False, f"Unsupported WhatsApp provider: {config.provider!r}")

    try:
        async with httpx.AsyncClient(timeout=config.timeout, transport=transport) as client:
            response = await client.post(endpoint, headers=headers, json=payload)
            if response.status_code >= 400:
                detail = response.text.strip().splitlines()[0][:200] if response.text else ""
                return (
                    False,
                    f"Bridge returned HTTP {response.status_code} from {endpoint}: {detail}",
                )
            return (True, f"Sent WhatsApp message to {chat_id}")
    except httpx.ConnectError:
        return (
            False,
            f"Could not connect to {config.base_url} (is the WAHA Docker container running?).",
        )
    except httpx.TimeoutException:
        return (False, f"Timed out after {config.timeout:.0f}s contacting {endpoint}.")
    except Exception as exc:
        return (False, f"WhatsApp notification error ({type(exc).__name__}: {exc})")
