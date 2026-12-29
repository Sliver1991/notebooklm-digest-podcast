"""Gemini-powered structured classifier for unknown news source domains."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from article_downloader import DownloadedArticle


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
API_KEY_ENV = "GEMINI_API_KEY"
PAID_API_KEY_ENV = "GEMINI_API_KEY_PAID"
_KEY_ENV_NAMES: tuple[str, ...] = (API_KEY_ENV, PAID_API_KEY_ENV)
_PLACEHOLDER_KEY_VALUES: frozenset[str] = frozenset(
    {
        "your_gemini_api_key_here",
        "your_api_key_here",
        "replace_me",
        "changeme",
    }
)
MAX_CLASSIFY_PDF_BYTES = 12 * 1024 * 1024  # 12 MB safety cap for inline PDF bytes


class DomainClassification(BaseModel):
    """Structured classification returned by Gemini for an unknown domain."""

    state: Literal["PASS", "DL", "BLOCK", "SPECIAL", "TRANSIENT_ERROR"] = Field(
        description=(
            "PASS: Complete, freely readable standalone article directly at this URL. "
            "DL: Complete, freely readable article in the downloaded PDF, but requires local browser download "
            "(e.g. NotebookLM crawler failed or heavy client-side JS rendering). "
            "BLOCK: Hard or soft paywall, subscriber-only truncation, login wall, CAPTCHA / anti-bot gate, or 404/unavailable. "
            "SPECIAL: Non-paywalled 'in-between' page, syndication stub linking out to another publisher "
            "(like a short excerpt + 'Continue reading at ...'), redirect/consent wrapper, or unusual format needing custom code. "
            "TRANSIENT_ERROR: Temporary 5xx outage or network timeout — do not permanently classify."
        )
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Confidence in the classification."
    )
    reason: str = Field(
        description="Concise 1-2 sentence explanation of why this state was chosen."
    )
    is_paywall: bool = Field(
        description="True if the article is blocked or truncated behind a subscription/paywall or sign-in wall."
    )
    is_captcha_or_bot_wall: bool = Field(
        description="True if a CAPTCHA, Cloudflare Turnstile, 'verify you are human', or bot-block screen is shown."
    )
    is_interstitial_or_stub: bool = Field(
        description="True if this is an 'in-between' page, syndication stub linking to another site, or wrapper."
    )
    special_summary: str = Field(
        default="",
        description="If state is SPECIAL, detailed description of what the page is and how it behaves.",
    )
    special_pattern: str = Field(
        default="",
        description="If state is SPECIAL, short pattern label (e.g. 'syndication_stub', 'consent_interstitial', 'redirect_wrapper').",
    )
    special_outbound_urls: list[str] = Field(
        default_factory=list,
        description="If state is SPECIAL, candidate external article URLs found on the page.",
    )
    special_recommended_action: str = Field(
        default="",
        description="If state is SPECIAL, concrete suggestion for what a custom Python handler function should extract/do.",
    )


def _is_usable_api_key(val: str | None) -> bool:
    if not val:
        return False
    cleaned = val.strip().strip('"').strip("'")
    if not cleaned:
        return False
    return cleaned.lower() not in _PLACEHOLDER_KEY_VALUES


def _read_dotenv_keys(env_path: Path, keys: tuple[str, ...] = _KEY_ENV_NAMES) -> dict[str, str]:
    found: dict[str, str] = {}
    if not env_path.exists() or not env_path.is_file():
        return found
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            name, raw_val = line.split("=", 1)
            name = name.strip()
            if name in keys and name not in found:
                val = raw_val.strip().strip('"').strip("'")
                if _is_usable_api_key(val):
                    found[name] = val
    except OSError:
        pass
    return found


def get_paid_gemini_api_key(*, dotenv_paths: tuple[Path, ...] | None = None) -> str:
    """Resolve the Gemini API key from env, `.env` files, or Windows registry.

    Checks `GEMINI_API_KEY` first, then falls back to `GEMINI_API_KEY_PAID`.
    """
    for env_name in _KEY_ENV_NAMES:
        val = os.environ.get(env_name, "").strip()
        if _is_usable_api_key(val):
            return val

    app_dir = Path(__file__).resolve().parent
    candidates = dotenv_paths if dotenv_paths is not None else (app_dir.parent / ".env", app_dir / ".env")
    for env_path in candidates:
        values = _read_dotenv_keys(env_path)
        for env_name in _KEY_ENV_NAMES:
            val = values.get(env_name)
            if _is_usable_api_key(val):
                assert val is not None
                os.environ.setdefault(env_name, val)
                return val

    if os.name == "nt":
        try:
            import winreg

            for root, subkey in (
                (winreg.HKEY_CURRENT_USER, r"Environment"),
                (
                    winreg.HKEY_LOCAL_MACHINE,
                    r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
                ),
            ):
                try:
                    with winreg.OpenKey(root, subkey) as reg_key:
                        for env_name in _KEY_ENV_NAMES:
                            try:
                                val, _ = winreg.QueryValueEx(reg_key, env_name)
                                if isinstance(val, str) and _is_usable_api_key(val):
                                    cleaned = val.strip()
                                    os.environ.setdefault(env_name, cleaned)
                                    return cleaned
                            except OSError:
                                continue
                except OSError:
                    continue
        except Exception:
            pass

    raise RuntimeError(
        f"Gemini API key not found. Set {API_KEY_ENV} (or {PAID_API_KEY_ENV}) "
        "in your environment or in app/.env (or pass --no-classify)."
    )


get_gemini_api_key = get_paid_gemini_api_key


def _build_classification_prompt(
    article: DownloadedArticle,
    *,
    notebooklm_failed_direct: bool = False,
) -> str:
    links_lines = []
    for link in article.external_links[:15]:
        cls_part = f" [class={link.css_class}]" if link.css_class else ""
        links_lines.append(f"- {link.text or '(no text)'}: {link.href}{cls_part}")
    links_block = "\n".join(links_lines) if links_lines else "(none)"

    direct_note = (
        "\nIMPORTANT CONTEXT: NotebookLM's own server-side URL importer ALREADY FAILED to load this URL directly. "
        "Therefore, if the downloaded PDF contains the complete, freely readable article, classify it as 'DL' (NOT 'PASS').\n"
        if notebooklm_failed_direct
        else ""
    )

    return (
        "You are classifying a news/article web page for an automated NotebookLM digest pipeline.\n"
        "Inspect BOTH the attached PDF rendering of the page AND the metadata below, then classify the domain into one of:\n"
        "- PASS: Complete, full, freely readable standalone article directly at this URL (no paywall, no login gate, no CAPTCHA, no stub/interstitial).\n"
        "- DL: Complete, full, freely readable article in the PDF or text excerpt (even if a GDPR/cookie consent banner visually overlaps the top of the raw page — our reader-mode PDF extractor strips standard cookie overlays automatically), but needs browser-based PDF download rather than direct URL ingestion (e.g. heavy JS/SPA rendering, cookie overlay blocking crawlers, or NotebookLM crawler blocked).\n"
        "- BLOCK: Paywalled (full or truncated article requiring subscription/sign-in), CAPTCHA / Cloudflare / bot-block challenge, or 404/broken page.\n"
        "- SPECIAL: NOT paywalled, NOT a full standalone article — an 'in-between' page, syndication stub (only a short teaser + 'Continue reading at <external site>' link), aggregator wrapper, or non-cookie interstitial redirect page where the full article text is NOT present and a custom Python handler function is needed. NOTE: an in-page client-side 'Read more' / 'Continue reading' / 'להמשך קריאה' fold button on the same publisher domain (such as Taboola ad folds) does NOT make a page SPECIAL when substantial article text is already present; classify that as PASS (or DL if direct import failed).\n"
        "- TRANSIENT_ERROR: Temporary HTTP 5xx server error or empty timeout page.\n"
        f"{direct_note}\n"
        f"Original URL : {article.url}\n"
        f"Final URL    : {article.final_url}\n"
        f"HTTP Status  : {article.http_status}\n"
        f"Page Title   : {article.title}\n"
        f"Word Count   : {article.word_count}\n"
        f"Scroll Info  : {article.scroll_steps} steps (stopped: {article.scroll_stop_reason})\n\n"
        f"External links found in main body:\n{links_block}\n\n"
        f"Text excerpt:\n{article.text_excerpt[:1800]}\n"
    )


def format_special_source_alert(
    domain: str,
    url: str,
    result: DomainClassification,
) -> str:
    """Format a prominent console report whenever Gemini flags a new SPECIAL source."""
    lines = [
        "",
        "=" * 72,
        f"[SPECIAL SOURCE DETECTED] Domain '{domain}' requires a custom handler!",
        "=" * 72,
        f"  Sample URL         : {url}",
        f"  Confidence         : {result.confidence}",
        f"  Pattern            : {result.special_pattern or 'unspecified'}",
        f"  Reason             : {result.reason}",
    ]
    if result.special_summary:
        lines.append(f"  Summary            : {result.special_summary}")
    if result.special_outbound_urls:
        lines.append("  Outbound URLs      :")
        for out_url in result.special_outbound_urls:
            lines.append(f"    - {out_url}")
    if result.special_recommended_action:
        lines.append(f"  Recommended Handler: {result.special_recommended_action}")
    lines.append(
        "  Next Step          : Add a handler in app/special_handlers.py and set "
        f"'function' for '{domain}' in app/domain_rules.json."
    )
    lines.append("=" * 72)
    return "\n".join(lines)


class GeminiDomainClassifier:
    """Classifies unknown domains using `google-genai` and `GEMINI_API_KEY` (or `GEMINI_API_KEY_PAID`)."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_GEMINI_MODEL,
        api_key: str | None = None,
        client: Any = None,
        timeout_s: float = 45.0,
    ) -> None:
        self.model = model
        self._api_key = api_key
        self._client = client
        self.timeout_s = float(timeout_s)

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        from google import genai

        key = self._api_key or get_paid_gemini_api_key()
        self._client = genai.Client(api_key=key)
        return self._client

    def classify_sync(
        self,
        article: DownloadedArticle,
        *,
        notebooklm_failed_direct: bool = False,
    ) -> DomainClassification:
        """Synchronously classify a downloaded article using Gemini structured output."""
        if article.error:
            return DomainClassification(
                state="TRANSIENT_ERROR",
                confidence="medium",
                reason=f"Playwright download failed before classification: {article.error}",
                is_paywall=False,
                is_captcha_or_bot_wall=False,
                is_interstitial_or_stub=False,
            )

        if article.http_status is not None and article.http_status >= 500:
            return DomainClassification(
                state="TRANSIENT_ERROR",
                confidence="high",
                reason=f"Origin returned temporary server error HTTP {article.http_status}.",
                is_paywall=False,
                is_captcha_or_bot_wall=False,
                is_interstitial_or_stub=False,
            )

        from google.genai import types

        client = self._get_client()
        prompt_text = _build_classification_prompt(
            article,
            notebooklm_failed_direct=notebooklm_failed_direct,
        )

        contents: list[Any] = [prompt_text]
        pdf_for_gemini: Path | None = article.classify_pdf_path or article.pdf_path
        if pdf_for_gemini is not None and pdf_for_gemini.exists():
            pdf_bytes = pdf_for_gemini.read_bytes()
            if 0 < len(pdf_bytes) <= MAX_CLASSIFY_PDF_BYTES:
                contents.append(
                    types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf")
                )

        response = client.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=DomainClassification,
                temperature=0.0,
            ),
        )

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, DomainClassification):
            return parsed
        return DomainClassification.model_validate_json(response.text)

    async def classify(
        self,
        article: DownloadedArticle,
        *,
        notebooklm_failed_direct: bool = False,
    ) -> DomainClassification:
        """Async wrapper around Gemini classification (runs SDK call in a worker thread with hard timeout)."""
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(
                    self.classify_sync,
                    article,
                    notebooklm_failed_direct=notebooklm_failed_direct,
                ),
                timeout=self.timeout_s,
            )
        except asyncio.TimeoutError:
            return DomainClassification(
                state="TRANSIENT_ERROR",
                confidence="medium",
                reason=f"Gemini classification timed out after {int(round(self.timeout_s))}s.",
                is_paywall=False,
                is_captcha_or_bot_wall=False,
                is_interstitial_or_stub=False,
            )
