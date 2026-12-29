"""Create a NotebookLM Audio Overview (podcast) from a curated news digest in the clipboard.

Extracts all URLs from the digest as NotebookLM sources, cleans the text (optionally
excluding a trailing note paragraph like `*(Note: ...)*`), and passes the cleaned text
as the custom instructions prompt for NotebookLM's Audio Overview.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable
from urllib.parse import unquote, urlparse

import httpx
import pyperclip

from article_downloader import ArticleDownloader, DownloadedArticle
from domain_classifier import (
    DEFAULT_GEMINI_MODEL,
    DomainClassification,
    GeminiDomainClassifier,
    format_special_source_alert,
)
from domain_db import (
    DEFAULT_RECLASSIFY_THRESHOLD,
    DEFAULT_RULES_FILE,
    DEFAULT_TRANSIENT_BLOCK_THRESHOLD,
    VALID_STATES,
    DomainRuleStore,
    canonical_rule_domain,
)
from google_news_enricher import (
    DEFAULT_GNEWS_CACHE_MINUTES,
    DEFAULT_GNEWS_MAX_AGE_HOURS,
    DEFAULT_GOOGLE_NEWS_URL,
    DEFAULT_MIN_TOPIC_ARTICLES,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_TARGET_TOPIC_ARTICLES,
    GNewsEnrichmentResult,
    LOCAL_BROWSER_PROFILE_DIR,
    LOCAL_SCRAPED_CACHE_FILE,
    DashboardArticle,
    SparseTopicQuery,
    enrich_sparse_topics,
    has_interactive_stdin,
    load_fresh_dashboard_cache,
    parse_article_timestamp,
    save_dashboard_cache,
    scrape_google_news_dashboard,
    utc_now,
)
from notifier import (
    DEFAULT_NOTIFY_CONFIG_FILE,
    DEFAULT_SELECT_MESSAGE,
    NotificationConfig,
    is_placeholder_recipient,
    send_whatsapp_notification,
)
from profiles import (
    DEFAULT_LONG_MAX_REDDIT_TOPICS,
    DEFAULT_LONG_MAX_TOPICS,
    DEFAULT_USER_PROFILE,
    USER_PROFILES,
    get_user_profile,
)
from reddit_enricher import (
    DEFAULT_REDDIT_CACHE_MINUTES,
    DEFAULT_REDDIT_MAX_AGE_DAYS,
    DEFAULT_REDDIT_MAX_COMMENTS,
    DEFAULT_REDDIT_MAX_THREADS,
    DEFAULT_REDDIT_MIN_COMMENTS,
    RedditEnrichmentResult,
    RedditThread,
    RedditTopicQuery,
    find_reddit_discussions,
    infer_topic_categories,
    render_combined_reddit_source,
)
from smart_blacklist import (
    DEFAULT_FAIL_THRESHOLD,
    SmartBlacklistStore,
    normalize_domain,
)
from special_handlers import (
    HTTP_USER_AGENT,
    SPECIAL_HANDLERS,
    extract_syndicated_target_url,
)
from topic_grouper import (
    DEFAULT_TOPIC_GEMINI_MODEL,
    SelectableTopic,
    build_selectable_topics,
    selectable_topics_to_parsed_digest,
)
from translator import translate_topics_to_russian
from web_selector import (
    DEFAULT_SELECT_LINK_DELAY_SECONDS,
    DEFAULT_SELECT_TIMEOUT_MINUTES,
    run_web_topic_selection,
)
from windows_notifier import send_windows_notification


MARKDOWN_LINK_RE = re.compile(r"\[([^\]]*)\]\((https?://[^)\s]+)\)", re.IGNORECASE)
_URL_SAFE_CHAR = r"(?:(?!https?://)[^\s<>\[\])\u200b\u200c\u200d\ufeff])"
_GOOGLE_PREFIX_PARAM = r"(?:(?!https?://)[^&\s<>\[\])\u200b\u200c\u200d\ufeff]+&)*"
_GOOGLE_WRAPPER_PATTERN = (
    rf"https?://(?:www\.)?google\.[a-z]{{2,3}}(?:\.[a-z]{{2}})?/(?:search|url)\?"
    rf"{_GOOGLE_PREFIX_PARAM}(?:q|url)="
    rf"(?:https?://{_URL_SAFE_CHAR}+|https?%3A%2F%2F{_URL_SAFE_CHAR}+)"
)
BARE_URL_RE = re.compile(
    rf"(?:{_GOOGLE_WRAPPER_PATTERN}|https?://{_URL_SAFE_CHAR}+)",
    re.IGNORECASE,
)
_GOOGLE_SEARCH_HOST_RE = re.compile(
    r"^(?:www\.)?google\.[a-z]{2,3}(?:\.[a-z]{2})?$",
    re.IGNORECASE,
)
_GOOGLE_TRACKING_PARAMS: frozenset[str] = frozenset(
    {
        "sa",
        "ved",
        "usg",
        "oq",
        "gs_lcrp",
        "sourceid",
        "source",
        "ie",
        "ei",
        "rlz",
        "client",
        "sca_esv",
        "uact",
        "sclient",
        "ust",
        "sxsrf",
        "hl",
        "gl",
        "bih",
        "biw",
        "dpr",
        "cshid",
        "sei",
    }
)
DIGEST_DATE_RE = re.compile(r"digest\s+for\s+([^\r\n:]+)", re.IGNORECASE)
HEADING_RE = re.compile(r"^#{1,6}\s+\S")

# Default location for persistent per-domain failure tracking and smart blacklisting.
DEFAULT_BLACKLIST_FILE = Path(__file__).with_name("source_health.json")
DEFAULT_SNAPSHOT_FILE = Path(__file__).resolve().parent / "data" / "last_run.json"
DEFAULT_CHECKPOINTS_DIR = DEFAULT_SNAPSHOT_FILE.parent / "checkpoints"
CHECKPOINT_STAGE_FILES: dict[str, str] = {
    "grouped": "stage_1_grouped.json",
    "translated": "stage_2_translated.json",
    "selected": "stage_3_selected.json",
    "reddit_enriched": "stage_4_reddit.json",
}
CHECKPOINT_STAGE_ALIASES: dict[str, str] = {
    "reddit": "reddit_enriched",
}

# Domains whose pages are syndication stubs that should be resolved to their target article URL.
# If resolution fails (or --no-resolve-urls is passed), URLs on these domains are dropped.
RESOLVE_THEN_DROP_DOMAINS: tuple[str, ...] = ("jewishrhody.com",)

# Domains always stripped before sending sources to NotebookLM.
# Add any domain here (e.g. "example.com") or pass --block-domain on the CLI.
DEFAULT_BLOCKED_DOMAINS: tuple[str, ...] = ()


@dataclass(frozen=True)
class DigestBlock:
    """A structured block inside a parsed digest (heading, topic with URLs, text, or note)."""

    kind: str  # "heading" | "topic" | "text" | "note"
    text: str
    urls: tuple[str, ...] = ()
    section: str | None = None
    reddit_threads: tuple[RedditThread, ...] = ()

    @property
    def label(self) -> str:
        first_line = self.text.splitlines()[0].strip() if self.text else ""
        headline = first_line.split(":", 1)[0].strip() if ":" in first_line[:120] else first_line
        if len(headline) > 90:
            headline = headline[:87].rstrip() + "..."
        if self.section:
            section_clean = self.section.lstrip("#").strip()
            return f"[{section_clean}] {headline}"
        return headline


@dataclass(frozen=True)
class ParsedDigest:
    """Structured result extracted from a clipboard digest."""

    title: str
    urls: list[str]
    prompt: str
    excluded_note: str | None = None
    blocks: tuple[DigestBlock, ...] = ()


@dataclass(frozen=True)
class UrlResolutionReport:
    """Result of resolving syndication links and filtering blocked domains."""

    urls: list[str]
    resolved: list[tuple[str, str]]
    dropped: list[tuple[str, str]]
    url_map: dict[str, str | None] = field(default_factory=dict)


def _host_matches_domain(url: str, domains: Iterable[str]) -> bool:
    host = (urlparse(url).hostname or "").lower().rstrip(".")
    if not host:
        return False
    for raw_domain in domains:
        domain = raw_domain.strip().lower().lstrip(".")
        if not domain:
            continue
        if host == domain or host.endswith(f".{domain}"):
            return True
    return False


async def _fetch_html(url: str, client: httpx.AsyncClient) -> str:
    response = await client.get(url)
    response.raise_for_status()
    return response.text


async def resolve_source_urls(
    urls: list[str],
    *,
    blocked_domains: Iterable[str] = DEFAULT_BLOCKED_DOMAINS,
    smart_blocked_domains: Iterable[str] = (),
    resolve_syndicated: bool = True,
    fetch_html: Callable[[str], Awaitable[str]] | None = None,
    timeout: float = 15.0,
) -> UrlResolutionReport:
    """Resolve syndication URLs (like jewishrhody.com) and strip blacklisted/unresolved URLs."""
    blocked = tuple(d.strip().lower() for d in blocked_domains if d.strip())
    smart_blocked = tuple(d.strip().lower() for d in smart_blocked_domains if d.strip())
    resolved_pairs: list[tuple[str, str]] = []
    dropped_pairs: list[tuple[str, str]] = []

    needs_fetch = [
        url
        for url in urls
        if resolve_syndicated
        and not _host_matches_domain(url, blocked)
        and not _host_matches_domain(url, smart_blocked)
        and _host_matches_domain(url, RESOLVE_THEN_DROP_DOMAINS)
    ]

    fetched_targets: dict[str, tuple[str | None, str | None]] = {}
    if needs_fetch:
        async def _resolve_one(
            url: str, fetcher: Callable[[str], Awaitable[str]]
        ) -> tuple[str, str | None, str | None]:
            try:
                html_text = await fetcher(url)
                target = extract_syndicated_target_url(html_text, url)
                if not target:
                    return (url, None, "no target article link found on page")
                return (url, target, None)
            except Exception as exc:
                return (url, None, f"failed to fetch page ({type(exc).__name__}: {exc})")

        if fetch_html is not None:
            results = await asyncio.gather(*(_resolve_one(u, fetch_html) for u in needs_fetch))
        else:
            async with httpx.AsyncClient(
                follow_redirects=True,
                timeout=timeout,
                headers={"User-Agent": HTTP_USER_AGENT},
            ) as http_client:
                results = await asyncio.gather(
                    *(_resolve_one(u, lambda target_u: _fetch_html(target_u, http_client)) for u in needs_fetch)
                )

        for orig_url, target_url, err in results:
            fetched_targets[orig_url] = (target_url, err)

    final_urls: list[str] = []
    seen: set[str] = set()
    url_map: dict[str, str | None] = {}

    for url in urls:
        if _host_matches_domain(url, blocked):
            dropped_pairs.append((url, "blocked domain"))
            url_map[url] = None
            continue
        if _host_matches_domain(url, smart_blocked):
            dropped_pairs.append((url, "smart blacklist (repeated failures)"))
            url_map[url] = None
            continue

        candidate = url
        if _host_matches_domain(url, RESOLVE_THEN_DROP_DOMAINS):
            if not resolve_syndicated:
                dropped_pairs.append((url, "incompatible domain (--no-resolve-urls)"))
                url_map[url] = None
                continue
            target_url, err = fetched_targets.get(url, (None, "resolution failed"))
            if not target_url:
                dropped_pairs.append((url, err or "could not resolve target article"))
                url_map[url] = None
                continue
            if _host_matches_domain(target_url, blocked):
                dropped_pairs.append((url, f"resolved target blocked ({target_url})"))
                url_map[url] = None
                continue
            if _host_matches_domain(target_url, smart_blocked):
                dropped_pairs.append((url, f"resolved target in smart blacklist ({target_url})"))
                url_map[url] = None
                continue
            resolved_pairs.append((url, target_url))
            candidate = target_url

        url_map[url] = candidate
        if candidate not in seen:
            seen.add(candidate)
            final_urls.append(candidate)

    return UrlResolutionReport(
        urls=final_urls,
        resolved=resolved_pairs,
        dropped=dropped_pairs,
        url_map=url_map,
    )


def _is_final_note(paragraph: str) -> bool:
    """Return True if a trailing paragraph looks like a meta note (e.g. `*(Note: ...)*`)."""
    text = paragraph.strip()
    if not text:
        return False

    # Strip leading blockquote markers or horizontal formatting
    text = re.sub(r"^>\s*", "", text).strip()

    # Strip matching outer Markdown emphasis (*...*, **...**, _..._, __...__)
    while len(text) >= 2 and (
        (text.startswith("*") and text.endswith("*"))
        or (text.startswith("_") and text.endswith("_"))
    ):
        text = text[1:-1].strip()

    lowered = text.lower()
    if lowered.startswith("(note:") and text.endswith(")"):
        return True
    if lowered.startswith("note:"):
        return True
    return False


def _clean_url(url: str) -> str:
    """Trim surrounding whitespace/zero-width chars and trailing non-URL punctuation."""
    cleaned = url.strip().strip("\u200b\u200c\u200d\ufeff")
    while cleaned and cleaned[-1] in ".,;:!?":
        cleaned = cleaned[:-1]
    while cleaned.endswith(")") and cleaned.count(")") > cleaned.count("("):
        cleaned = cleaned[:-1]
    while cleaned.endswith("(") and cleaned.count("(") > cleaned.count(")"):
        cleaned = cleaned[:-1]
    return cleaned


def unwrap_google_search_url(url: str) -> str:
    """Unwrap Google Search/redirect URLs (`google.*/search?q=...`, `/url?q=...`) to target URLs."""
    current = url
    for _ in range(2):
        parsed = urlparse(current)
        host = (parsed.hostname or "").lower().rstrip(".")
        if not _GOOGLE_SEARCH_HOST_RE.match(host):
            break
        if parsed.path.lower() not in ("/search", "/url") or not parsed.query:
            break

        candidate: str | None = None
        for match in re.finditer(r"(?:^|&)(?:q|url)=", parsed.query, re.IGNORECASE):
            tail = parsed.query[match.end() :]
            if re.match(r"https?%3a%2f%2f", tail, re.IGNORECASE):
                candidate = unquote(tail.split("&", 1)[0])
                break
            if re.match(r"https?://", tail, re.IGNORECASE):
                parts = tail.split("&")
                base = parts[0]
                extras = parts[1:]
                while extras:
                    key = extras[-1].split("=", 1)[0].lower()
                    if key in _GOOGLE_TRACKING_PARAMS:
                        extras.pop()
                    else:
                        break
                candidate = "&".join([base, *extras])
                break

        if not candidate:
            break
        if parsed.fragment and "#" not in candidate:
            candidate = f"{candidate}#{parsed.fragment}"
        candidate = _clean_url(candidate)
        lowered = candidate.lower()
        if candidate != current and (lowered.startswith("http://") or lowered.startswith("https://")):
            current = candidate
        else:
            break
    return current


def _derive_title(text: str) -> str:
    """Infer a friendly notebook title from the digest header, or fall back to today's date."""
    match = DIGEST_DATE_RE.search(text)
    if match:
        date_label = match.group(1).strip().rstrip(":.")
        if date_label:
            return f"News Digest - {date_label}"
    return f"News Digest - {dt.date.today().isoformat()}"


def _slugify_filename(title: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", title).strip("_")
    return slug or "notebooklm_podcast"


def _extract_paragraph_urls_and_text(paragraph: str) -> tuple[str, list[str]]:
    """Strip URLs from a single paragraph and return `(cleaned_text, unique_urls)`."""
    para_urls: list[str] = []
    seen_para: set[str] = set()

    def record_url(raw_url: str) -> None:
        parts = BARE_URL_RE.findall(raw_url) or [raw_url]
        for part in parts:
            cleaned = _clean_url(part)
            if cleaned:
                cleaned = _clean_url(unwrap_google_search_url(cleaned))
            if cleaned and cleaned not in seen_para:
                seen_para.add(cleaned)
                para_urls.append(cleaned)

    cleaned_lines: list[str] = []
    for line in paragraph.split("\n"):
        stripped = line.strip()

        full_md = MARKDOWN_LINK_RE.fullmatch(stripped)
        if full_md:
            record_url(full_md.group(2))
            continue

        full_bare = BARE_URL_RE.fullmatch(stripped)
        if full_bare:
            record_url(full_bare.group(0))
            continue

        def _replace_md(match: re.Match[str]) -> str:
            label = match.group(1).strip()
            url = match.group(2)
            record_url(url)
            if not label or not BARE_URL_RE.sub("", label).strip("\u200b\u200c\u200d\ufeff \t\r\n"):
                return ""
            return label

        line_no_md = MARKDOWN_LINK_RE.sub(_replace_md, line)

        def _replace_bare(match: re.Match[str]) -> str:
            record_url(match.group(0))
            return ""

        line_clean = BARE_URL_RE.sub(_replace_bare, line_no_md)
        line_clean = re.sub(r"[ \t]{2,}", " ", line_clean).rstrip("\u200b\u200c\u200d\ufeff \t")

        if stripped and not line_clean.strip("\u200b\u200c\u200d\ufeff \t\r\n"):
            continue
        cleaned_lines.append(line_clean)

    cleaned_text = "\n".join(cleaned_lines).strip()
    return cleaned_text, para_urls


def parse_digest(raw_text: str, *, exclude_final_note: bool = True) -> ParsedDigest:
    """Parse clipboard digest text into source URLs, structured topics, and a cleaned prompt."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        raise ValueError("Input text is empty.")

    paragraphs = re.split(r"\n[ \t]*\n+", normalized)
    excluded_note: str | None = None
    has_kept_final_note = False

    if paragraphs and _is_final_note(paragraphs[-1]):
        if exclude_final_note:
            excluded_note = paragraphs.pop().strip()
        else:
            has_kept_final_note = True

    urls: list[str] = []
    seen_urls: set[str] = set()
    blocks: list[DigestBlock] = []
    current_section: str | None = None

    for idx, paragraph in enumerate(paragraphs):
        is_kept_note = has_kept_final_note and idx == len(paragraphs) - 1
        cleaned_text, para_urls = _extract_paragraph_urls_and_text(paragraph)

        for u in para_urls:
            if u not in seen_urls:
                seen_urls.add(u)
                urls.append(u)

        if is_kept_note and cleaned_text:
            blocks.append(DigestBlock(kind="note", text=cleaned_text, section=None))
            continue

        if cleaned_text and not para_urls and "\n" not in cleaned_text and HEADING_RE.match(cleaned_text):
            current_section = cleaned_text
            blocks.append(DigestBlock(kind="heading", text=cleaned_text, section=current_section))
            continue

        if not cleaned_text and para_urls:
            # URL-only paragraph separated by a blank line from its story: attach to preceding block.
            if blocks and blocks[-1].kind in ("text", "topic") and blocks[-1].section == current_section:
                prev = blocks[-1]
                merged_urls = list(prev.urls)
                for u in para_urls:
                    if u not in merged_urls:
                        merged_urls.append(u)
                blocks[-1] = DigestBlock(
                    kind="topic",
                    text=prev.text,
                    urls=tuple(merged_urls),
                    section=prev.section,
                )
            continue

        if cleaned_text and para_urls:
            blocks.append(
                DigestBlock(
                    kind="topic",
                    text=cleaned_text,
                    urls=tuple(para_urls),
                    section=current_section,
                )
            )
            continue

        if cleaned_text:
            blocks.append(DigestBlock(kind="text", text=cleaned_text, section=current_section))

    prompt = "\n\n".join(block.text for block in blocks if block.text).strip()

    return ParsedDigest(
        title=_derive_title(prompt),
        urls=urls,
        prompt=prompt,
        excluded_note=excluded_note,
        blocks=tuple(blocks),
    )


def remap_digest_urls(parsed: ParsedDigest, url_map: dict[str, str | None]) -> ParsedDigest:
    """Update topic URLs after syndication resolution and blacklist filtering."""
    new_urls: list[str] = []
    seen_all: set[str] = set()
    for orig in parsed.urls:
        mapped = url_map.get(orig, orig)
        if mapped and mapped not in seen_all:
            seen_all.add(mapped)
            new_urls.append(mapped)

    new_blocks: list[DigestBlock] = []
    for block in parsed.blocks:
        if block.kind != "topic":
            new_blocks.append(block)
            continue
        remapped: list[str] = []
        seen_topic: set[str] = set()
        for orig in block.urls:
            mapped = url_map.get(orig, orig)
            if mapped and mapped not in seen_topic:
                seen_topic.add(mapped)
                remapped.append(mapped)
        new_blocks.append(
            DigestBlock(
                kind="topic",
                text=block.text,
                urls=tuple(remapped),
                section=block.section,
                reddit_threads=block.reddit_threads,
            )
        )

    return ParsedDigest(
        title=parsed.title,
        urls=new_urls,
        prompt=parsed.prompt,
        excluded_note=parsed.excluded_note,
        blocks=tuple(new_blocks),
    )


def find_sparse_topics(
    parsed: ParsedDigest,
    *,
    min_articles: int = DEFAULT_MIN_TOPIC_ARTICLES,
    target_articles: int = DEFAULT_TARGET_TOPIC_ARTICLES,
) -> list[SparseTopicQuery]:
    """Return topic blocks that currently have fewer than `min_articles` usable URLs."""
    if min_articles <= 0 or target_articles <= 0:
        return []

    sparse: list[SparseTopicQuery] = []
    for idx, block in enumerate(parsed.blocks):
        if block.kind != "topic":
            continue
        count = len(block.urls)
        if count < min_articles:
            needed = max(0, target_articles - count)
            if needed > 0:
                sparse.append(
                    SparseTopicQuery(
                        block_index=idx,
                        label=block.label,
                        text=block.text,
                        existing_urls=block.urls,
                        needed=needed,
                    )
                )
    return sparse


def attach_urls_to_topics(
    parsed: ParsedDigest,
    additions_by_block: dict[int, list[str]],
) -> ParsedDigest:
    """Attach newly discovered URLs to their target topic blocks and to `parsed.urls`."""
    if not additions_by_block:
        return parsed

    new_urls = list(parsed.urls)
    seen_all = set(parsed.urls)
    new_blocks: list[DigestBlock] = []

    for idx, block in enumerate(parsed.blocks):
        extras = additions_by_block.get(idx)
        if block.kind == "topic" and extras:
            merged = list(block.urls)
            seen_topic = set(block.urls)
            for raw_url in extras:
                cleaned = raw_url.strip()
                if not cleaned:
                    continue
                if cleaned not in seen_topic:
                    seen_topic.add(cleaned)
                    merged.append(cleaned)
                if cleaned not in seen_all:
                    seen_all.add(cleaned)
                    new_urls.append(cleaned)
            new_blocks.append(
                DigestBlock(
                    kind="topic",
                    text=block.text,
                    urls=tuple(merged),
                    section=block.section,
                    reddit_threads=block.reddit_threads,
                )
            )
        else:
            new_blocks.append(block)

    return ParsedDigest(
        title=parsed.title,
        urls=new_urls,
        prompt=parsed.prompt,
        excluded_note=parsed.excluded_note,
        blocks=tuple(new_blocks),
    )


def _merge_routing_history(
    pre_routing: RoutingResult,
    final_routing: RoutingResult,
) -> RoutingResult:
    """Preserve resolved/dropped entries from a pre-enrichment pass on the final routing result."""
    if pre_routing is final_routing:
        return final_routing

    seen_resolved: set[tuple[str, str]] = set()
    merged_resolved: list[tuple[str, str]] = []
    for pair in pre_routing.resolved + final_routing.resolved:
        if pair not in seen_resolved:
            seen_resolved.add(pair)
            merged_resolved.append(pair)

    seen_dropped: set[tuple[str, str]] = set()
    merged_dropped: list[tuple[str, str]] = []
    for pair in pre_routing.dropped + final_routing.dropped:
        if pair not in seen_dropped:
            seen_dropped.add(pair)
            merged_dropped.append(pair)

    final_routing.resolved = merged_resolved
    final_routing.dropped = merged_dropped
    return final_routing


def _serialize_parsed_digest(parsed: ParsedDigest) -> dict[str, Any]:
    return {
        "title": parsed.title,
        "urls": list(parsed.urls),
        "prompt": parsed.prompt,
        "excluded_note": parsed.excluded_note,
        "blocks": [
            {
                "kind": block.kind,
                "text": block.text,
                "urls": list(block.urls),
                "section": block.section,
                "reddit_threads": [rt.to_dict() for rt in block.reddit_threads],
            }
            for block in parsed.blocks
        ],
    }


def _deserialize_parsed_digest(raw_parsed: dict[str, Any], *, source_desc: str = "snapshot") -> ParsedDigest:
    raw_blocks = raw_parsed.get("blocks")
    if not isinstance(raw_blocks, list):
        raise ValueError(f"Snapshot in {source_desc} is missing blocks.")

    blocks: list[DigestBlock] = []
    for item in raw_blocks:
        if not isinstance(item, dict):
            continue
        raw_threads = item.get("reddit_threads") or []
        reddit_threads = tuple(
            RedditThread.from_dict(rt) for rt in raw_threads if isinstance(rt, dict)
        )
        blocks.append(
            DigestBlock(
                kind=str(item.get("kind") or "text"),
                text=str(item.get("text") or ""),
                urls=tuple(str(u) for u in (item.get("urls") or []) if u),
                section=str(item["section"]) if item.get("section") is not None else None,
                reddit_threads=reddit_threads,
            )
        )

    urls = [str(u) for u in (raw_parsed.get("urls") or []) if u]
    if not blocks and not urls:
        raise ValueError(f"Snapshot in {source_desc} contains no digest blocks or URLs.")

    return ParsedDigest(
        title=str(raw_parsed.get("title") or _derive_title("")),
        urls=urls,
        prompt=str(raw_parsed.get("prompt") or ""),
        excluded_note=(
            str(raw_parsed["excluded_note"])
            if raw_parsed.get("excluded_note") is not None
            else None
        ),
        blocks=tuple(blocks),
    )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def clear_stage_checkpoints(checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR) -> None:
    """Remove per-stage checkpoint files from earlier runs when starting a fresh run."""
    if not checkpoints_dir.exists():
        return
    for filename in CHECKPOINT_STAGE_FILES.values():
        target = checkpoints_dir / filename
        try:
            if target.exists():
                target.unlink()
        except OSError:
            pass


def save_stage_checkpoint(
    stage: str,
    *,
    snapshot_path: Path = DEFAULT_SNAPSHOT_FILE,
    checkpoints_dir: Path | None = DEFAULT_CHECKPOINTS_DIR,
    parsed: ParsedDigest | None = None,
    selectable_topics: Iterable[SelectableTopic] | None = None,
    source_label: str = "clipboard",
    notebook_title: str | None = None,
    excluded_note: str | None = None,
    pre_resolved: Iterable[tuple[str, str]] = (),
    pre_dropped: Iterable[tuple[str, str]] = (),
    gnews_note: str = "",
    dashboard_count: int = 0,
) -> Path:
    """Persist a stage checkpoint both to `checkpoints_dir` and `snapshot_path` (`last_run.json`)."""
    norm_stage = CHECKPOINT_STAGE_ALIASES.get(stage, stage)
    if norm_stage not in CHECKPOINT_STAGE_FILES:
        raise ValueError(f"Unknown checkpoint stage: {stage!r}")

    topics_list = list(selectable_topics) if selectable_topics is not None else []
    derived_title = notebook_title or (parsed.title if parsed is not None else _derive_title(""))
    payload: dict[str, Any] = {
        "stage": norm_stage,
        "saved_at": utc_now().isoformat(),
        "source_label": source_label,
        "notebook_title": derived_title,
        "excluded_note": excluded_note if excluded_note is not None else (parsed.excluded_note if parsed is not None else None),
        "pre_resolved": [[orig, target] for orig, target in pre_resolved],
        "pre_dropped": [[orig, reason] for orig, reason in pre_dropped],
        "gnews_note": gnews_note,
        "dashboard_count": int(dashboard_count),
    }
    if topics_list:
        payload["selectable_topics"] = [t.to_dict() for t in topics_list]
    if parsed is not None:
        payload["parsed"] = _serialize_parsed_digest(parsed)

    _atomic_write_json(snapshot_path, payload)
    if checkpoints_dir is not None:
        stage_path = checkpoints_dir / CHECKPOINT_STAGE_FILES[norm_stage]
        _atomic_write_json(stage_path, payload)
        return stage_path
    return snapshot_path


def load_stage_checkpoint(
    *,
    snapshot_path: Path = DEFAULT_SNAPSHOT_FILE,
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
    stage_override: str | None = None,
) -> dict[str, Any]:
    """Load the latest `last_run.json` snapshot or a specific stage file from `checkpoints_dir`."""
    if stage_override:
        norm_stage = CHECKPOINT_STAGE_ALIASES.get(stage_override, stage_override)
        if norm_stage not in CHECKPOINT_STAGE_FILES:
            raise ValueError(f"Unknown checkpoint stage: {stage_override!r}")
        target_path = checkpoints_dir / CHECKPOINT_STAGE_FILES[norm_stage]
    else:
        target_path = snapshot_path

    if not target_path.exists():
        raise FileNotFoundError(f"Saved checkpoint not found: {target_path}")

    payload = json.loads(target_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid checkpoint format in {target_path}")

    stage = CHECKPOINT_STAGE_ALIASES.get(
        str(payload.get("stage") or "reddit_enriched"),
        str(payload.get("stage") or "reddit_enriched"),
    )
    if stage not in CHECKPOINT_STAGE_FILES:
        raise ValueError(f"Unsupported checkpoint stage {stage!r} in {target_path}")

    parsed: ParsedDigest | None = None
    if isinstance(payload.get("parsed"), dict):
        parsed = _deserialize_parsed_digest(payload["parsed"], source_desc=str(target_path))

    topics: list[SelectableTopic] = [
        SelectableTopic.from_dict(item)
        for item in (payload.get("selectable_topics") or [])
        if isinstance(item, dict)
    ]

    if stage in ("grouped", "translated") and not topics:
        raise ValueError(f"Checkpoint '{stage}' in {target_path} has no selectable_topics.")
    if stage in ("selected", "reddit_enriched") and parsed is None:
        raise ValueError(f"Checkpoint '{stage}' in {target_path} is missing parsed digest.")

    pre_resolved: list[tuple[str, str]] = [
        (str(pair[0]), str(pair[1]))
        for pair in (payload.get("pre_resolved") or [])
        if isinstance(pair, (list, tuple)) and len(pair) == 2
    ]
    pre_dropped: list[tuple[str, str]] = [
        (str(pair[0]), str(pair[1]))
        for pair in (payload.get("pre_dropped") or [])
        if isinstance(pair, (list, tuple)) and len(pair) == 2
    ]
    default_title = parsed.title if parsed is not None else _derive_title("")
    return {
        "stage": stage,
        "checkpoint_path": target_path,
        "saved_at": str(payload.get("saved_at") or ""),
        "source_label": str(payload.get("source_label") or "clipboard"),
        "notebook_title": str(payload.get("notebook_title") or default_title),
        "excluded_note": (
            str(payload["excluded_note"]) if payload.get("excluded_note") is not None else None
        ),
        "pre_resolved": pre_resolved,
        "pre_dropped": pre_dropped,
        "gnews_note": str(payload.get("gnews_note") or ""),
        "dashboard_count": int(payload.get("dashboard_count") or 0),
        "parsed": parsed,
        "selectable_topics": topics,
    }


def save_grouped_topics_cache(
    cache_path: Path,
    *,
    source_profile: str,
    selectable_topics: Iterable[SelectableTopic],
    source_label: str = "clipboard",
    notebook_title: str | None = None,
    excluded_note: str | None = None,
    pre_resolved: Iterable[tuple[str, str]] = (),
    pre_dropped: Iterable[tuple[str, str]] = (),
    gnews_note: str = "",
    dashboard_count: int = 0,
    saved_at: dt.datetime | None = None,
) -> Path:
    """Persist grouped `SelectableTopic` objects atomically for cross-profile reuse."""
    topics_list = list(selectable_topics)
    if not topics_list:
        raise ValueError("Cannot save grouped topics cache with empty selectable_topics.")

    ts = saved_at or utc_now()
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=dt.timezone.utc)
    derived_title = notebook_title or _derive_title("")
    payload: dict[str, Any] = {
        "schema_version": 1,
        "source_profile": source_profile,
        "saved_at": ts.isoformat(),
        "source_label": source_label,
        "notebook_title": derived_title,
        "excluded_note": excluded_note,
        "pre_resolved": [[orig, target] for orig, target in pre_resolved],
        "pre_dropped": [[orig, reason] for orig, reason in pre_dropped],
        "gnews_note": gnews_note,
        "dashboard_count": int(dashboard_count),
        "selectable_topics": [t.to_dict() for t in topics_list],
    }
    _atomic_write_json(cache_path, payload)
    return cache_path


def load_fresh_grouped_topics_cache(
    cache_path: Path,
    *,
    max_age_hours: float,
    now_utc: dt.datetime | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Load grouped topics cache if it exists, parses cleanly, and is within `max_age_hours`."""
    if max_age_hours <= 0:
        return None, "disabled"
    if not cache_path.exists():
        return None, "missing"

    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"unreadable ({exc})"
    if not isinstance(payload, dict):
        return None, "invalid JSON format"

    raw_saved_at = str(payload.get("saved_at") or "").strip()
    saved_dt = parse_article_timestamp(raw_saved_at)
    if saved_dt is None:
        return None, "missing or invalid saved_at"

    now = now_utc or utc_now()
    if now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)
    age_hours = max(0.0, (now - saved_dt).total_seconds() / 3600.0)
    if age_hours > max_age_hours:
        return None, f"expired ({age_hours:.1f}h old > {max_age_hours:g}h limit)"

    topics: list[SelectableTopic] = [
        SelectableTopic.from_dict(item)
        for item in (payload.get("selectable_topics") or [])
        if isinstance(item, dict)
    ]
    if not topics:
        return None, "empty"

    pre_resolved: list[tuple[str, str]] = [
        (str(pair[0]), str(pair[1]))
        for pair in (payload.get("pre_resolved") or [])
        if isinstance(pair, (list, tuple)) and len(pair) == 2
    ]
    pre_dropped: list[tuple[str, str]] = [
        (str(pair[0]), str(pair[1]))
        for pair in (payload.get("pre_dropped") or [])
        if isinstance(pair, (list, tuple)) and len(pair) == 2
    ]
    return (
        {
            "cache_path": cache_path,
            "source_profile": str(payload.get("source_profile") or "local"),
            "saved_at": raw_saved_at,
            "age_hours": age_hours,
            "source_label": str(payload.get("source_label") or "cached grouped topics"),
            "notebook_title": str(payload.get("notebook_title") or ""),
            "excluded_note": (
                str(payload["excluded_note"])
                if payload.get("excluded_note") is not None
                else None
            ),
            "pre_resolved": pre_resolved,
            "pre_dropped": pre_dropped,
            "gnews_note": str(payload.get("gnews_note") or ""),
            "dashboard_count": int(payload.get("dashboard_count") or 0),
            "selectable_topics": topics,
        },
        f"fresh ({age_hours:.1f}h old)",
    )


def save_run_snapshot(
    parsed: ParsedDigest,
    *,
    path: Path = DEFAULT_SNAPSHOT_FILE,
    source_label: str = "clipboard",
    notebook_title: str | None = None,
    pre_resolved: Iterable[tuple[str, str]] = (),
    pre_dropped: Iterable[tuple[str, str]] = (),
) -> None:
    """Persist the enriched `ParsedDigest` snapshot atomically so `--continue` can resume publishing."""
    payload = {
        "stage": "reddit_enriched",
        "saved_at": utc_now().isoformat(),
        "source_label": source_label,
        "notebook_title": notebook_title or parsed.title,
        "pre_resolved": [[orig, target] for orig, target in pre_resolved],
        "pre_dropped": [[orig, reason] for orig, reason in pre_dropped],
        "parsed": _serialize_parsed_digest(parsed),
    }
    _atomic_write_json(path, payload)


def load_run_snapshot(
    path: Path = DEFAULT_SNAPSHOT_FILE,
) -> tuple[ParsedDigest, dict[str, object]]:
    """Load the saved run snapshot from disk for `--continue` publishing."""
    if not path.exists():
        raise FileNotFoundError(f"Saved run snapshot not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("parsed"), dict):
        raise ValueError(f"Invalid snapshot format in {path}")

    parsed = _deserialize_parsed_digest(payload["parsed"], source_desc=str(path))

    pre_resolved: list[tuple[str, str]] = [
        (str(pair[0]), str(pair[1]))
        for pair in (payload.get("pre_resolved") or [])
        if isinstance(pair, (list, tuple)) and len(pair) == 2
    ]
    pre_dropped: list[tuple[str, str]] = [
        (str(pair[0]), str(pair[1]))
        for pair in (payload.get("pre_dropped") or [])
        if isinstance(pair, (list, tuple)) and len(pair) == 2
    ]
    meta: dict[str, object] = {
        "stage": str(payload.get("stage") or "reddit_enriched"),
        "saved_at": str(payload.get("saved_at") or ""),
        "source_label": str(payload.get("source_label") or "clipboard"),
        "notebook_title": str(payload.get("notebook_title") or parsed.title),
        "pre_resolved": pre_resolved,
        "pre_dropped": pre_dropped,
    }
    return parsed, meta


def build_reddit_topic_queries(parsed: ParsedDigest) -> list[RedditTopicQuery]:
    """Build Reddit matching queries for every topic block in the parsed digest."""
    queries: list[RedditTopicQuery] = []
    for idx, block in enumerate(parsed.blocks):
        if block.kind != "topic":
            continue
        queries.append(
            RedditTopicQuery(
                block_index=idx,
                label=block.label,
                text=block.text,
                section=block.section,
                categories=infer_topic_categories(block.section, block.text),
            )
        )
    return queries


def attach_reddit_threads_to_topics(
    parsed: ParsedDigest,
    threads_by_block: dict[int, list[RedditThread]],
) -> ParsedDigest:
    """Attach matched Reddit discussion threads to their corresponding digest topic blocks."""
    if not threads_by_block:
        return parsed

    new_blocks: list[DigestBlock] = []
    for idx, block in enumerate(parsed.blocks):
        extras = threads_by_block.get(idx)
        if block.kind == "topic" and extras:
            merged = list(block.reddit_threads)
            seen_ids = {t.thread_id for t in merged}
            for thread in extras:
                if thread.thread_id and thread.thread_id not in seen_ids:
                    seen_ids.add(thread.thread_id)
                    merged.append(thread)
            new_blocks.append(
                DigestBlock(
                    kind="topic",
                    text=block.text,
                    urls=block.urls,
                    section=block.section,
                    reddit_threads=tuple(merged),
                )
            )
        else:
            new_blocks.append(block)

    return ParsedDigest(
        title=parsed.title,
        urls=parsed.urls,
        prompt=parsed.prompt,
        excluded_note=parsed.excluded_note,
        blocks=tuple(new_blocks),
    )


def collect_digest_reddit_threads(parsed: ParsedDigest) -> list[RedditThread]:
    """Collect deduplicated Reddit discussion threads attached across all topic blocks."""
    threads: list[RedditThread] = []
    seen_ids: set[str] = set()
    for block in parsed.blocks:
        for thread in block.reddit_threads:
            if thread.thread_id and thread.thread_id not in seen_ids:
                seen_ids.add(thread.thread_id)
                threads.append(thread)
    return threads


def _select_kept_digest_blocks(
    parsed: ParsedDigest,
    accepted_urls: Iterable[str],
    *,
    accepted_reddit_ids: Iterable[str] | None = None,
    drop_empty_topics: bool = True,
) -> tuple[list[DigestBlock], list[DigestBlock], set[str] | None]:
    """Select surviving digest blocks and prune headings whose topics were all dropped."""
    if not parsed.blocks:
        accepted_reddit_set = set(accepted_reddit_ids) if accepted_reddit_ids is not None else None
        return [], [], accepted_reddit_set

    accepted_set = set(accepted_urls)
    accepted_reddit_set = set(accepted_reddit_ids) if accepted_reddit_ids is not None else None
    kept_blocks: list[DigestBlock] = []
    dropped_topics: list[DigestBlock] = []

    for block in parsed.blocks:
        if block.kind == "topic":
            has_article = any(url in accepted_set for url in block.urls)
            has_reddit = accepted_reddit_set is not None and any(
                rt.thread_id in accepted_reddit_set for rt in block.reddit_threads
            )
            if not drop_empty_topics or has_article or has_reddit:
                kept_blocks.append(block)
            else:
                dropped_topics.append(block)
        else:
            kept_blocks.append(block)

    # Prune section headings that no longer have any surviving topic or body text under them.
    pruned_blocks: list[DigestBlock] = []
    for i, block in enumerate(kept_blocks):
        if block.kind == "heading":
            has_content = False
            for nxt in kept_blocks[i + 1 :]:
                if nxt.kind == "heading":
                    break
                if nxt.kind in ("topic", "text"):
                    has_content = True
                    break
            if not has_content:
                continue
        pruned_blocks.append(block)

    return pruned_blocks, dropped_topics, accepted_reddit_set


def count_kept_topics_and_reddit(
    parsed: ParsedDigest,
    accepted_urls: Iterable[str],
    *,
    accepted_reddit_ids: Iterable[str] | None = None,
    drop_empty_topics: bool = True,
) -> tuple[int, int]:
    """Count surviving topics and topics with attached Reddit threads after source pruning."""
    if not parsed.blocks:
        return (1 if parsed.urls else 0), 0

    pruned_blocks, _dropped, accepted_reddit_set = _select_kept_digest_blocks(
        parsed,
        accepted_urls,
        accepted_reddit_ids=accepted_reddit_ids,
        drop_empty_topics=drop_empty_topics,
    )
    topic_count = 0
    reddit_topic_count = 0
    for block in pruned_blocks:
        if block.kind != "topic":
            continue
        topic_count += 1
        if block.reddit_threads and any(
            accepted_reddit_set is None or rt.thread_id in accepted_reddit_set
            for rt in block.reddit_threads
        ):
            reddit_topic_count += 1
    return topic_count, reddit_topic_count


def resolve_adaptive_audio_length(
    requested_length: str,
    *,
    topic_count: int,
    reddit_topic_count: int,
    max_long_topics: int = DEFAULT_LONG_MAX_TOPICS,
    max_long_reddit_topics: int = DEFAULT_LONG_MAX_REDDIT_TOPICS,
) -> tuple[str, str]:
    """Resolve `'auto'` into `'long'` or `'default'` based on surviving topic and Reddit counts."""
    if requested_length != "auto":
        return requested_length, requested_length

    if topic_count <= max_long_topics and reddit_topic_count <= max_long_reddit_topics:
        return (
            "long",
            f"long (auto: {topic_count} topics <= {max_long_topics}, "
            f"{reddit_topic_count} Reddit <= {max_long_reddit_topics})",
        )
    return (
        "default",
        f"default (auto: {topic_count} topics / {reddit_topic_count} Reddit "
        f"exceeded long cap {max_long_topics}/{max_long_reddit_topics})",
    )


def build_audio_overview_prompt(
    filtered_body: str,
    *,
    topic_count: int,
    reddit_topic_count: int,
    resolved_length: str,
) -> str:
    """Wrap the filtered topic list with a single concise global pacing and Reddit instruction header."""
    body = filtered_body.strip()
    if not body:
        return body

    instructions: list[str] = [
        "Produce a sharp, well-paced daily news briefing podcast covering EVERY distinct topic below without skipping any, grouped cleanly by section.",
    ]
    if resolved_length == "default":
        instructions.append(
            "Keep each story tight, focused, and analytical with crisp transitions—unpack the key facts and contrasting angles concisely without padding or skipping smaller stories."
        )
    else:
        instructions.append(
            "Unpack the key facts, context, and contrasting angles for each story with crisp transitions—stay focused and avoid filler, repetition, or overly drawn-out tangents."
        )
    if reddit_topic_count > 0:
        instructions.append(
            "For topics with attached Reddit discussions, weave the top 1-2 community reactions or debates briefly (20-40 seconds) into that story rather than creating a separate drawn-out segment, and ignore any Reddit comment unrelated to the story."
        )

    header = "\n".join(instructions)
    return f"{header}\n\nTopics to cover:\n\n{body}"


def filter_digest_by_accepted_urls(
    parsed: ParsedDigest,
    accepted_urls: Iterable[str],
    *,
    accepted_reddit_ids: Iterable[str] | None = None,
    drop_empty_topics: bool = True,
) -> tuple[str, list[DigestBlock]]:
    """Drop empty topics and annotate kept topics that have attached Reddit discussions."""
    if not parsed.blocks:
        return parsed.prompt, []

    pruned_blocks, dropped_topics, accepted_reddit_set = _select_kept_digest_blocks(
        parsed,
        accepted_urls,
        accepted_reddit_ids=accepted_reddit_ids,
        drop_empty_topics=drop_empty_topics,
    )

    rendered_chunks: list[str] = []
    for block in pruned_blocks:
        if not block.text:
            continue
        if block.kind == "topic" and block.reddit_threads:
            topic_reddits = [
                rt
                for rt in block.reddit_threads
                if accepted_reddit_set is None or rt.thread_id in accepted_reddit_set
            ]
            if topic_reddits:
                reddit_list = "; ".join(
                    f'r/{r.subreddit}: "{r.title}" ({r.num_comments} comments)'
                    for r in topic_reddits
                )
                rendered_chunks.append(
                    f"{block.text}\n"
                    f"Reddit discussions attached: {reddit_list}."
                )
                continue
        rendered_chunks.append(block.text)

    filtered_prompt = "\n\n".join(rendered_chunks).strip()
    return filtered_prompt, dropped_topics


# Friendly language name aliases accepted by --language in addition to BCP-47 codes.
LANGUAGE_ALIASES: dict[str, str] = {
    "arabic": "ar_001",
    "chinese": "zh_Hans",
    "dutch": "nl",
    "english": "en",
    "french": "fr",
    "german": "de",
    "greek": "el",
    "hebrew": "he",
    "hindi": "hi",
    "indonesian": "id",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "norwegian": "no",
    "persian": "fa",
    "polish": "pl",
    "portuguese": "pt_BR",
    "romanian": "ro",
    "russian": "ru",
    "spanish": "es",
    "swedish": "sv",
    "thai": "th",
    "turkish": "tr",
    "ukrainian": "uk",
    "vietnamese": "vi",
}


def normalize_language(raw_language: str) -> str:
    """Resolve a friendly language name (e.g. 'english') or code (e.g. 'en', 'ru') to a NotebookLM code."""
    cleaned = raw_language.strip()
    if not cleaned:
        raise ValueError("Language cannot be empty.")

    lowered = cleaned.lower()
    if lowered in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[lowered]

    try:
        from notebooklm._app.language import SUPPORTED_LANGUAGES

        for code, native_name in SUPPORTED_LANGUAGES.items():
            if lowered == code.lower() or lowered == native_name.lower():
                return code
    except Exception:
        pass

    return cleaned


def _format_choices() -> dict[str, str]:
    return {
        "deep-dive": "DEEP_DIVE",
        "brief": "BRIEF",
        "critique": "CRITIQUE",
        "debate": "DEBATE",
    }


def _length_choices() -> dict[str, str]:
    return {
        "short": "SHORT",
        "default": "DEFAULT",
        "long": "LONG",
    }


@dataclass
class RoutingResult:
    """Outcome of routing digest URLs through domain_rules.json, SPECIAL handlers, and Gemini."""

    direct_urls: list[str] = field(default_factory=list)
    dl_urls: list[str] = field(default_factory=list)
    unknown_urls: list[str] = field(default_factory=list)
    prefetched_articles: dict[str, DownloadedArticle] = field(default_factory=dict)
    newly_classified_pass: set[str] = field(default_factory=set)
    resolved: list[tuple[str, str]] = field(default_factory=list)
    dropped: list[tuple[str, str]] = field(default_factory=list)
    url_map: dict[str, str | None] = field(default_factory=dict)

    @property
    def active_urls(self) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for url in self.direct_urls + self.dl_urls + self.unknown_urls:
            if url not in seen:
                seen.add(url)
                out.append(url)
        return out


async def route_urls_with_rules(
    urls: list[str],
    *,
    rule_store: DomainRuleStore,
    extra_blocked_domains: Iterable[str] = (),
    resolve_special: bool = True,
    run_classification: bool = True,
    dl_enabled: bool = True,
    transient_block_threshold: int = DEFAULT_TRANSIENT_BLOCK_THRESHOLD,
    downloader: ArticleDownloader | None = None,
    classifier: GeminiDomainClassifier | None = None,
) -> RoutingResult:
    """Route digest URLs via `domain_rules.json`, SPECIAL handlers, and Gemini classification."""
    result = RoutingResult()
    extra_blocked = tuple(d.strip().lower() for d in extra_blocked_domains if d.strip())

    # Step 1: Resolve SPECIAL domains (up to 2 hops) and apply explicit CLI blocks.
    post_special: list[tuple[str, str]] = []  # (orig_url, active_url)
    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=15.0,
        headers={"User-Agent": HTTP_USER_AGENT},
    ) as http_client:
        for orig_url in urls:
            current = orig_url
            dropped_reason: str | None = None

            for _hop in range(2):
                if _host_matches_domain(current, extra_blocked):
                    dropped_reason = "blocked via --block-domain"
                    break

                match = rule_store.lookup(current)
                if match is None:
                    break
                matched_domain, rule = match
                if rule.state == "BLOCK":
                    dropped_reason = f"rule BLOCK ({matched_domain}: {rule.reason or 'blocked'})"
                    break
                if rule.state != "SPECIAL":
                    break

                if not resolve_special:
                    dropped_reason = f"SPECIAL domain skipped (--no-resolve-urls: {matched_domain})"
                    break
                if not rule.function:
                    dropped_reason = f"SPECIAL domain '{matched_domain}' awaits custom handler"
                    print(
                        f"  [SPECIAL pending] '{matched_domain}' needs a handler in app/special_handlers.py "
                        f"(skipping {current})"
                    )
                    break
                handler = SPECIAL_HANDLERS.get(rule.function)
                if handler is None:
                    dropped_reason = (
                        f"SPECIAL handler '{rule.function}' not found in SPECIAL_HANDLERS"
                    )
                    print(f"  [SPECIAL warning] {dropped_reason} (for {matched_domain})")
                    break
                try:
                    handler_out = await handler(current, http_client)
                except Exception as exc:
                    dropped_reason = f"SPECIAL handler '{rule.function}' failed ({type(exc).__name__}: {exc})"
                    break
                if not handler_out.resolved_urls:
                    dropped_reason = handler_out.note or f"SPECIAL handler '{rule.function}' returned no URL"
                    break
                next_url = handler_out.resolved_urls[0]
                result.resolved.append((current, next_url))
                current = next_url

            if dropped_reason is not None:
                result.dropped.append((orig_url, dropped_reason))
                result.url_map[orig_url] = None
            else:
                post_special.append((orig_url, current))

    # Step 2: Classify UNKNOWN domains once per domain (Playwright + Gemini) when enabled.
    unknown_by_domain: dict[str, list[tuple[str, str]]] = {}
    known_entries: list[tuple[str, str, str]] = []  # (orig_url, current_url, state)

    for orig_url, current in post_special:
        if _host_matches_domain(current, extra_blocked):
            result.dropped.append((orig_url, "blocked via --block-domain"))
            result.url_map[orig_url] = None
            continue
        match = rule_store.lookup(current)
        if match is None:
            dom = canonical_rule_domain(current)
            unknown_by_domain.setdefault(dom, []).append((orig_url, current))
        else:
            _, rule = match
            if rule.state == "BLOCK":
                result.dropped.append((orig_url, f"rule BLOCK ({rule.reason or 'blocked'})"))
                result.url_map[orig_url] = None
            elif rule.state == "SPECIAL":
                result.dropped.append((orig_url, "SPECIAL domain unresolved"))
                result.url_map[orig_url] = None
            else:
                known_entries.append((orig_url, current, rule.state))

    if unknown_by_domain:
        if run_classification and downloader is not None and classifier is not None:
            print(
                f"\nClassifying {len(unknown_by_domain)} unknown domain(s) via Playwright + Gemini..."
            )
            store_dirty = False
            for dom, pairs in unknown_by_domain.items():
                sample_orig, sample_url = pairs[0]
                print(f"  [classify] Downloading {dom} ({sample_url})...")
                article = await downloader.download_article(
                    sample_url, capture_for_classification=True
                )
                try:
                    verdict = await classifier.classify(article, notebooklm_failed_direct=False)
                except Exception as exc:
                    print(
                        f"  [classify warning] Gemini classification failed for {dom}: {exc}. "
                        "Sending directly to NotebookLM without saving rule."
                    )
                    for orig_u, cur_u in pairs:
                        result.url_map[orig_u] = cur_u
                        if cur_u not in result.direct_urls:
                            result.direct_urls.append(cur_u)
                    continue

                print(
                    f"  [classify] {dom} -> {verdict.state} "
                    f"(confidence={verdict.confidence}): {verdict.reason}"
                )

                if verdict.state == "TRANSIENT_ERROR":
                    t_count, auto_blocked = rule_store.record_transient_failure(
                        dom,
                        reason=verdict.reason,
                        sample_url=sample_url,
                        threshold=transient_block_threshold,
                    )
                    store_dirty = True
                    if auto_blocked:
                        print(
                            f"  [domain-db] AUTO-BLOCKED {dom} after {t_count}/{transient_block_threshold} "
                            "consecutive download/transient failures"
                        )
                    else:
                        print(
                            f"  [domain-db] Transient failure streak for {dom}: "
                            f"{t_count}/{transient_block_threshold}"
                        )
                    for orig_u, _ in pairs:
                        result.dropped.append((orig_u, f"transient error: {verdict.reason}"))
                        result.url_map[orig_u] = None
                    continue

                if verdict.state == "BLOCK":
                    rule_store.set_rule(
                        dom,
                        "BLOCK",
                        reason=verdict.reason,
                        sample_url=sample_url,
                    )
                    store_dirty = True
                    for orig_u, _ in pairs:
                        result.dropped.append((orig_u, f"classified BLOCK: {verdict.reason}"))
                        result.url_map[orig_u] = None
                    continue

                if verdict.state == "SPECIAL":
                    special_info = {
                        "summary": verdict.special_summary,
                        "pattern": verdict.special_pattern,
                        "outbound_urls": verdict.special_outbound_urls,
                        "recommended_action": verdict.special_recommended_action,
                    }
                    rule_store.set_rule(
                        dom,
                        "SPECIAL",
                        function=None,
                        reason=verdict.reason,
                        sample_url=sample_url,
                        special_info=special_info,
                    )
                    store_dirty = True
                    print(format_special_source_alert(dom, sample_url, verdict))
                    for orig_u, _ in pairs:
                        result.dropped.append((orig_u, f"classified SPECIAL (needs handler): {verdict.reason}"))
                        result.url_map[orig_u] = None
                    continue

                if verdict.state == "DL":
                    rule_store.set_rule(
                        dom,
                        "DL",
                        reason=verdict.reason,
                        sample_url=sample_url,
                    )
                    store_dirty = True
                    if article.ok:
                        result.prefetched_articles[sample_url] = article
                    for orig_u, cur_u in pairs:
                        if dl_enabled:
                            result.url_map[orig_u] = cur_u
                            if cur_u not in result.dl_urls:
                                result.dl_urls.append(cur_u)
                        else:
                            result.dropped.append((orig_u, "rule DL skipped (--no-dl-fallback)"))
                            result.url_map[orig_u] = None
                    continue

                # verdict.state == "PASS"
                rule_store.set_rule(
                    dom,
                    "PASS",
                    reason=verdict.reason,
                    sample_url=sample_url,
                )
                store_dirty = True
                if article.ok:
                    result.prefetched_articles[sample_url] = article
                for orig_u, cur_u in pairs:
                    result.url_map[orig_u] = cur_u
                    result.newly_classified_pass.add(cur_u)
                    if cur_u not in result.direct_urls:
                        result.direct_urls.append(cur_u)

            if store_dirty:
                rule_store.save()
        else:
            for _, pairs in unknown_by_domain.items():
                for orig_u, cur_u in pairs:
                    result.url_map[orig_u] = cur_u
                    if cur_u not in result.unknown_urls:
                        result.unknown_urls.append(cur_u)

    # Step 3: Populate direct_urls and dl_urls from already-known domains.
    for orig_u, cur_u, state in known_entries:
        if state == "DL":
            if dl_enabled:
                result.url_map[orig_u] = cur_u
                if cur_u not in result.dl_urls:
                    result.dl_urls.append(cur_u)
            else:
                result.dropped.append((orig_u, "rule DL skipped (--no-dl-fallback)"))
                result.url_map[orig_u] = None
        else:
            result.url_map[orig_u] = cur_u
            if cur_u not in result.direct_urls:
                result.direct_urls.append(cur_u)

    return result


class RunStatusReporter:
    """Thread-safe atomic JSON status writer for the localhost dashboard server."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._state: dict[str, Any] = {
            "stage": "starting",
            "stage_label": "Starting",
            "detail": "",
            "mode": "normal",
            "notebook_title": "",
            "notebook_url": "",
            "public_url": "",
            "local_url": "",
            "link_delay_seconds": 0.0,
            "selection_link_sent": None,
            "selection_link_info": "",
            "topics": [],
            "chosen_topic_ids": [],
            "source_summary": "",
            "audio_status": "",
            "whatsapp_status": "",
            "error": "",
            "updated_at": utc_now().isoformat(),
        }
        self._write()

    def _write(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp_path.write_text(
                json.dumps(self._state, ensure_ascii=False),
                encoding="utf-8",
            )
            tmp_path.replace(self.path)
        except Exception:
            pass

    def update(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            self._state[key] = value
        self._state["updated_at"] = utc_now().isoformat()
        self._write()


async def _run_notebooklm_login(profile: str | None) -> bool:
    """Launch interactive `notebooklm login` (and create the profile first if named)."""
    py_path = Path(sys.executable)
    candidates = [
        py_path.with_name("notebooklm.exe"),
        py_path.with_name("notebooklm"),
    ]
    cli = next((p for p in candidates if p.exists()), None)
    if cli is None:
        which_cli = shutil.which("notebooklm")
        if not which_cli:
            print("[notebooklm] Could not locate `notebooklm` CLI executable.", file=sys.stderr)
            return False
        cli = Path(which_cli)

    try:
        no_win = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        if profile:
            await asyncio.to_thread(
                subprocess.run,
                [str(cli), "profile", "create", profile],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                creationflags=no_win,
            )
            login_cmd = [str(cli), "-p", profile, "login"]
        else:
            login_cmd = [str(cli), "login"]
        has_tty = has_interactive_stdin()
        login_flags = (
            subprocess.CREATE_NEW_CONSOLE if (sys.platform == "win32" and not has_tty) else 0
        )
        proc = await asyncio.to_thread(
            subprocess.run,
            login_cmd,
            check=False,
            creationflags=login_flags,
        )
        return proc.returncode == 0
    except Exception as exc:
        print(f"[notebooklm] Failed to launch automatic login: {exc}", file=sys.stderr)
        return False


async def _run_notebooklm_once(
    parsed: ParsedDigest,
    *,
    routing: RoutingResult,
    rule_store: DomainRuleStore,
    reclassify_threshold: int,
    downloader: ArticleDownloader | None,
    classifier: GeminiDomainClassifier | None,
    run_classification: bool,
    dl_enabled: bool,
    title: str | None,
    notebook_id: str | None,
    profile: str | None,
    audio_format_name: str,
    audio_length_name: str,
    language: str | None,
    wait_for_audio: bool,
    download: bool,
    output_path: str | None,
    source_timeout: float,
    audio_timeout: float,
    notify_config: NotificationConfig | None = None,
    notify_recipient: str | None = None,
    notify_message: str | None = None,
    windows_notify: bool = False,
    drop_empty_topics: bool = True,
    max_long_topics: int = DEFAULT_LONG_MAX_TOPICS,
    max_long_reddit_topics: int = DEFAULT_LONG_MAX_REDDIT_TOPICS,
    status_reporter: RunStatusReporter | None = None,
) -> None:
    from notebooklm import (
        AudioFormat,
        AudioLength,
        NotebookLMClient,
        NotebookLMError,
        Source,
        SourceProcessingError,
    )

    audio_format = getattr(AudioFormat, _format_choices()[audio_format_name])
    notebook_title = title or parsed.title

    logging.getLogger("notebooklm._sources").setLevel(logging.ERROR)

    direct_urls = list(dict.fromkeys(routing.direct_urls + routing.unknown_urls))
    dl_urls = list(dict.fromkeys(routing.dl_urls))
    reddit_threads = collect_digest_reddit_threads(parsed)

    try:
        async with NotebookLMClient.from_storage(profile=profile) as client:
            if notebook_id:
                target_notebook_id = notebook_id
                print(f"Using existing notebook: {target_notebook_id}")
            else:
                nb = await client.notebooks.create(notebook_title)
                target_notebook_id = nb.id
                print(f"Created notebook: {notebook_title} (id={target_notebook_id})")

            notebook_url = f"https://notebooklm.google.com/notebook/{target_notebook_id}"
            if status_reporter is not None:
                status_reporter.update(
                    stage="publishing_notebooklm",
                    stage_label="Uploading Sources",
                    detail="Uploading news articles and Reddit discussions to NotebookLM...",
                    notebook_title=notebook_title,
                    notebook_url=notebook_url,
                )

            ready_sources: list[Source] = []
            passed_urls: list[str] = []
            accepted_reddit_ids: list[str] = []
            direct_failed_urls: list[tuple[str, str]] = []
            promoted_dl_urls: list[str] = []

            # ---------------- Phase A: Direct URLs (PASS / unclassified) ----------------
            if direct_urls:
                queued_pairs: list[tuple[str, Source]] = []
                add_failures: list[tuple[str, str]] = []

                print(f"\nQueueing {len(direct_urls)} direct URL source(s) in a single batch...")
                try:
                    queued_sources = await client.sources.add_urls_async(
                        target_notebook_id, direct_urls
                    )
                    print(f"Queued {len(queued_sources)}/{len(direct_urls)} URL(s) via batch RPC.")
                    if len(queued_sources) == len(direct_urls):
                        queued_pairs = list(zip(direct_urls, queued_sources))
                    else:
                        queued_pairs = [(src.url or "", src) for src in queued_sources]
                except NotebookLMError as batch_exc:
                    print(
                        f"Batch URL queue failed ({batch_exc}); falling back to concurrent add_url..."
                    )
                    semaphore = asyncio.Semaphore(8)

                    async def _add_one(url: str) -> tuple[str, Source | None, str | None]:
                        async with semaphore:
                            try:
                                src = await client.sources.add_url(
                                    target_notebook_id, url, wait=False
                                )
                                return (url, src, None)
                            except NotebookLMError as exc:
                                short_err = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
                                print(f"  Skipped: {url} ({short_err})")
                                return (url, None, short_err)

                    fallback_results = await asyncio.gather(*(_add_one(u) for u in direct_urls))
                    for url, src, err in fallback_results:
                        if src is not None:
                            queued_pairs.append((url, src))
                        else:
                            add_failures.append((url, err or "failed to add source"))

                failed_stubs: list[tuple[str, str, str, object]] = []
                direct_failed_urls.extend(add_failures)

                if queued_pairs:
                    print(
                        f"Waiting for {len(queued_pairs)} direct URL source(s) to finish processing "
                        f"(timeout={int(source_timeout)}s)..."
                    )
                    wait_results = await client.sources.wait_all_until_ready(
                        target_notebook_id,
                        [src.id for _, src in queued_pairs],
                        timeout=source_timeout,
                    )

                    for (orig_url, queued), res in zip(queued_pairs, wait_results):
                        url_for_tracking = orig_url or queued.url or ""
                        url_label = url_for_tracking or queued.title or queued.id
                        if isinstance(res, Source):
                            ready_sources.append(res)
                            if url_for_tracking:
                                passed_urls.append(url_for_tracking)
                            print(f"  Ready  : {res.title or url_label}")
                        else:
                            short_err = str(res).splitlines()[0] if str(res) else type(res).__name__
                            failed_stubs.append((queued.id, url_label, short_err, res))
                            if url_for_tracking:
                                direct_failed_urls.append((url_for_tracking, short_err))
                            print(f"  Failed : {url_label} ({short_err})")

                    errored_ids = [
                        src_id
                        for src_id, _, _, res in failed_stubs
                        if isinstance(res, SourceProcessingError)
                    ]
                    if errored_ids:
                        try:
                            await client.sources.delete_many(target_notebook_id, errored_ids)
                        except NotebookLMError:
                            pass

                # Promote newly-classified PASS URLs that NotebookLM's crawler rejected directly to DL!
                still_failed_for_stats: list[tuple[str, str]] = []
                for fail_url, fail_err in direct_failed_urls:
                    if fail_url in routing.newly_classified_pass and dl_enabled:
                        dom = canonical_rule_domain(fail_url)
                        rule_store.set_rule(
                            dom,
                            "DL",
                            reason=(
                                "Full article readable in browser, but NotebookLM direct URL "
                                f"import failed ({fail_err})"
                            ),
                            sample_url=fail_url,
                        )
                        rule_store.save()
                        print(
                            f"  [domain-db] Promoted {dom} from PASS -> DL (uploading downloaded PDF instead)"
                        )
                        if fail_url not in dl_urls and fail_url not in promoted_dl_urls:
                            promoted_dl_urls.append(fail_url)
                    else:
                        still_failed_for_stats.append((fail_url, fail_err))

                # Update PASS/DL health stats & trigger automatic re-classification on degraded PASS domains.
                job_summary = rule_store.record_outcomes(
                    passed_urls=passed_urls,
                    failed_urls=still_failed_for_stats,
                    reclassify_threshold=reclassify_threshold,
                )
                rule_store.save()
                if job_summary.reset_domains:
                    print(
                        f"  [domain-db] Reset failure streak on pass: {', '.join(job_summary.reset_domains)}"
                    )
                for dom, count in job_summary.incremented:
                    print(f"  [domain-db] Failure streak: {dom} ({count}/{reclassify_threshold})")

                if (
                    job_summary.needs_reclassify
                    and run_classification
                    and downloader is not None
                    and classifier is not None
                ):
                    reclassify_domains = {dom for dom, _ in job_summary.needs_reclassify}
                    failed_by_domain: dict[str, list[str]] = {}
                    for fail_url, _ in still_failed_for_stats:
                        hit = rule_store.lookup(fail_url)
                        rule_key = hit[0] if hit else canonical_rule_domain(fail_url)
                        if rule_key in reclassify_domains:
                            failed_by_domain.setdefault(rule_key, []).append(fail_url)

                    print(
                        f"\nRe-classifying {len(failed_by_domain)} failed PASS domain(s) "
                        "via Playwright + Gemini..."
                    )
                    for rule_key, domain_failed_urls in failed_by_domain.items():
                        sample_fail_url = domain_failed_urls[0]
                        print(f"  [reclassify] Downloading {rule_key} ({sample_fail_url})...")
                        art = await downloader.download_article(
                            sample_fail_url, capture_for_classification=True
                        )
                        try:
                            verdict = await classifier.classify(art, notebooklm_failed_direct=True)
                        except Exception as exc:
                            print(f"  [reclassify warning] Gemini failed for {rule_key}: {exc}")
                            continue

                        target_state = "DL" if verdict.state == "PASS" else verdict.state
                        print(
                            f"  [reclassify] {rule_key} -> {target_state} "
                            f"(confidence={verdict.confidence}): {verdict.reason}"
                        )
                        if target_state == "TRANSIENT_ERROR":
                            continue
                        if target_state == "BLOCK":
                            rule_store.set_rule(
                                rule_key, "BLOCK", reason=verdict.reason, sample_url=sample_fail_url
                            )
                            rule_store.save()
                        elif target_state == "SPECIAL":
                            rule_store.set_rule(
                                rule_key,
                                "SPECIAL",
                                function=None,
                                reason=verdict.reason,
                                sample_url=sample_fail_url,
                                special_info={
                                    "summary": verdict.special_summary,
                                    "pattern": verdict.special_pattern,
                                    "outbound_urls": verdict.special_outbound_urls,
                                    "recommended_action": verdict.special_recommended_action,
                                },
                            )
                            rule_store.save()
                            print(format_special_source_alert(rule_key, sample_fail_url, verdict))
                        elif target_state == "DL":
                            rule_store.set_rule(
                                rule_key, "DL", reason=verdict.reason, sample_url=sample_fail_url
                            )
                            rule_store.save()
                            if dl_enabled:
                                if art.ok:
                                    routing.prefetched_articles[sample_fail_url] = art
                                for u in domain_failed_urls:
                                    if u not in dl_urls and u not in promoted_dl_urls:
                                        promoted_dl_urls.append(u)

            # ---------------- Phase B: Download & Upload PDFs (DL + promoted) ----------------
            all_dl_urls = list(dict.fromkeys(dl_urls + promoted_dl_urls))
            if all_dl_urls and dl_enabled:
                if downloader is None:
                    print(
                        "Warning: Playwright downloader unavailable; skipping DL PDF sources.",
                        file=sys.stderr,
                    )
                else:
                    print(f"\nPreparing {len(all_dl_urls)} PDF source(s) via Playwright...")
                    downloaded_articles: list[DownloadedArticle] = []
                    dl_failures: list[tuple[str, str]] = []

                    for idx, url in enumerate(all_dl_urls, start=1):
                        cached = routing.prefetched_articles.get(url)
                        if cached is not None and cached.ok:
                            print(f"  [{idx}/{len(all_dl_urls)}] Reusing downloaded PDF: {cached.title}")
                            downloaded_articles.append(cached)
                            continue
                        print(f"  [{idx}/{len(all_dl_urls)}] Downloading PDF: {url}")
                        art = await downloader.download_article(
                            url, capture_for_classification=False
                        )
                        if art.ok:
                            print(
                                f"    Rendered {art.word_count} words "
                                f"({art.scroll_steps} scroll steps, stop={art.scroll_stop_reason})"
                            )
                            downloaded_articles.append(art)
                        else:
                            print(f"    Download failed: {art.error}")
                            dl_failures.append((url, art.error or "download failed"))

                    if downloaded_articles:
                        print(f"Uploading {len(downloaded_articles)} PDF(s) to NotebookLM...")
                        upload_sem = asyncio.Semaphore(4)

                        async def _upload_pdf(
                            art: DownloadedArticle,
                        ) -> tuple[DownloadedArticle, Source | None, str | None]:
                            async with upload_sem:
                                try:
                                    assert art.pdf_path is not None
                                    src = await client.sources.add_file(
                                        target_notebook_id,
                                        art.pdf_path,
                                        title=art.title[:200],
                                        wait=False,
                                    )
                                    return (art, src, None)
                                except NotebookLMError as exc:
                                    short_err = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
                                    return (art, None, short_err)

                        upload_results = await asyncio.gather(
                            *(_upload_pdf(a) for a in downloaded_articles)
                        )
                        uploaded_pairs: list[tuple[DownloadedArticle, Source]] = []
                        for art, src, err in upload_results:
                            if src is not None:
                                uploaded_pairs.append((art, src))
                            else:
                                print(f"  Upload failed: {art.url} ({err})")
                                dl_failures.append((art.url, err or "PDF upload failed"))

                        if uploaded_pairs:
                            print(
                                f"Waiting for {len(uploaded_pairs)} uploaded PDF source(s) "
                                f"(timeout={int(source_timeout)}s)..."
                            )
                            pdf_wait_results = await client.sources.wait_all_until_ready(
                                target_notebook_id,
                                [src.id for _, src in uploaded_pairs],
                                timeout=source_timeout,
                            )
                            pdf_passed: list[str] = []
                            pdf_errored_ids: list[str] = []
                            for (art, queued_src), res in zip(uploaded_pairs, pdf_wait_results):
                                if isinstance(res, Source):
                                    ready_sources.append(res)
                                    passed_urls.append(art.url)
                                    pdf_passed.append(art.url)
                                    print(f"  Ready (PDF): {res.title or art.title}")
                                else:
                                    short_err = str(res).splitlines()[0] if str(res) else type(res).__name__
                                    dl_failures.append((art.url, short_err))
                                    if isinstance(res, SourceProcessingError):
                                        pdf_errored_ids.append(queued_src.id)
                                    print(f"  Failed (PDF): {art.url} ({short_err})")

                            if pdf_errored_ids:
                                try:
                                    await client.sources.delete_many(
                                        target_notebook_id, pdf_errored_ids
                                    )
                                except NotebookLMError:
                                    pass

                            rule_store.record_outcomes(
                                passed_urls=pdf_passed,
                                failed_urls=dl_failures,
                                reclassify_threshold=reclassify_threshold,
                            )
                            rule_store.save()
                    elif dl_failures:
                        rule_store.record_outcomes(
                            passed_urls=[],
                            failed_urls=dl_failures,
                            reclassify_threshold=reclassify_threshold,
                        )
                        rule_store.save()

            # ---------------- Phase C: Unified Reddit Discussions via add_text ----------------
            if reddit_threads:
                reddit_title, reddit_content = render_combined_reddit_source(
                    reddit_threads,
                    digest_title=notebook_title,
                )
                print(
                    f"\nUploading unified Reddit discussions source "
                    f"({len(reddit_threads)} thread(s), {len(reddit_content):,} chars)..."
                )
                queued_reddit_src: Source | None = None
                try:
                    queued_reddit_src = await client.sources.add_text(
                        target_notebook_id,
                        title=reddit_title,
                        content=reddit_content,
                        wait=False,
                    )
                except NotebookLMError as exc:
                    short_err = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
                    print(f"  Reddit upload failed: {reddit_title} ({short_err})")

                if queued_reddit_src is not None:
                    print(
                        f"Waiting for unified Reddit discussion source "
                        f"(timeout={int(source_timeout)}s)..."
                    )
                    reddit_wait = await client.sources.wait_all_until_ready(
                        target_notebook_id,
                        [queued_reddit_src.id],
                        timeout=source_timeout,
                    )
                    res = reddit_wait[0]
                    if isinstance(res, Source):
                        ready_sources.append(res)
                        accepted_reddit_ids.extend(
                            t.thread_id for t in reddit_threads if t.thread_id
                        )
                        print(f"  Ready (Reddit): {res.title or reddit_title}")
                    else:
                        short_err = str(res).splitlines()[0] if str(res) else type(res).__name__
                        if isinstance(res, SourceProcessingError):
                            try:
                                await client.sources.delete_many(
                                    target_notebook_id, [queued_reddit_src.id]
                                )
                            except NotebookLMError:
                                pass
                        print(f"  Failed (Reddit): {reddit_title} ({short_err})")

            if not ready_sources:
                print(
                    "Error: No sources (URLs, PDFs, or Reddit threads) became ready in NotebookLM.",
                    file=sys.stderr,
                )
                raise SystemExit(1)

            total_attempted = len(direct_urls) + len(all_dl_urls) + (1 if reddit_threads else 0)
            source_summary = f"{len(ready_sources)}/{total_attempted} sources ready"
            print(f"\nTotal sources ready: {len(ready_sources)}/{total_attempted}")
            if status_reporter is not None:
                status_reporter.update(source_summary=source_summary)

            filtered_body, dropped_topics = filter_digest_by_accepted_urls(
                parsed,
                passed_urls,
                accepted_reddit_ids=accepted_reddit_ids,
                drop_empty_topics=drop_empty_topics,
            )
            if dropped_topics:
                print(
                    f"\nDropped {len(dropped_topics)} topic(s) with no accepted NotebookLM sources:"
                )
                for topic in dropped_topics:
                    print(f"  - {topic.label}")

            kept_topic_count, kept_reddit_count = count_kept_topics_and_reddit(
                parsed,
                passed_urls,
                accepted_reddit_ids=accepted_reddit_ids,
                drop_empty_topics=drop_empty_topics,
            )
            resolved_length_name, length_display = resolve_adaptive_audio_length(
                audio_length_name,
                topic_count=kept_topic_count,
                reddit_topic_count=kept_reddit_count,
                max_long_topics=max_long_topics,
                max_long_reddit_topics=max_long_reddit_topics,
            )
            audio_length = getattr(AudioLength, _length_choices()[resolved_length_name])
            audio_prompt = build_audio_overview_prompt(
                filtered_body,
                topic_count=kept_topic_count,
                reddit_topic_count=kept_reddit_count,
                resolved_length=resolved_length_name,
            )

            if language is not None:
                effective_language = normalize_language(language)
                language_display = effective_language
            else:
                account_language = await client.settings.get_output_language()
                if account_language:
                    effective_language = account_language
                    language_display = f"{effective_language} (account default)"
                else:
                    effective_language = None
                    language_display = "NotebookLM default"

            print(
                f"\nStarting Audio Overview generation "
                f"(format={audio_format_name}, length={length_display}, language={language_display})..."
            )
            status = await client.artifacts.generate_audio(
                target_notebook_id,
                source_ids=[src.id for src in ready_sources],
                language=effective_language,
                instructions=audio_prompt,
                audio_format=audio_format,
                audio_length=audio_length,
            )
            notebook_url = f"https://notebooklm.google.com/notebook/{target_notebook_id}"
            print(f"Audio Overview task started: task_id={status.task_id}, status={status.status}")
            print(f"Open in browser: {notebook_url}")
            if status_reporter is not None:
                status_reporter.update(
                    stage="generating_audio",
                    stage_label="Generating Audio",
                    detail="NotebookLM is generating the Audio Overview...",
                    notebook_url=notebook_url,
                    audio_status=str(status.status),
                )

            if not wait_for_audio:
                if notify_config is not None:
                    ok, info = await send_whatsapp_notification(
                        notify_config,
                        target_recipient=notify_recipient,
                        message_override=notify_message,
                        title=notebook_title,
                        url=notebook_url,
                    )
                    prefix = "[whatsapp]" if ok else "[whatsapp warning]"
                    print(f"{prefix} {info}")
                    if status_reporter is not None:
                        status_reporter.update(whatsapp_status=info)
                elif windows_notify:
                    ok, info = await send_windows_notification(
                        "NotebookLM Audio Overview Started",
                        f"{notebook_title} generation started in NotebookLM.",
                    )
                    prefix = "[windows-notify]" if ok else "[windows-notify warning]"
                    print(f"{prefix} {info}")
                    if status_reporter is not None:
                        status_reporter.update(whatsapp_status=info)
                print("Generation is running in NotebookLM — you can listen to it at the link above once ready.")
                if status_reporter is not None:
                    status_reporter.update(
                        stage="completed",
                        stage_label="Started (--no-wait)",
                        detail="Audio Overview generation started in NotebookLM.",
                    )
                return

            print(f"\nWaiting for Audio Overview to complete (timeout={int(audio_timeout)}s)...")

            def _on_audio_status(s: Any) -> None:
                print(f"  Status update: {s.status}")
                if status_reporter is not None:
                    status_reporter.update(audio_status=str(s.status))

            final_status = await client.artifacts.wait_for_completion(
                target_notebook_id,
                status.task_id,
                timeout=audio_timeout,
                on_status_change=_on_audio_status,
            )

            if final_status.is_failed:
                err_msg = f"Audio Overview generation failed: {final_status.error or final_status.status}"
                print(err_msg, file=sys.stderr)
                if status_reporter is not None:
                    status_reporter.update(
                        stage="failed",
                        stage_label="Audio Failed",
                        audio_status=str(final_status.status),
                        error=err_msg,
                    )
                raise SystemExit(1)

            print(f"Audio Overview completed! (status={final_status.status})")
            if status_reporter is not None:
                notify_detail = (
                    "Audio Overview is ready; sending WhatsApp notification..."
                    if notify_config is not None
                    else "Audio Overview is ready; sending Windows notification..."
                    if windows_notify
                    else "Audio Overview finished generating."
                )
                status_reporter.update(
                    stage="notifying_done",
                    stage_label="Sending Notification" if (notify_config is not None or windows_notify) else "Finishing",
                    detail=notify_detail,
                    audio_status=str(final_status.status),
                )

            if notify_config is not None:
                ok, info = await send_whatsapp_notification(
                    notify_config,
                    target_recipient=notify_recipient,
                    message_override=notify_message,
                    title=notebook_title,
                    url=notebook_url,
                )
                prefix = "[whatsapp]" if ok else "[whatsapp warning]"
                print(f"{prefix} {info}")
                if status_reporter is not None:
                    status_reporter.update(whatsapp_status=info)
            elif windows_notify:
                ok, info = await send_windows_notification(
                    "NotebookLM Podcast Ready",
                    f"{notebook_title} is ready to listen in NotebookLM.",
                )
                prefix = "[windows-notify]" if ok else "[windows-notify warning]"
                print(f"{prefix} {info}")
                if status_reporter is not None:
                    status_reporter.update(whatsapp_status=info)

            if download:
                target_file = output_path or f"{_slugify_filename(notebook_title)}.m4a"
                saved_path = await client.artifacts.download_audio(
                    target_notebook_id,
                    target_file,
                    artifact_id=final_status.task_id,
                )
                print(f"Saved podcast audio to: {Path(saved_path).resolve()}")

            if status_reporter is not None:
                status_reporter.update(
                    stage="completed",
                    stage_label="Completed",
                    detail="Audio Overview finished generating and notifications completed.",
                )
    except Exception:
        raise


async def run_notebooklm(
    parsed: ParsedDigest,
    *,
    routing: RoutingResult,
    rule_store: DomainRuleStore,
    reclassify_threshold: int,
    downloader: ArticleDownloader | None,
    classifier: GeminiDomainClassifier | None,
    run_classification: bool,
    dl_enabled: bool,
    title: str | None,
    notebook_id: str | None,
    profile: str | None,
    audio_format_name: str,
    audio_length_name: str,
    language: str | None,
    wait_for_audio: bool,
    download: bool,
    output_path: str | None,
    source_timeout: float,
    audio_timeout: float,
    notify_config: NotificationConfig | None = None,
    notify_recipient: str | None = None,
    notify_message: str | None = None,
    windows_notify: bool = False,
    drop_empty_topics: bool = True,
    max_long_topics: int = DEFAULT_LONG_MAX_TOPICS,
    max_long_reddit_topics: int = DEFAULT_LONG_MAX_REDDIT_TOPICS,
    auto_login: bool = True,
    login_fn: Callable[[str | None], Awaitable[bool]] | None = None,
    status_reporter: RunStatusReporter | None = None,
) -> None:
    """Publish sources & trigger Audio Overview, auto-launching `notebooklm login` once if auth fails."""
    from notebooklm import AuthError

    for auth_attempt in range(2):
        try:
            await _run_notebooklm_once(
                parsed,
                routing=routing,
                rule_store=rule_store,
                reclassify_threshold=reclassify_threshold,
                downloader=downloader,
                classifier=classifier,
                run_classification=run_classification,
                dl_enabled=dl_enabled,
                title=title,
                notebook_id=notebook_id,
                profile=profile,
                audio_format_name=audio_format_name,
                audio_length_name=audio_length_name,
                language=language,
                wait_for_audio=wait_for_audio,
                download=download,
                output_path=output_path,
                source_timeout=source_timeout,
                audio_timeout=audio_timeout,
                notify_config=notify_config,
                notify_recipient=notify_recipient,
                notify_message=notify_message,
                windows_notify=windows_notify,
                drop_empty_topics=drop_empty_topics,
                max_long_topics=max_long_topics,
                max_long_reddit_topics=max_long_reddit_topics,
                status_reporter=status_reporter,
            )
            return
        except (FileNotFoundError, AuthError) as exc:
            if auto_login and auth_attempt == 0:
                prof_label = f"profile '{profile}'" if profile else "the default profile"
                print(
                    f"\n[notebooklm] Authentication for {prof_label} is missing or expired.\n"
                    "[notebooklm] Launching login browser so you can sign in and resume automatically..."
                )
                logged_in = await (login_fn or _run_notebooklm_login)(profile)
                if logged_in:
                    print("[notebooklm] Login completed; retrying NotebookLM upload...")
                    continue
            print(
                "NotebookLM authentication not found or expired.\n"
                "Run `login.bat` (or `notebooklm login`), then run `continue.bat` to resume from the saved snapshot.",
                file=sys.stderr,
            )
            raise SystemExit(1) from exc


def _print_rules_status(store: DomainRuleStore, reclassify_threshold: int) -> None:
    print(f"Domain rules database : {store.path}")
    print(f"PASS re-classify after: {reclassify_threshold} consecutive failures")
    if not store.domains:
        print("No domains stored yet.")
        return

    grouped: dict[str, list[str]] = {"PASS": [], "DL": [], "BLOCK": [], "SPECIAL": []}
    for dom in sorted(store.domains.keys()):
        grouped.setdefault(store.domains[dom].state, []).append(dom)

    for state in ("PASS", "DL", "SPECIAL", "BLOCK"):
        items = grouped.get(state, [])
        if not items:
            continue
        print(f"\n[{state}] ({len(items)})")
        for dom in items:
            rule = store.domains[dom]
            extra = ""
            if state == "SPECIAL":
                extra = f" function={rule.function or '(PENDING HANDLER)'}"
            elif rule.consecutive_failures:
                extra = f" streak={rule.consecutive_failures}/{reclassify_threshold}"
            reason_snippet = f" — {rule.reason}" if rule.reason else ""
            print(
                f"  {dom:<30} ok={rule.total_successes:<3} fail={rule.total_failures:<3}"
                f"{extra}{reason_snippet}"
            )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read a news digest from the clipboard (or a file), add all URLs as "
            "NotebookLM sources, and generate an Audio Overview using the digest text as prompt."
        )
    )
    parser.add_argument(
        "--user-profile",
        choices=sorted(USER_PROFILES.keys()),
        default=DEFAULT_USER_PROFILE,
        help=(
            f"Profile preset (built-in: 'local' or 'remote', plus any in profiles.json; default: {DEFAULT_USER_PROFILE}). "
            "Selects NotebookLM login, Google News browser/cache, checkpoints, translation, "
            "selector UI/tunnel, audio length/language, and notification channel."
        ),
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Read digest text from a file instead of the clipboard.",
    )
    parser.add_argument(
        "--continue",
        "--resume",
        dest="resume",
        action="store_true",
        help=(
            "Resume from the last saved stage checkpoint (`grouped`, `translated`, `selected`, "
            f"or `reddit_enriched`) for the active --user-profile."
        ),
    )
    parser.add_argument(
        "--continue-from",
        choices=["grouped", "translated", "selected", "reddit"],
        default=None,
        help=(
            "Resume from a specific stage checkpoint saved under the profile's checkpoints directory "
            "(implies --continue)."
        ),
    )
    parser.add_argument(
        "--snapshot-file",
        type=Path,
        default=None,
        help=f"Override snapshot JSON path used by --continue (default: profile-specific, e.g. {DEFAULT_SNAPSHOT_FILE.name}).",
    )
    parser.add_argument(
        "--exclude-final-note",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Exclude a trailing note paragraph such as `*(Note: ...)*` if present "
            "(default: enabled; pass --no-exclude-final-note to keep it)."
        ),
    )
    parser.add_argument(
        "--drop-empty-topics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Drop any topic (and any now-empty section heading) from the Audio Overview prompt "
            "if none of its URLs are accepted by NotebookLM (default: enabled)."
        ),
    )
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Override the NotebookLM notebook title.",
    )
    parser.add_argument(
        "--notebook-id",
        type=str,
        default=None,
        help="Reuse an existing NotebookLM notebook ID instead of creating a new one.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Optional notebooklm-py auth profile name.",
    )
    parser.add_argument(
        "--auto-login",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Automatically launch `notebooklm login` and retry once if NotebookLM auth is missing "
            "or expired (default: enabled)."
        ),
    )
    parser.add_argument(
        "--format",
        dest="audio_format",
        choices=list(_format_choices().keys()),
        default="deep-dive",
        help="Audio Overview style (default: deep-dive).",
    )
    parser.add_argument(
        "--length",
        dest="audio_length",
        choices=["auto", *list(_length_choices().keys())],
        default=None,
        help=(
            "Audio Overview length ('auto' picks 'long' up to topic/Reddit caps, else 'default'; "
            "default: follows --user-profile — 'auto' for local, 'default' for remote)."
        ),
    )
    parser.add_argument(
        "--long-max-topics",
        type=int,
        default=DEFAULT_LONG_MAX_TOPICS,
        help=f"With --length auto, switch from 'long' to 'default' above this many topics (default: {DEFAULT_LONG_MAX_TOPICS}).",
    )
    parser.add_argument(
        "--long-max-reddit-topics",
        type=int,
        default=DEFAULT_LONG_MAX_REDDIT_TOPICS,
        help=(
            "With --length auto, switch from 'long' to 'default' above this many Reddit-enriched topics "
            f"(default: {DEFAULT_LONG_MAX_REDDIT_TOPICS})."
        ),
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help=(
            "Override the Audio Overview language using a name (e.g. english, russian, hebrew) "
            "or BCP-47 code (e.g. en, ru, he). Defaults to --user-profile setting (english for local, account default for remote)."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path to download the audio file locally (implies --wait and --download).",
    )
    parser.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Download the generated audio file locally once finished (default: disabled; implies --wait).",
    )
    parser.add_argument(
        "--wait",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Wait for Audio Overview generation to finish before exiting and sending the final WhatsApp message (default: enabled).",
    )
    parser.add_argument(
        "--source-timeout",
        type=float,
        default=180.0,
        help="Seconds to wait for URL sources to finish processing (default: 180).",
    )
    parser.add_argument(
        "--audio-timeout",
        type=float,
        default=1200.0,
        help="Seconds to wait for Audio Overview generation (default: 1200).",
    )
    parser.add_argument(
        "--resolve-urls",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Resolve syndication stub URLs (such as jewishrhody.com) to their target article "
            "URL before adding to NotebookLM; unresolved stubs are dropped (default: enabled)."
        ),
    )
    parser.add_argument(
        "--block-domain",
        action="append",
        default=[],
        metavar="DOMAIN",
        help="Blacklist a domain (and its subdomains) for this run. May be repeated.",
    )
    parser.add_argument(
        "--rules-file",
        type=Path,
        default=DEFAULT_RULES_FILE,
        help=f"Path to persistent 4-state domain rules JSON database (default: {DEFAULT_RULES_FILE.name}).",
    )
    parser.add_argument(
        "--show-rules",
        "--show-blacklist",
        dest="show_rules",
        action="store_true",
        help="Print all tracked domain rules (PASS/DL/SPECIAL/BLOCK) and exit.",
    )
    parser.add_argument(
        "--set-rule",
        nargs="+",
        action="append",
        default=[],
        metavar="ARG",
        help=(
            "Manually set a domain rule: --set-rule DOMAIN STATE [FUNCTION] "
            "(e.g. --set-rule cnn.com DL or --set-rule jewishrhody.com SPECIAL resolve_jewishrhody). May be repeated."
        ),
    )
    parser.add_argument(
        "--reclassify",
        "--unblock-domain",
        dest="reclassify_domains",
        action="append",
        default=[],
        metavar="DOMAIN",
        help="Remove a domain from domain_rules.json so it is freshly classified on the next run. May be repeated.",
    )
    parser.add_argument(
        "--reclassify-threshold",
        "--fail-threshold",
        dest="reclassify_threshold",
        type=int,
        default=DEFAULT_RECLASSIFY_THRESHOLD,
        help=f"Consecutive failures before a PASS domain is auto-reclassified (default: {DEFAULT_RECLASSIFY_THRESHOLD}).",
    )
    parser.add_argument(
        "--classify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Download & classify unknown domains with Playwright + Gemini API (GEMINI_API_KEY) "
            "before sending to NotebookLM (default: enabled)."
        ),
    )
    parser.add_argument(
        "--dl-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download DL-classified articles as clean PDFs via Playwright and upload to NotebookLM (default: enabled).",
    )
    parser.add_argument(
        "--gemini-model",
        type=str,
        default=DEFAULT_GEMINI_MODEL,
        help=f"Gemini model used for domain classification (default: {DEFAULT_GEMINI_MODEL}).",
    )
    parser.add_argument(
        "--gnews-enrich",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Scrape Google News dashboard and match articles via local Ollama to populate "
            "sparse topics (< --min-topic-articles usable URLs) (default: enabled)."
        ),
    )
    parser.add_argument(
        "--min-topic-articles",
        type=int,
        default=DEFAULT_MIN_TOPIC_ARTICLES,
        help=f"Topics with fewer than this many usable URLs trigger Google News enrichment (default: {DEFAULT_MIN_TOPIC_ARTICLES}).",
    )
    parser.add_argument(
        "--target-topic-articles",
        type=int,
        default=DEFAULT_TARGET_TOPIC_ARTICLES,
        help=f"Target article count per sparse topic after Google News enrichment (default: {DEFAULT_TARGET_TOPIC_ARTICLES}).",
    )
    parser.add_argument(
        "--ollama-model",
        type=str,
        default=DEFAULT_OLLAMA_MODEL,
        help=f"Local Ollama model used for strict topic-to-article matching (default: {DEFAULT_OLLAMA_MODEL}).",
    )
    parser.add_argument(
        "--gnews-url",
        type=str,
        default=None,
        help=f"Google News home URL to scrape (default: profile setting or {DEFAULT_GOOGLE_NEWS_URL.replace('%', '%%')}).",
    )
    parser.add_argument(
        "--gnews-foryou",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also scrape Google News 'For you' feed alongside Home (default: enabled).",
    )
    parser.add_argument(
        "--gnews-profile",
        type=Path,
        default=None,
        help=(
            "Persistent Playwright browser profile directory for Google News "
            f"(default: profile setting or {LOCAL_BROWSER_PROFILE_DIR})."
        ),
    )
    parser.add_argument(
        "--gnews-headless",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run Google News dashboard scraper headlessly (default: disabled — opens visible browser window).",
    )
    parser.add_argument(
        "--gnews-scroll-steps",
        type=int,
        default=6,
        help="Number of scroll passes per Google News page during scraping (default: 6).",
    )
    parser.add_argument(
        "--gnews-cache-minutes",
        type=float,
        default=DEFAULT_GNEWS_CACHE_MINUTES,
        help=(
            "Reuse fresh Google News scrape cache newer than this many minutes; "
            f"0 forces a fresh scrape (default: {int(DEFAULT_GNEWS_CACHE_MINUTES)})."
        ),
    )
    parser.add_argument(
        "--gnews-max-age-hours",
        type=float,
        default=DEFAULT_GNEWS_MAX_AGE_HOURS,
        help=f"Ignore Google News articles older than this many hours (default: {int(DEFAULT_GNEWS_MAX_AGE_HOURS)}).",
    )
    parser.add_argument(
        "--reddit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Sweep category subreddits in Playwright, match discussions with local Ollama, "
            "and upload top Reddit comments per topic as NotebookLM text sources (default: enabled)."
        ),
    )
    parser.add_argument(
        "--reddit-max-threads",
        type=int,
        default=DEFAULT_REDDIT_MAX_THREADS,
        help=f"Maximum Reddit discussion threads to attach per topic (default: {DEFAULT_REDDIT_MAX_THREADS}).",
    )
    parser.add_argument(
        "--reddit-min-comments",
        type=int,
        default=DEFAULT_REDDIT_MIN_COMMENTS,
        help=f"Preferred minimum comment count for Reddit discussion threads (default: {DEFAULT_REDDIT_MIN_COMMENTS}).",
    )
    parser.add_argument(
        "--reddit-max-comments",
        type=int,
        default=DEFAULT_REDDIT_MAX_COMMENTS,
        help=f"Maximum top-level comments to extract per matched Reddit thread (default: {DEFAULT_REDDIT_MAX_COMMENTS}).",
    )
    parser.add_argument(
        "--reddit-max-age-days",
        type=int,
        default=DEFAULT_REDDIT_MAX_AGE_DAYS,
        help=f"Ignore Reddit threads older than this many days (default: {DEFAULT_REDDIT_MAX_AGE_DAYS}).",
    )
    parser.add_argument(
        "--reddit-subreddits",
        type=str,
        default=None,
        help="Comma-separated list of subreddits to sweep instead of inferred section defaults (e.g. 'Israel,worldnews,technology').",
    )
    parser.add_argument(
        "--reddit-cache-minutes",
        type=float,
        default=DEFAULT_REDDIT_CACHE_MINUTES,
        help=(
            "Reuse fresh Reddit feed cache newer than this many minutes; "
            f"0 forces a fresh sweep (default: {int(DEFAULT_REDDIT_CACHE_MINUTES)})."
        ),
    )
    parser.add_argument(
        "--notify",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Send notifications (Windows toast for local, WhatsApp for remote) "
            "(default: follows --user-profile and notify_config.json; pass --no-notify to disable all notifications)."
        ),
    )
    parser.add_argument(
        "--notify-mode",
        choices=["auto", "whatsapp", "windows", "none"],
        default="auto",
        help="Notification channel ('auto' uses --user-profile: windows for local, whatsapp for remote).",
    )
    parser.add_argument(
        "--notify-config",
        type=Path,
        default=DEFAULT_NOTIFY_CONFIG_FILE,
        help=f"Path to WhatsApp notification config JSON (default: {DEFAULT_NOTIFY_CONFIG_FILE.name}).",
    )
    parser.add_argument(
        "--notify-to",
        type=str,
        default=None,
        metavar="PHONE",
        help="Override the WhatsApp recipient phone number for this run (e.g. 15551234567).",
    )
    parser.add_argument(
        "--notify-message",
        type=str,
        default=None,
        metavar="TEXT",
        help="Override the WhatsApp notification message for this run.",
    )
    parser.add_argument(
        "--test-notify",
        action="store_true",
        help=(
            "Send a test WhatsApp message to 'test_recipient' (or --notify-to) "
            "without touching the clipboard or NotebookLM, then exit."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Parse input and print extracted URLs and prompt without calling NotebookLM. "
            "If notifications are enabled and 'test_recipient' is set, sends a dry-run WhatsApp ping to yourself."
        ),
    )
    parser.add_argument(
        "--web-select",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Group clipboard digest + Google News topics via Gemini, translate to Russian, "
            "expose an ephemeral web selector via Cloudflare Quick Tunnel, and text the link via WhatsApp "
            "before publishing (default: enabled; pass --no-web-select for immediate clipboard mode)."
        ),
    )
    parser.add_argument(
        "--clipboard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include clipboard digest topics alongside Google News (pass --no-clipboard for Google News only; default: enabled).",
    )
    parser.add_argument(
        "--topic-model",
        type=str,
        default=DEFAULT_TOPIC_GEMINI_MODEL,
        help=f"Gemini model used for unified topic grouping in --web-select mode (default: {DEFAULT_TOPIC_GEMINI_MODEL}).",
    )
    parser.add_argument(
        "--tunnel",
        choices=["auto", "docker", "cloudflared", "none"],
        default=None,
        help="Tunnel backend for exposing the web selector publicly (default: follows --user-profile — 'none' for local, 'auto' for remote).",
    )
    parser.add_argument(
        "--selector-lang",
        choices=["en", "ru"],
        default=None,
        help="Web topic selector UI language (default: follows --user-profile).",
    )
    parser.add_argument(
        "--web-port",
        type=int,
        default=0,
        help="Local port for the ephemeral web selector HTTP server (default: 0 = auto-pick free port).",
    )
    parser.add_argument(
        "--select-timeout-minutes",
        type=float,
        default=DEFAULT_SELECT_TIMEOUT_MINUTES,
        help=f"Minutes to wait for web topic submission; 0 waits indefinitely (default: {int(DEFAULT_SELECT_TIMEOUT_MINUTES)}).",
    )
    parser.add_argument(
        "--select-link-delay",
        type=float,
        default=DEFAULT_SELECT_LINK_DELAY_SECONDS,
        help=(
            "Seconds to wait after starting the public tunnel before sending the WhatsApp selection link "
            f"(default: {int(DEFAULT_SELECT_LINK_DELAY_SECONDS)}; ignored for --tunnel none)."
        ),
    )
    parser.add_argument(
        "--select-message",
        type=str,
        default=None,
        metavar="TEXT",
        help="Override the WhatsApp selection-link message template for this run.",
    )
    parser.add_argument(
        "--translate",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Translate dynamic topic titles and headlines to Russian via free Google Translate (default: follows --user-profile).",
    )
    parser.add_argument(
        "--fresh-topics",
        "--no-reuse-topics",
        dest="fresh_topics",
        action="store_true",
        default=False,
        help=(
            "Force fresh Google News scraping and Gemini topic grouping even if a shared cached "
            "grouped-topics file is within the reuse window."
        ),
    )
    parser.add_argument(
        "--reuse-topics-hours",
        type=float,
        default=None,
        help=(
            "Maximum age in hours for reusing the shared grouped topics cache "
            "(default: follows --user-profile — 0 for local, 20h for remote; 0 disables reuse)."
        ),
    )
    parser.add_argument(
        "--status-file",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    if sys.stdout is not None and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    if sys.stderr is not None and hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    if args.continue_from:
        args.resume = True
    user_profile = get_user_profile(args.user_profile)
    effective_nlm_profile = args.profile if args.profile is not None else user_profile.notebooklm_profile
    effective_audio_length = args.audio_length if args.audio_length is not None else user_profile.audio_length
    effective_language = args.language if args.language is not None else user_profile.audio_language
    effective_translate = args.translate if args.translate is not None else user_profile.translate
    effective_tunnel = args.tunnel if args.tunnel is not None else user_profile.tunnel_mode
    effective_snapshot_file = args.snapshot_file if args.snapshot_file is not None else user_profile.snapshot_file
    effective_checkpoints_dir = (
        user_profile.checkpoints_dir
        if args.snapshot_file is None
        else (effective_snapshot_file.parent / "checkpoints")
    )
    effective_gnews_profile = args.gnews_profile if args.gnews_profile is not None else user_profile.gnews_profile_dir
    effective_gnews_url = args.gnews_url if args.gnews_url is not None else (user_profile.gnews_url or DEFAULT_GOOGLE_NEWS_URL)
    effective_gnews_cache_file = user_profile.gnews_cache_file
    effective_gnews_shared_caches = [
        effective_gnews_cache_file,
        *user_profile.extra_gnews_cache_paths,
    ]
    effective_selector_lang = args.selector_lang if args.selector_lang is not None else user_profile.selector_lang
    effective_auto_open_selector = user_profile.auto_open_selector

    status_reporter = RunStatusReporter(args.status_file)
    run_mode = "continue" if args.resume else ("dry-run" if args.dry_run else "normal")
    status_reporter.update(
        mode=run_mode,
        user_profile=user_profile.name,
        profile_display=user_profile.display_name,
        stage="reading_input",
        stage_label="Reading Input",
        detail=f"Loading input sources (profile={user_profile.name})...",
    )
    if args.reclassify_threshold < 1:
        print("Error: --reclassify-threshold must be at least 1.", file=sys.stderr)
        return 1
    if args.min_topic_articles < 0:
        print("Error: --min-topic-articles must be at least 0.", file=sys.stderr)
        return 1
    if args.target_topic_articles < 1:
        print("Error: --target-topic-articles must be at least 1.", file=sys.stderr)
        return 1
    if args.gnews_scroll_steps < 0:
        print("Error: --gnews-scroll-steps must be at least 0.", file=sys.stderr)
        return 1
    if args.gnews_cache_minutes < 0:
        print("Error: --gnews-cache-minutes must be at least 0.", file=sys.stderr)
        return 1
    if args.gnews_max_age_hours < 0:
        print("Error: --gnews-max-age-hours must be at least 0.", file=sys.stderr)
        return 1
    if args.reddit_max_threads < 0:
        print("Error: --reddit-max-threads must be at least 0.", file=sys.stderr)
        return 1
    if args.reddit_min_comments < 0:
        print("Error: --reddit-min-comments must be at least 0.", file=sys.stderr)
        return 1
    if args.reddit_max_comments < 1:
        print("Error: --reddit-max-comments must be at least 1.", file=sys.stderr)
        return 1
    if args.reddit_max_age_days < 1:
        print("Error: --reddit-max-age-days must be at least 1.", file=sys.stderr)
        return 1
    if args.reddit_cache_minutes < 0:
        print("Error: --reddit-cache-minutes must be at least 0.", file=sys.stderr)
        return 1
    if args.web_port < 0:
        print("Error: --web-port must be at least 0.", file=sys.stderr)
        return 1
    if args.select_timeout_minutes < 0:
        print("Error: --select-timeout-minutes must be at least 0.", file=sys.stderr)
        return 1
    if args.select_link_delay < 0:
        print("Error: --select-link-delay must be at least 0.", file=sys.stderr)
        return 1
    if args.reuse_topics_hours is not None and args.reuse_topics_hours < 0:
        print("Error: --reuse-topics-hours must be at least 0.", file=sys.stderr)
        return 1
    if args.long_max_topics < 0:
        print("Error: --long-max-topics must be at least 0.", file=sys.stderr)
        return 1
    if args.long_max_reddit_topics < 0:
        print("Error: --long-max-reddit-topics must be at least 0.", file=sys.stderr)
        return 1

    effective_reuse_hours = (
        args.reuse_topics_hours
        if args.reuse_topics_hours is not None
        else user_profile.grouped_cache_max_age_hours
    )

    rules_existed = args.rules_file.exists()
    rule_store = DomainRuleStore.load(
        args.rules_file,
        legacy_health_path=DEFAULT_BLACKLIST_FILE,
    )
    if not rules_existed:
        rule_store.save()
        print(
            f"Initialized {args.rules_file.name} with {len(rule_store.domains)} seeded/migrated domain rule(s)."
        )

    modified_rules = False
    if args.set_rule:
        for spec in args.set_rule:
            if len(spec) < 2 or len(spec) > 3:
                print(
                    "Error: --set-rule expects DOMAIN STATE [FUNCTION] "
                    "(e.g. --set-rule cnn.com DL or --set-rule jewishrhody.com SPECIAL resolve_jewishrhody).",
                    file=sys.stderr,
                )
                return 1
            raw_dom, raw_state = spec[0], spec[1].upper()
            raw_fn = spec[2] if len(spec) == 3 else None
            if raw_state not in VALID_STATES:
                print(
                    f"Error: Invalid state {raw_state!r}; expected one of {sorted(VALID_STATES)}.",
                    file=sys.stderr,
                )
                return 1
            dom, rule = rule_store.set_rule(
                raw_dom,
                raw_state,
                function=raw_fn,
                reason="Manually set via --set-rule",
            )
            fn_note = f" (function={rule.function})" if rule.state == "SPECIAL" else ""
            print(f"Set rule: {dom} -> {rule.state}{fn_note}")
            modified_rules = True

    if args.reclassify_domains:
        for raw_domain in args.reclassify_domains:
            norm = normalize_domain(raw_domain)
            if rule_store.remove_rule(norm):
                print(f"Removed rule for {norm} (will re-classify on next run).")
                modified_rules = True
            else:
                print(f"Domain not found in {args.rules_file.name}: {norm}")

    if modified_rules:
        rule_store.save()
        if not args.show_rules and args.file is None and not args.resume:
            return 0

    if args.show_rules:
        _print_rules_status(rule_store, args.reclassify_threshold)
        return 0

    notify_config = NotificationConfig.load(args.notify_config)

    if args.test_notify:
        if notify_config is None:
            print(
                f"Error: Notification config not found at {args.notify_config}.",
                file=sys.stderr,
            )
            return 1
        test_target = args.notify_to or notify_config.test_recipient
        if is_placeholder_recipient(test_target):
            print(
                f"Error: Set 'test_recipient' in {args.notify_config} (your own number, e.g. 15551234567) "
                "or pass --notify-to to run --test-notify.",
                file=sys.stderr,
            )
            return 1
        ok, info = asyncio.run(
            send_whatsapp_notification(
                notify_config,
                target_recipient=test_target,
                message_override=args.notify_message,
                title="Test Notification",
                url="https://notebooklm.google.com/",
            )
        )
        print(f"[whatsapp] {info}" if ok else f"[whatsapp error] {info}", file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 1

    if args.notify is False:
        effective_notify_mode = "none"
    elif args.notify_mode != "auto":
        effective_notify_mode = args.notify_mode
    else:
        effective_notify_mode = user_profile.notify_mode

    if effective_notify_mode == "whatsapp":
        wa_allowed = (
            args.notify
            if args.notify is not None
            else bool(notify_config is not None and notify_config.enabled)
        )
        active_notify_config = notify_config if wa_allowed else None
    else:
        active_notify_config = None
    windows_notify_enabled = effective_notify_mode == "windows"
    status_reporter.update(notify_mode=effective_notify_mode)

    clipboard_parsed: ParsedDigest | None = None
    reused_grouped_cache: dict[str, Any] | None = None
    snapshot_pre_resolved: list[tuple[str, str]] = []
    snapshot_pre_dropped: list[tuple[str, str]] = []
    checkpoints_dir = effective_checkpoints_dir
    resume_stage: str | None = None
    resumed_topics: list[SelectableTopic] = []
    resumed_excluded_note: str | None = None
    resumed_gnews_note: str = ""
    resumed_dashboard_count: int = 0
    parsed = ParsedDigest(
        title=args.title or _derive_title(""),
        urls=[],
        prompt="",
        excluded_note=None,
        blocks=(),
    )

    if args.resume:
        try:
            ckpt = load_stage_checkpoint(
                snapshot_path=effective_snapshot_file,
                checkpoints_dir=checkpoints_dir,
                stage_override=args.continue_from,
            )
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
            print(
                f"Error: Could not resume checkpoint: {exc}\n"
                "Run this profile's launcher first to create a saved checkpoint.",
                file=sys.stderr,
            )
            return 1
        resume_stage = str(ckpt["stage"])
        saved_at = str(ckpt["saved_at"] or "")
        orig_src = str(ckpt["source_label"] or "previous run")
        source_label = f"checkpoint:{resume_stage} (from {orig_src})"
        notebook_title = args.title or str(ckpt["notebook_title"] or "") or _derive_title("")
        snapshot_pre_resolved = list(ckpt["pre_resolved"])
        snapshot_pre_dropped = list(ckpt["pre_dropped"])
        resumed_excluded_note = ckpt["excluded_note"]
        resumed_gnews_note = str(ckpt["gnews_note"] or "")
        resumed_dashboard_count = int(ckpt["dashboard_count"] or 0)
        resumed_topics = list(ckpt["selectable_topics"])
        if ckpt["parsed"] is not None:
            parsed = ckpt["parsed"]
        saved_note = f" (saved {saved_at})" if saved_at else ""
        if resume_stage in ("grouped", "translated"):
            print(
                f"[continue] Resuming from stage '{resume_stage}' "
                f"({len(resumed_topics)} topic(s){saved_note})..."
            )
        else:
            topic_count = sum(1 for b in parsed.blocks if b.kind == "topic")
            reddit_count = len(collect_digest_reddit_threads(parsed))
            print(
                f"[continue] Resuming from stage '{resume_stage}' "
                f"({topic_count} topic(s), {len(parsed.urls)} URL(s), "
                f"{reddit_count} Reddit thread(s){saved_note})..."
            )
    else:
        clear_stage_checkpoints(checkpoints_dir)
        if args.web_select and args.file is None and user_profile.grouped_cache_reuse_path is not None:
            if args.fresh_topics:
                print("[topics-cache] --fresh-topics requested; skipping shared cached grouped topics.")
            elif effective_reuse_hours > 0:
                cached_entry, cache_reason = load_fresh_grouped_topics_cache(
                    user_profile.grouped_cache_reuse_path,
                    max_age_hours=effective_reuse_hours,
                )
                if cached_entry is not None:
                    reused_grouped_cache = cached_entry
                    notebook_title = (
                        args.title
                        or str(cached_entry.get("notebook_title") or "")
                        or _derive_title("")
                    )
                    age_h = float(cached_entry["age_hours"])
                    topic_cnt = len(cached_entry["selectable_topics"])
                    source_label = f"shared grouped topics cache ({age_h:.1f}h old)"
                    parsed = ParsedDigest(
                        title=notebook_title,
                        urls=[],
                        prompt="",
                        excluded_note=cached_entry["excluded_note"],
                        blocks=(),
                    )
                    print(
                        f"[topics-cache] Reusing shared grouped topics from "
                        f"{user_profile.grouped_cache_reuse_path.name} ({topic_cnt} topic(s), "
                        f"{age_h:.1f}h old, limit {effective_reuse_hours:g}h; "
                        "skipping Google News scrape & Gemini grouping — 0 Gemini tokens used)."
                    )
                else:
                    print(
                        f"[topics-cache] Not reusing {user_profile.grouped_cache_reuse_path.name} "
                        f"({cache_reason}); running fresh scrape & Gemini grouping."
                    )

        if reused_grouped_cache is None:
            raw_text = ""
            if args.file is not None:
                raw_text = args.file.read_text(encoding="utf-8")
                source_label = str(args.file)
            elif args.clipboard:
                raw_text = pyperclip.paste()
                source_label = "clipboard"
            else:
                source_label = "Google News dashboard"

            if not args.web_select:
                if not raw_text or not raw_text.strip():
                    print(f"Error: {source_label} is empty.", file=sys.stderr)
                    return 1
                parsed = parse_digest(raw_text, exclude_final_note=args.exclude_final_note)
                if not parsed.urls:
                    print(f"Error: No URLs found in {source_label}.", file=sys.stderr)
                    return 1
                notebook_title = args.title or parsed.title
            else:
                if raw_text and raw_text.strip():
                    try:
                        candidate_parsed = parse_digest(raw_text, exclude_final_note=args.exclude_final_note)
                    except ValueError:
                        candidate_parsed = None
                    if candidate_parsed is not None and candidate_parsed.urls:
                        clipboard_parsed = candidate_parsed
                    elif args.file is not None:
                        print(f"Error: No URLs found in {source_label}.", file=sys.stderr)
                        return 1
                    else:
                        print("[web-select] Clipboard has no digest URLs; continuing with Google News dashboard only.")
                elif args.file is not None:
                    print(f"Error: {source_label} is empty.", file=sys.stderr)
                    return 1
                elif args.clipboard:
                    print("[web-select] Clipboard is empty; continuing with Google News dashboard only.")

                notebook_title = args.title or (
                    clipboard_parsed.title if clipboard_parsed is not None else _derive_title("")
                )
                parsed = clipboard_parsed or ParsedDigest(
                    title=notebook_title,
                    urls=[],
                    prompt="",
                    excluded_note=None,
                    blocks=(),
                )

    extra_blocked = list(DEFAULT_BLOCKED_DOMAINS) + list(args.block_domain or [])

    async def _maybe_enrich_sparse_topics(
        current_parsed: ParsedDigest,
    ) -> tuple[ParsedDigest, GNewsEnrichmentResult | None, list[SparseTopicQuery]]:
        sparse_topics = find_sparse_topics(
            current_parsed,
            min_articles=args.min_topic_articles,
            target_articles=args.target_topic_articles,
        )
        if not sparse_topics or not args.gnews_enrich:
            return current_parsed, None, sparse_topics

        print(
            f"[gnews] Found {len(sparse_topics)} sparse topic(s) "
            f"(< {args.min_topic_articles} usable URLs; target {args.target_topic_articles}):"
        )
        for topic in sparse_topics:
            print(f"  - {topic.label} ({len(topic.existing_urls)} URL(s), need +{topic.needed})")

        enrichment = await enrich_sparse_topics(
            sparse_topics,
            existing_digest_urls=set(current_parsed.urls),
            rule_store=rule_store,
            ollama_model=args.ollama_model,
            news_url=effective_gnews_url,
            include_foryou=args.gnews_foryou,
            browser_profile_dir=effective_gnews_profile,
            local_cache_path=effective_gnews_cache_file,
            shared_cache_paths=effective_gnews_shared_caches,
            headless=args.gnews_headless,
            scroll_steps=args.gnews_scroll_steps,
            cache_minutes=args.gnews_cache_minutes,
            max_age_hours=args.gnews_max_age_hours,
        )
        if enrichment.total_added > 0:
            additions = {
                idx: [art.url for art in arts]
                for idx, arts in enrichment.added_by_block.items()
            }
            current_parsed = attach_urls_to_topics(current_parsed, additions)
        return current_parsed, enrichment, sparse_topics

    def _format_gnews_summary(
        enrichment: GNewsEnrichmentResult | None,
        sparse_topics: list[SparseTopicQuery],
    ) -> str:
        if args.resume:
            return "skipped (--continue snapshot)"
        if not args.gnews_enrich:
            return "disabled (--no-gnews-enrich)"
        if not sparse_topics:
            return f"not needed (all topics have >= {args.min_topic_articles} usable URLs)"
        if enrichment is None:
            return "not run"
        if enrichment.skipped_reason:
            return f"skipped ({enrichment.skipped_reason})"
        cache_note = (
            f"cached ({enrichment.used_cache_path.name})"
            if enrichment.used_cache_path
            else "fresh scrape"
        )
        return (
            f"+{enrichment.total_added} article(s) across {len(enrichment.added_by_block)}/"
            f"{len(sparse_topics)} sparse topic(s) from {enrichment.scraped_count} dashboard article(s) [{cache_note}]"
        )

    reddit_override_subs: list[str] | None = (
        [s.strip() for s in args.reddit_subreddits.split(",") if s.strip()]
        if args.reddit_subreddits
        else None
    )

    async def _maybe_enrich_reddit_discussions(
        current_parsed: ParsedDigest,
    ) -> tuple[ParsedDigest, RedditEnrichmentResult | None]:
        if not args.reddit or args.reddit_max_threads <= 0:
            return current_parsed, None
        queries = build_reddit_topic_queries(current_parsed)
        if not queries:
            return current_parsed, None

        reddit_res = await find_reddit_discussions(
            queries,
            ollama_model=args.ollama_model,
            max_threads_per_topic=args.reddit_max_threads,
            min_comments=args.reddit_min_comments,
            max_age_days=args.reddit_max_age_days,
            max_comments_per_thread=args.reddit_max_comments,
            subreddits=reddit_override_subs,
            cache_minutes=args.reddit_cache_minutes,
            shared_cache_paths=[
                *([Path(__file__).resolve().parent / "data" / "reddit_feed_cache.json"]),
                *user_profile.extra_reddit_cache_paths,
            ],
        )
        if reddit_res.total_threads > 0:
            current_parsed = attach_reddit_threads_to_topics(
                current_parsed, reddit_res.threads_by_block
            )
        return current_parsed, reddit_res

    def _format_reddit_summary(reddit_res: RedditEnrichmentResult | None) -> str:
        if args.resume:
            return "skipped (--continue snapshot)"
        if not args.reddit or args.reddit_max_threads <= 0:
            return "disabled (--no-reddit)"
        if reddit_res is None:
            return "not run (no topics)"
        if reddit_res.skipped_reason:
            return f"skipped ({reddit_res.skipped_reason})"
        cache_note = (
            f"{len(reddit_res.cached_subreddits)}/{len(reddit_res.subreddits)} subreddit(s) cached"
            if reddit_res.cached_subreddits
            else "fresh sweep"
        )
        return (
            f"{reddit_res.total_threads} thread(s) across {len(reddit_res.threads_by_block)} topic(s) "
            f"from {reddit_res.swept_count} swept post(s) [{cache_note}]"
        )

    web_select_stats: dict[str, object] = {"ran": False}

    async def _gather_google_news_articles() -> tuple[list[DashboardArticle], str]:
        cached = load_fresh_dashboard_cache(
            effective_gnews_shared_caches,
            max_age_minutes=args.gnews_cache_minutes,
        )
        if cached is not None:
            cached_articles, used_path = cached
            print(
                f"[gnews] Reusing fresh cached Google News scrape ({len(cached_articles)} article(s)) "
                f"from {used_path}"
            )
            return cached_articles, f"cached ({used_path.name})"

        scraped_articles = await scrape_google_news_dashboard(
            news_url=effective_gnews_url,
            include_foryou=args.gnews_foryou,
            browser_profile_dir=effective_gnews_profile,
            rule_store=rule_store,
            scroll_steps=args.gnews_scroll_steps,
            headless=args.gnews_headless,
        )
        if scraped_articles and args.gnews_cache_minutes > 0:
            try:
                save_dashboard_cache(scraped_articles, effective_gnews_cache_file)
            except Exception:
                pass
        return scraped_articles, "fresh scrape"

    async def _run_web_select_stage(
        *,
        stage_override: str | None = None,
        initial_topics: list[SelectableTopic] | None = None,
        initial_pre_routing: RoutingResult | None = None,
        initial_excluded_note: str | None = None,
        initial_gnews_note: str = "",
        initial_dashboard_count: int = 0,
        reused_cache: dict[str, Any] | None = None,
    ) -> tuple[ParsedDigest, RoutingResult] | None:
        nonlocal clipboard_parsed, source_label
        if stage_override in ("grouped", "translated") and initial_topics:
            pre_routing = initial_pre_routing or RoutingResult()
            selectable_topics = list(initial_topics)
            excluded_note_val = initial_excluded_note
            gnews_note = initial_gnews_note or f"resumed ({stage_override})"
            dashboard_count_val = initial_dashboard_count
        elif reused_cache is not None:
            pre_routing = RoutingResult(
                resolved=list(reused_cache.get("pre_resolved") or ()),
                dropped=list(reused_cache.get("pre_dropped") or ()),
            )
            selectable_topics = list(reused_cache["selectable_topics"])
            excluded_note_val = reused_cache.get("excluded_note")
            dashboard_count_val = int(reused_cache.get("dashboard_count") or 0)
            age_h = float(reused_cache.get("age_hours") or 0.0)
            gnews_note = f"reused shared topics ({age_h:.1f}h old; 0 Gemini tokens)"
            try:
                save_stage_checkpoint(
                    "grouped",
                    snapshot_path=effective_snapshot_file,
                    checkpoints_dir=checkpoints_dir,
                    selectable_topics=selectable_topics,
                    source_label=source_label,
                    notebook_title=notebook_title,
                    excluded_note=excluded_note_val,
                    pre_resolved=pre_routing.resolved,
                    pre_dropped=pre_routing.dropped,
                    gnews_note=gnews_note,
                    dashboard_count=dashboard_count_val,
                )
            except Exception as exc:
                print(f"[checkpoint warning] Could not save grouped checkpoint: {exc}")
        else:
            pre_routing = RoutingResult()
            if clipboard_parsed is not None and clipboard_parsed.urls:
                pre_routing = await route_urls_with_rules(
                    clipboard_parsed.urls,
                    rule_store=rule_store,
                    extra_blocked_domains=extra_blocked,
                    resolve_special=args.resolve_urls,
                    run_classification=False,
                    dl_enabled=args.dl_fallback,
                )
                clipboard_parsed = remap_digest_urls(clipboard_parsed, pre_routing.url_map)

            excluded_note_val = clipboard_parsed.excluded_note if clipboard_parsed is not None else None
            dashboard_articles: list[DashboardArticle] = []
            gnews_note = "disabled (--no-gnews-enrich)"
            if args.gnews_enrich or clipboard_parsed is None:
                status_reporter.update(
                    stage="scraping_gnews",
                    stage_label="Google News",
                    detail="Loading or scraping Google News dashboard...",
                    notebook_title=notebook_title,
                )
                try:
                    dashboard_articles, gnews_note = await _gather_google_news_articles()
                except Exception as exc:
                    print(f"[gnews] Warning: Google News dashboard scrape failed: {exc}")
                    dashboard_articles = []
                    gnews_note = f"failed ({exc})"

            dashboard_count_val = len(dashboard_articles)
            has_clipboard_topics = bool(
                clipboard_parsed is not None
                and any(b.kind == "topic" and b.urls for b in clipboard_parsed.blocks)
            )
            if not has_clipboard_topics and not dashboard_articles:
                raise RuntimeError("No digest topics and no Google News articles available for selection.")

            status_reporter.update(
                stage="grouping_topics",
                stage_label="Grouping Topics",
                detail="Grouping clipboard digest and Google News stories via Gemini...",
            )
            selectable_topics = await asyncio.to_thread(
                build_selectable_topics,
                clipboard_parsed,
                dashboard_articles,
                model=args.topic_model,
                max_age_hours=args.gnews_max_age_hours,
            )
            if not selectable_topics:
                print("[web-select] No active selectable topics found.")
                return None

            if (
                user_profile.grouped_cache_save_path is not None
                and not args.dry_run
                and args.file is None
            ):
                try:
                    save_grouped_topics_cache(
                        user_profile.grouped_cache_save_path,
                        source_profile=user_profile.name,
                        selectable_topics=selectable_topics,
                        source_label=source_label,
                        notebook_title=notebook_title,
                        excluded_note=excluded_note_val,
                        pre_resolved=pre_routing.resolved,
                        pre_dropped=pre_routing.dropped,
                        gnews_note=gnews_note,
                        dashboard_count=dashboard_count_val,
                    )
                    print(
                        f"[topics-cache] Saved {len(selectable_topics)} grouped topic(s) "
                        f"to {user_profile.grouped_cache_save_path.name} for cross-profile reuse."
                    )
                except Exception as exc:
                    print(f"[topics-cache warning] Could not save grouped topics cache: {exc}")

            try:
                save_stage_checkpoint(
                    "grouped",
                    snapshot_path=effective_snapshot_file,
                    checkpoints_dir=checkpoints_dir,
                    selectable_topics=selectable_topics,
                    source_label=source_label,
                    notebook_title=notebook_title,
                    excluded_note=excluded_note_val,
                    pre_resolved=pre_routing.resolved,
                    pre_dropped=pre_routing.dropped,
                    gnews_note=gnews_note,
                    dashboard_count=dashboard_count_val,
                )
            except Exception as exc:
                print(f"[checkpoint warning] Could not save grouped checkpoint: {exc}")

        if stage_override != "translated":
            if effective_translate:
                print(f"[translate] Translating {len(selectable_topics)} topic(s) to Russian (Google Translate)...")
                await translate_topics_to_russian(selectable_topics)
            try:
                save_stage_checkpoint(
                    "translated",
                    snapshot_path=effective_snapshot_file,
                    checkpoints_dir=checkpoints_dir,
                    selectable_topics=selectable_topics,
                    source_label=source_label,
                    notebook_title=notebook_title,
                    excluded_note=excluded_note_val,
                    pre_resolved=pre_routing.resolved,
                    pre_dropped=pre_routing.dropped,
                    gnews_note=gnews_note,
                    dashboard_count=dashboard_count_val,
                )
            except Exception as exc:
                print(f"[checkpoint warning] Could not save translated checkpoint: {exc}")
        elif effective_translate:
            print(f"[continue] Reusing translated Russian titles for {len(selectable_topics)} topic(s).")

        selector_ui_desc = "English local selector" if effective_selector_lang == "en" else "ephemeral Russian selection server & tunnel"
        status_reporter.update(
            stage="waiting_selection",
            stage_label="Waiting Selection",
            detail=f"Starting {selector_ui_desc}...",
            notebook_title=notebook_title,
            topics=[
                {
                    "topic_id": t.topic_id,
                    "category": t.category,
                    "title": t.title,
                    "title_ru": t.title_ru or t.title,
                    "summary": t.summary,
                    "summary_ru": t.summary_ru or t.summary,
                    "from_clipboard": t.from_clipboard,
                    "article_count": len(t.articles),
                    "published_at": t.last_updated.isoformat() if t.last_updated else None,
                }
                for t in selectable_topics
            ],
        )

        if active_notify_config is not None:
            select_target = (
                (args.notify_to or active_notify_config.test_recipient)
                if args.dry_run
                else (args.notify_to or active_notify_config.recipient)
            )
            select_msg_tpl = args.select_message or active_notify_config.select_message or DEFAULT_SELECT_MESSAGE
        else:
            select_target = ""
            select_msg_tpl = args.select_message or DEFAULT_SELECT_MESSAGE

        def _on_selector_event(evt: dict[str, Any]) -> None:
            kind = evt.get("event")
            if kind == "selection_ready":
                status_reporter.update(
                    stage="waiting_selection",
                    stage_label="Waiting Selection",
                    detail=f"Waiting for {user_profile.display_name}'s topic selection submission...",
                    public_url=str(evt.get("public_url") or ""),
                    local_url=str(evt.get("local_url") or ""),
                    link_delay_seconds=float(evt.get("link_delay_seconds") or 0.0),
                )
            elif kind == "selection_link_sent":
                status_reporter.update(
                    selection_link_sent=bool(evt.get("ok")),
                    selection_link_info=str(evt.get("info") or ""),
                )
            elif kind == "selection_submitted":
                status_reporter.update(
                    chosen_topic_ids=list(evt.get("selected_ids") or []),
                    detail=f"Received {evt.get('selected_count', 0)} selected topic(s).",
                )
            elif kind == "selection_timeout":
                status_reporter.update(
                    stage="cancelled",
                    stage_label="Timed Out",
                    detail="Timed out waiting for web topic selection.",
                )

        chosen = await run_web_topic_selection(
            selectable_topics,
            notify_config=active_notify_config,
            target_recipient=select_target,
            select_message_template=select_msg_tpl,
            notebook_title=notebook_title,
            tunnel_mode=effective_tunnel,
            port=args.web_port,
            timeout_minutes=args.select_timeout_minutes,
            link_delay_seconds=args.select_link_delay,
            ui_lang=effective_selector_lang,
            auto_open_browser=effective_auto_open_selector,
            windows_notify=windows_notify_enabled,
            on_event=_on_selector_event,
        )
        if not chosen:
            return None

        selected_parsed = selectable_topics_to_parsed_digest(
            chosen,
            title=notebook_title,
            excluded_note=excluded_note_val,
        )
        source_label = f"web selector ({len(chosen)}/{len(selectable_topics)} topics)"
        web_select_stats.update(
            {
                "ran": True,
                "dashboard_count": dashboard_count_val,
                "gnews_note": gnews_note,
                "chosen_count": len(chosen),
                "total_count": len(selectable_topics),
            }
        )
        return selected_parsed, pre_routing

    if args.dry_run:
        async def _run_dry_prepare() -> tuple[
            ParsedDigest,
            RoutingResult,
            GNewsEnrichmentResult | None,
            list[SparseTopicQuery],
            RedditEnrichmentResult | None,
        ] | None:
            if args.resume:
                pre_routing = RoutingResult(
                    resolved=snapshot_pre_resolved,
                    dropped=snapshot_pre_dropped,
                )
                if resume_stage in ("grouped", "translated"):
                    sel_result = await _run_web_select_stage(
                        stage_override=resume_stage,
                        initial_topics=resumed_topics,
                        initial_pre_routing=pre_routing,
                        initial_excluded_note=resumed_excluded_note,
                        initial_gnews_note=resumed_gnews_note,
                        initial_dashboard_count=resumed_dashboard_count,
                    )
                    if sel_result is None:
                        return None
                    cur_parsed, pre_routing = sel_result
                    try:
                        save_stage_checkpoint(
                            "selected",
                            snapshot_path=effective_snapshot_file,
                            checkpoints_dir=checkpoints_dir,
                            parsed=cur_parsed,
                            source_label=source_label,
                            notebook_title=notebook_title,
                            pre_resolved=pre_routing.resolved,
                            pre_dropped=pre_routing.dropped,
                        )
                    except Exception:
                        pass
                else:
                    cur_parsed = parsed

                final_routing = await route_urls_with_rules(
                    cur_parsed.urls,
                    rule_store=rule_store,
                    extra_blocked_domains=extra_blocked,
                    resolve_special=args.resolve_urls,
                    run_classification=False,
                    dl_enabled=args.dl_fallback,
                )
                final_routing = _merge_routing_history(pre_routing, final_routing)
                updated_parsed = remap_digest_urls(cur_parsed, final_routing.url_map)
                reddit_res: RedditEnrichmentResult | None = None
                if resume_stage in ("grouped", "translated", "selected"):
                    updated_parsed, reddit_res = await _maybe_enrich_reddit_discussions(updated_parsed)
                return updated_parsed, final_routing, None, [], reddit_res

            if args.web_select:
                sel_result = await _run_web_select_stage(reused_cache=reused_grouped_cache)
                if sel_result is None:
                    return None
                selected_parsed, pre_routing = sel_result
                try:
                    save_stage_checkpoint(
                        "selected",
                        snapshot_path=effective_snapshot_file,
                        checkpoints_dir=checkpoints_dir,
                        parsed=selected_parsed,
                        source_label=source_label,
                        notebook_title=notebook_title,
                        pre_resolved=pre_routing.resolved,
                        pre_dropped=pre_routing.dropped,
                    )
                except Exception:
                    pass
                final_routing = await route_urls_with_rules(
                    selected_parsed.urls,
                    rule_store=rule_store,
                    extra_blocked_domains=extra_blocked,
                    resolve_special=args.resolve_urls,
                    run_classification=False,
                    dl_enabled=args.dl_fallback,
                )
                final_routing = _merge_routing_history(pre_routing, final_routing)
                updated_parsed = remap_digest_urls(selected_parsed, final_routing.url_map)
                updated_parsed, reddit_res = await _maybe_enrich_reddit_discussions(updated_parsed)
                try:
                    save_stage_checkpoint(
                        "reddit_enriched",
                        snapshot_path=effective_snapshot_file,
                        checkpoints_dir=checkpoints_dir,
                        parsed=updated_parsed,
                        source_label=source_label,
                        notebook_title=notebook_title,
                        pre_resolved=pre_routing.resolved,
                        pre_dropped=pre_routing.dropped,
                    )
                except Exception:
                    pass
                return updated_parsed, final_routing, None, [], reddit_res

            pre_routing = await route_urls_with_rules(
                parsed.urls,
                rule_store=rule_store,
                extra_blocked_domains=extra_blocked,
                resolve_special=args.resolve_urls,
                run_classification=False,
                dl_enabled=args.dl_fallback,
            )
            updated_parsed = remap_digest_urls(parsed, pre_routing.url_map)
            updated_parsed, enrichment, sparse_topics = await _maybe_enrich_sparse_topics(
                updated_parsed
            )
            if enrichment is not None and enrichment.total_added > 0:
                final_routing = await route_urls_with_rules(
                    updated_parsed.urls,
                    rule_store=rule_store,
                    extra_blocked_domains=extra_blocked,
                    resolve_special=args.resolve_urls,
                    run_classification=False,
                    dl_enabled=args.dl_fallback,
                )
                final_routing = _merge_routing_history(pre_routing, final_routing)
                updated_parsed = remap_digest_urls(updated_parsed, final_routing.url_map)
            else:
                final_routing = pre_routing
            updated_parsed, reddit_res = await _maybe_enrich_reddit_discussions(updated_parsed)
            return updated_parsed, final_routing, enrichment, sparse_topics, reddit_res

        try:
            dry_out = asyncio.run(_run_dry_prepare())
        except RuntimeError as exc:
            err_msg = f"Error: {exc}"
            print(err_msg, file=sys.stderr)
            status_reporter.update(stage="failed", stage_label="Failed", error=str(exc))
            return 1
        if dry_out is None:
            print("[web-select] No topics selected (timed out or cancelled). Exiting.")
            status_reporter.update(
                stage="cancelled",
                stage_label="Cancelled",
                detail="No topics selected.",
            )
            return 0
        parsed, routing, enrichment, sparse_topics, reddit_res = dry_out
        reddit_threads = collect_digest_reddit_threads(parsed)
        accepted_reddit_ids = [r.thread_id for r in reddit_threads]
        pre_filtered_prompt, pre_dropped_topics = filter_digest_by_accepted_urls(
            parsed,
            routing.active_urls,
            accepted_reddit_ids=accepted_reddit_ids,
            drop_empty_topics=args.drop_empty_topics,
        )
        dry_topic_count, dry_reddit_count = count_kept_topics_and_reddit(
            parsed,
            routing.active_urls,
            accepted_reddit_ids=accepted_reddit_ids,
            drop_empty_topics=args.drop_empty_topics,
        )
        dry_resolved_length, dry_length_display = resolve_adaptive_audio_length(
            effective_audio_length,
            topic_count=dry_topic_count,
            reddit_topic_count=dry_reddit_count,
            max_long_topics=args.long_max_topics,
            max_long_reddit_topics=args.long_max_reddit_topics,
        )
        dry_audio_prompt = build_audio_overview_prompt(
            pre_filtered_prompt,
            topic_count=dry_topic_count,
            reddit_topic_count=dry_reddit_count,
            resolved_length=dry_resolved_length,
        )

        gnews_display = (
            f"grouped {web_select_stats['chosen_count']}/{web_select_stats['total_count']} selectable topic(s) "
            f"from {web_select_stats['dashboard_count']} dashboard article(s) [{web_select_stats['gnews_note']}]"
            if web_select_stats.get("ran")
            else _format_gnews_summary(enrichment, sparse_topics)
        )
        print(f"Source input : {source_label}")
        print(f"User Profile : {user_profile.name} (nlm={effective_nlm_profile}, length={dry_length_display}, lang={effective_language or 'account default'})")
        print(f"Notebook     : {notebook_title}")
        print(f"Google News  : {gnews_display}")
        print(f"Reddit       : {_format_reddit_summary(reddit_res)}")
        print(
            f"Routing plan : {len(routing.direct_urls)} PASS, {len(routing.dl_urls)} DL (PDF), "
            f"{len(routing.unknown_urls)} UNKNOWN (Playwright+Gemini), {len(routing.dropped)} dropped"
        )
        if enrichment is not None and enrichment.total_added > 0:
            print(f"URLs added   : {enrichment.total_added} (via Google News + Ollama)")
            for idx, arts in enrichment.added_by_block.items():
                topic_label = parsed.blocks[idx].label if idx < len(parsed.blocks) else f"block #{idx}"
                for art in arts:
                    print(f"  [{topic_label}] {art.url} ({art.title})")
        if routing.resolved:
            print(f"URLs resolved: {len(routing.resolved)}")
            for orig, target in routing.resolved:
                print(f"  {orig} -> {target}")
        if routing.dropped:
            print(f"URLs dropped : {len(routing.dropped)}")
            for orig, reason in routing.dropped:
                print(f"  {orig} ({reason})")
        if pre_dropped_topics:
            print(f"Topics pruned: {len(pre_dropped_topics)} (all URLs blocked/unresolved)")
            for topic in pre_dropped_topics:
                print(f"  - {topic.label}")
        if parsed.excluded_note:
            print(f"Final note   : EXCLUDED -> {parsed.excluded_note}")
        else:
            status_msg = "none detected" if args.exclude_final_note else "kept (--no-exclude-final-note)"
            print(f"Final note   : {status_msg}")

        if not routing.active_urls and not reddit_threads:
            err_msg = "No usable URLs or Reddit threads remain after routing/filtering."
            print(f"Error: {err_msg}", file=sys.stderr)
            status_reporter.update(stage="failed", stage_label="Failed", error=err_msg)
            return 1

        print("\n--- Routed Source URLs ---")
        idx = 1
        for url in routing.direct_urls:
            print(f"{idx:2d}. [PASS]    {url}")
            idx += 1
        for url in routing.dl_urls:
            print(f"{idx:2d}. [DL->PDF] {url}")
            idx += 1
        for url in routing.unknown_urls:
            print(f"{idx:2d}. [UNKNOWN] {url}")
            idx += 1
        if reddit_threads:
            reddit_title, reddit_content = render_combined_reddit_source(
                reddit_threads,
                digest_title=notebook_title,
            )
            print(
                f"\n--- Unified Reddit Discussion Source ({reddit_title}, {len(reddit_content):,} chars) ---"
            )
            for r_idx, rt in enumerate(reddit_threads, start=1):
                print(
                    f"{r_idx:2d}. [THREAD]  {rt.source_title} "
                    f"({len(rt.comments)} extracted comments)"
                )
        print("\n--- Audio Overview Prompt ---")
        print(dry_audio_prompt)

        if active_notify_config is not None and not web_select_stats.get("ran"):
            dry_target = args.notify_to or active_notify_config.test_recipient
            print("\n--- Dry-Run WhatsApp Notification ---")
            if is_placeholder_recipient(dry_target):
                print(
                    f"[whatsapp] Skipped dry-run ping: set 'test_recipient' in {args.notify_config} "
                    "(or pass --notify-to) to send dry-run notifications to yourself."
                )
            else:
                ok, info = asyncio.run(
                    send_whatsapp_notification(
                        active_notify_config,
                        target_recipient=dry_target,
                        message_override=args.notify_message,
                        title=notebook_title,
                        url="https://notebooklm.google.com/",
                    )
                )
                prefix = "[whatsapp]" if ok else "[whatsapp warning]"
                print(f"{prefix} {info}")
                status_reporter.update(whatsapp_status=info)
        elif windows_notify_enabled and not web_select_stats.get("ran"):
            ok, info = asyncio.run(
                send_windows_notification(
                    "NotebookLM Dry-Run Completed",
                    f"{notebook_title} dry-run preview finished cleanly.",
                )
            )
            prefix = "[windows-notify]" if ok else "[windows-notify warning]"
            print(f"\n--- Dry-Run Windows Notification ---\n{prefix} {info}")
            status_reporter.update(whatsapp_status=info)
        status_reporter.update(
            stage="completed",
            stage_label="Dry Run Completed",
            detail="Dry-run preview finished cleanly without touching NotebookLM.",
            notebook_title=notebook_title,
            source_summary=(
                f"{len(routing.direct_urls)} PASS, {len(routing.dl_urls)} DL, "
                f"{len(routing.unknown_urls)} UNKNOWN"
                + (f", 1 unified Reddit ({len(reddit_threads)} threads)" if reddit_threads else "")
            ),
        )
        return 0

    should_download = bool(args.download or args.output)
    should_wait = bool(args.wait or should_download)

    async def _run_pipeline() -> int:
        nonlocal parsed
        if args.resume:
            pre_routing = RoutingResult(
                resolved=snapshot_pre_resolved,
                dropped=snapshot_pre_dropped,
            )
            enrichment = None
            sparse_topics: list[SparseTopicQuery] = []
            reddit_res: RedditEnrichmentResult | None = None

            if resume_stage in ("grouped", "translated"):
                try:
                    sel_result = await _run_web_select_stage(
                        stage_override=resume_stage,
                        initial_topics=resumed_topics,
                        initial_pre_routing=pre_routing,
                        initial_excluded_note=resumed_excluded_note,
                        initial_gnews_note=resumed_gnews_note,
                        initial_dashboard_count=resumed_dashboard_count,
                    )
                except RuntimeError as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                    status_reporter.update(stage="failed", stage_label="Failed", error=str(exc))
                    return 1
                if sel_result is None:
                    print("[web-select] No topics selected (timed out or cancelled). Exiting.")
                    status_reporter.update(
                        stage="cancelled",
                        stage_label="Cancelled",
                        detail="No topics selected.",
                    )
                    return 0
                parsed, pre_routing = sel_result
                try:
                    save_stage_checkpoint(
                        "selected",
                        snapshot_path=effective_snapshot_file,
                        checkpoints_dir=checkpoints_dir,
                        parsed=parsed,
                        source_label=source_label,
                        notebook_title=notebook_title,
                        pre_resolved=pre_routing.resolved,
                        pre_dropped=pre_routing.dropped,
                    )
                except Exception as exc:
                    print(f"[checkpoint warning] Could not save selected checkpoint: {exc}")

            if resume_stage in ("grouped", "translated", "selected"):
                status_reporter.update(
                    stage="matching_reddit",
                    stage_label="Reddit Discussions",
                    detail="Sweeping subreddits & matching discussions via Ollama...",
                    notebook_title=notebook_title,
                )
                parsed, reddit_res = await _maybe_enrich_reddit_discussions(parsed)
                try:
                    save_stage_checkpoint(
                        "reddit_enriched",
                        snapshot_path=effective_snapshot_file,
                        checkpoints_dir=checkpoints_dir,
                        parsed=parsed,
                        source_label=source_label,
                        notebook_title=notebook_title,
                        pre_resolved=pre_routing.resolved,
                        pre_dropped=pre_routing.dropped,
                    )
                except Exception as exc:
                    print(f"[checkpoint warning] Could not save reddit checkpoint: {exc}")
        elif args.web_select:
            try:
                sel_result = await _run_web_select_stage(reused_cache=reused_grouped_cache)
            except RuntimeError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                status_reporter.update(stage="failed", stage_label="Failed", error=str(exc))
                return 1
            if sel_result is None:
                print("[web-select] No topics selected (timed out or cancelled). Exiting.")
                status_reporter.update(
                    stage="cancelled",
                    stage_label="Cancelled",
                    detail="No topics selected.",
                )
                return 0
            parsed, pre_routing = sel_result
            enrichment = None
            sparse_topics = []
            try:
                save_stage_checkpoint(
                    "selected",
                    snapshot_path=effective_snapshot_file,
                    checkpoints_dir=checkpoints_dir,
                    parsed=parsed,
                    source_label=source_label,
                    notebook_title=notebook_title,
                    pre_resolved=pre_routing.resolved,
                    pre_dropped=pre_routing.dropped,
                )
            except Exception as exc:
                print(f"[snapshot warning] Could not save selected checkpoint: {exc}")
            status_reporter.update(
                stage="matching_reddit",
                stage_label="Reddit Discussions",
                detail="Sweeping subreddits & matching discussions via Ollama...",
                notebook_title=notebook_title,
            )
            parsed, reddit_res = await _maybe_enrich_reddit_discussions(parsed)
            try:
                save_stage_checkpoint(
                    "reddit_enriched",
                    snapshot_path=effective_snapshot_file,
                    checkpoints_dir=checkpoints_dir,
                    parsed=parsed,
                    source_label=source_label,
                    notebook_title=notebook_title,
                    pre_resolved=pre_routing.resolved,
                    pre_dropped=pre_routing.dropped,
                )
            except Exception as exc:
                print(f"[snapshot warning] Could not update reddit checkpoint: {exc}")
        else:
            pre_routing = await route_urls_with_rules(
                parsed.urls,
                rule_store=rule_store,
                extra_blocked_domains=extra_blocked,
                resolve_special=args.resolve_urls,
                run_classification=False,
                dl_enabled=args.dl_fallback,
            )
            parsed = remap_digest_urls(parsed, pre_routing.url_map)
            status_reporter.update(
                stage="scraping_gnews",
                stage_label="Google News",
                detail="Checking Google News for sparse topics...",
                notebook_title=notebook_title,
            )
            parsed, enrichment, sparse_topics = await _maybe_enrich_sparse_topics(parsed)
            try:
                save_stage_checkpoint(
                    "selected",
                    snapshot_path=effective_snapshot_file,
                    checkpoints_dir=checkpoints_dir,
                    parsed=parsed,
                    source_label=source_label,
                    notebook_title=notebook_title,
                    pre_resolved=pre_routing.resolved,
                    pre_dropped=pre_routing.dropped,
                )
            except Exception:
                pass
            status_reporter.update(
                stage="matching_reddit",
                stage_label="Reddit Discussions",
                detail="Sweeping subreddits & matching discussions via Ollama...",
            )
            parsed, reddit_res = await _maybe_enrich_reddit_discussions(parsed)
            try:
                save_stage_checkpoint(
                    "reddit_enriched",
                    snapshot_path=effective_snapshot_file,
                    checkpoints_dir=checkpoints_dir,
                    parsed=parsed,
                    source_label=source_label,
                    notebook_title=notebook_title,
                    pre_resolved=pre_routing.resolved,
                    pre_dropped=pre_routing.dropped,
                )
            except Exception as exc:
                print(f"[snapshot warning] Could not save {effective_snapshot_file.name}: {exc}")

        classifier = GeminiDomainClassifier(model=args.gemini_model) if args.classify else None

        with tempfile.TemporaryDirectory(prefix="notebooklm_dl_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            downloader_ctx = (
                ArticleDownloader(tmp_path)
                if (args.classify or args.dl_fallback)
                else None
            )

            async def _execute_with_downloader(dl: ArticleDownloader | None) -> int:
                nonlocal parsed
                status_reporter.update(
                    stage="routing_sources",
                    stage_label="Routing & Classification",
                    detail="Routing URLs, rendering PDFs, and classifying unknown domains...",
                )
                routing = await route_urls_with_rules(
                    parsed.urls,
                    rule_store=rule_store,
                    extra_blocked_domains=extra_blocked,
                    resolve_special=args.resolve_urls,
                    run_classification=args.classify,
                    dl_enabled=args.dl_fallback,
                    downloader=dl,
                    classifier=classifier,
                )
                routing = _merge_routing_history(pre_routing, routing)
                parsed = remap_digest_urls(parsed, routing.url_map)
                reddit_threads = collect_digest_reddit_threads(parsed)

                gnews_display = (
                    f"grouped {web_select_stats['chosen_count']}/{web_select_stats['total_count']} selectable topic(s) "
                    f"from {web_select_stats['dashboard_count']} dashboard article(s) [{web_select_stats['gnews_note']}]"
                    if web_select_stats.get("ran")
                    else _format_gnews_summary(enrichment, sparse_topics)
                )
                print(f"\nSource input : {source_label}")
                print(f"User Profile : {user_profile.name} (nlm={effective_nlm_profile}, length={effective_audio_length}, lang={effective_language or 'account default'})")
                print(f"Notebook     : {notebook_title}")
                print(f"Google News  : {gnews_display}")
                print(f"Reddit       : {_format_reddit_summary(reddit_res)}")
                print(
                    f"Routed URLs  : {len(routing.direct_urls)} PASS, {len(routing.dl_urls)} DL (PDF), "
                    f"{len(routing.dropped)} dropped"
                )
                if reddit_threads:
                    print(f"Reddit Docs  : 1 unified source ({len(reddit_threads)} thread(s))")
                if enrichment is not None and enrichment.total_added > 0:
                    print(f"URLs added   : {enrichment.total_added} (via Google News + Ollama)")
                    for idx, arts in enrichment.added_by_block.items():
                        topic_label = parsed.blocks[idx].label if idx < len(parsed.blocks) else f"block #{idx}"
                        for art in arts:
                            print(f"  [{topic_label}] {art.url} ({art.title})")
                if routing.resolved:
                    print(f"URLs resolved: {len(routing.resolved)}")
                    for orig, target in routing.resolved:
                        print(f"  {orig} -> {target}")
                if routing.dropped:
                    print(f"URLs dropped : {len(routing.dropped)}")
                    for orig, reason in routing.dropped:
                        print(f"  {orig} ({reason})")
                if parsed.excluded_note:
                    print(f"Final note   : EXCLUDED -> {parsed.excluded_note}")
                else:
                    status_msg = (
                        "none detected"
                        if args.exclude_final_note
                        else "kept (--no-exclude-final-note)"
                    )
                    print(f"Final note   : {status_msg}")

                if not routing.active_urls and not reddit_threads:
                    err_msg = "No usable URLs or Reddit threads remain after routing/classification."
                    print(
                        f"Error: {err_msg}",
                        file=sys.stderr,
                    )
                    status_reporter.update(stage="failed", stage_label="Failed", error=err_msg)
                    return 1

                await run_notebooklm(
                    parsed,
                    routing=routing,
                    rule_store=rule_store,
                    reclassify_threshold=args.reclassify_threshold,
                    downloader=dl,
                    classifier=classifier,
                    run_classification=args.classify,
                    dl_enabled=args.dl_fallback,
                    title=args.title,
                    notebook_id=args.notebook_id,
                    profile=effective_nlm_profile,
                    audio_format_name=args.audio_format,
                    audio_length_name=effective_audio_length,
                    language=effective_language,
                    wait_for_audio=should_wait,
                    download=should_download,
                    output_path=args.output,
                    source_timeout=args.source_timeout,
                    audio_timeout=args.audio_timeout,
                    notify_config=active_notify_config,
                    notify_recipient=args.notify_to,
                    notify_message=args.notify_message,
                    windows_notify=windows_notify_enabled,
                    drop_empty_topics=args.drop_empty_topics,
                    max_long_topics=args.long_max_topics,
                    max_long_reddit_topics=args.long_max_reddit_topics,
                    auto_login=args.auto_login,
                    status_reporter=status_reporter,
                )
                return 0

            if downloader_ctx is not None:
                async with downloader_ctx as dl:
                    return await _execute_with_downloader(dl)
            return await _execute_with_downloader(None)

    return asyncio.run(_run_pipeline())


if __name__ == "__main__":
    raise SystemExit(main())
