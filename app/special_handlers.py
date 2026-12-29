"""Registry of custom handlers for SPECIAL domains (e.g. jewishrhody.com)."""

from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Awaitable, Callable
from urllib.parse import urljoin, urlparse

import httpx


HTTP_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


@dataclass(frozen=True)
class SpecialHandlerResult:
    """Output returned by a SPECIAL domain handler."""

    resolved_urls: list[str]
    note: str = ""


def _clean_url(url: str) -> str:
    cleaned = url.strip()
    while cleaned and cleaned[-1] in ".,;:!?":
        cleaned = cleaned[:-1]
    while cleaned.endswith(")") and cleaned.count(")") > cleaned.count("("):
        cleaned = cleaned[:-1]
    return cleaned


class _ContinuationLinkParser(HTMLParser):
    """Extract syndication target links (e.g. `a.continuation-link`) from HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.continuation_links: list[str] = []
        self.text_matched_links: list[str] = []
        self._current_href: str | None = None
        self._current_is_continuation = False
        self._current_text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        href = attr_map.get("href", "").strip()
        if not href:
            return
        classes = set(attr_map.get("class", "").lower().split())
        self._current_href = href
        self._current_is_continuation = "continuation-link" in classes
        self._current_text_parts = []

    def handle_data(self, data: str) -> None:
        if self._current_href is not None:
            self._current_text_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() != "a" or self._current_href is None:
            return
        href = self._current_href
        text = " ".join("".join(self._current_text_parts).split()).lower()
        if self._current_is_continuation:
            self.continuation_links.append(href)
        elif (
            "continue reading" in text
            or "read more at" in text
            or "read full story" in text
            or "read the full" in text
        ):
            self.text_matched_links.append(href)
        self._current_href = None
        self._current_is_continuation = False
        self._current_text_parts = []


def extract_syndicated_target_url(html_text: str, source_url: str) -> str | None:
    """Return the external target article URL from a syndication page (e.g. jewishrhody.com)."""
    parser = _ContinuationLinkParser()
    parser.feed(html_text)
    parser.close()

    source_host = (urlparse(source_url).hostname or "").lower()
    for candidate in parser.continuation_links + parser.text_matched_links:
        resolved = urljoin(source_url, candidate).strip()
        parsed = urlparse(resolved)
        if parsed.scheme not in ("http", "https"):
            continue
        target_host = (parsed.hostname or "").lower()
        if not target_host or target_host == source_host:
            continue
        return _clean_url(resolved)
    return None


async def resolve_jewishrhody(
    url: str,
    http_client: httpx.AsyncClient,
    *,
    fetch_html: Callable[[str], Awaitable[str]] | None = None,
) -> SpecialHandlerResult:
    """Resolve a jewishrhody.com syndication stub to its external publisher URL."""
    if fetch_html is not None:
        html_text = await fetch_html(url)
    else:
        response = await http_client.get(url)
        response.raise_for_status()
        html_text = response.text

    target = extract_syndicated_target_url(html_text, url)
    if not target:
        return SpecialHandlerResult(
            resolved_urls=[],
            note="no target article link found on jewishrhody.com page",
        )
    return SpecialHandlerResult(
        resolved_urls=[target],
        note=f"resolved via continuation-link -> {target}",
    )


SpecialHandlerFn = Callable[..., Awaitable[SpecialHandlerResult]]

_SOCIAL_HOSTS: frozenset[str] = frozenset(
    {
        "x.com",
        "twitter.com",
        "t.co",
        "facebook.com",
        "fb.com",
        "instagram.com",
        "youtube.com",
        "youtu.be",
        "reddit.com",
        "linkedin.com",
        "threads.net",
        "bsky.app",
        "tiktok.com",
        "mastodon.social",
    }
)

_READ_MORE_TEXT_PHRASES: tuple[str, ...] = (
    "read more",
    "read full",
    "read the full",
    "continue reading",
    "view full article",
)


def _is_social_host(host: str) -> bool:
    norm = host.strip().lower().rstrip(".")
    return any(norm == social or norm.endswith(f".{social}") for social in _SOCIAL_HOSTS)


class _DiggLinkParser(HTMLParser):
    """Extract outbound article candidates from a Digg story/report page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.explicit_read_more: list[str] = []
        self.source_links: list[str] = []
        self.other_links: list[str] = []
        self._current_href: str | None = None
        self._current_classes: set[str] = set()
        self._current_text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        href = attr_map.get("href", "").strip()
        if not href:
            return
        self._current_href = href
        self._current_classes = set(attr_map.get("class", "").lower().split())
        self._current_text_parts = []

    def handle_data(self, data: str) -> None:
        if self._current_href is not None:
            self._current_text_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() != "a" or self._current_href is None:
            return
        href = self._current_href
        text = " ".join("".join(self._current_text_parts).split()).lower()
        classes = self._current_classes

        if "continuation-link" in classes or any(p in text for p in _READ_MORE_TEXT_PHRASES):
            self.explicit_read_more.append(href)
        elif (
            "text-link-always" in classes
            or "group/item" in classes
            or text == "source"
        ):
            self.source_links.append(href)
        else:
            self.other_links.append(href)

        self._current_href = None
        self._current_classes = set()
        self._current_text_parts = []


def _filter_external_digg_urls(raw_urls: list[str], source_url: str) -> list[str]:
    source_host = (urlparse(source_url).hostname or "").lower().rstrip(".")
    out: list[str] = []
    for candidate in raw_urls:
        resolved = _clean_url(urljoin(source_url, candidate).strip())
        parsed = urlparse(resolved)
        if parsed.scheme not in ("http", "https"):
            continue
        target_host = (parsed.hostname or "").lower().rstrip(".")
        if not target_host:
            continue
        if target_host == source_host or target_host == "digg.com" or target_host.endswith(".digg.com"):
            continue
        if _is_social_host(target_host):
            continue
        out.append(resolved)
    return out


def extract_digg_target_urls(html_text: str, source_url: str) -> list[str]:
    """Return ranked external publisher article URLs referenced on a Digg story page."""
    parser = _DiggLinkParser()
    parser.feed(html_text)
    parser.close()

    ordered: list[str] = []
    seen: set[str] = set()

    for url in _filter_external_digg_urls(parser.explicit_read_more, source_url):
        if url not in seen:
            seen.add(url)
            ordered.append(url)

    pool = _filter_external_digg_urls(parser.source_links, source_url)
    if not pool:
        pool = _filter_external_digg_urls(parser.other_links, source_url)

    counts: dict[str, int] = {}
    first_idx: dict[str, int] = {}
    for idx, url in enumerate(pool):
        counts[url] = counts.get(url, 0) + 1
        first_idx.setdefault(url, idx)

    ranked_pool = sorted(
        first_idx.keys(),
        key=lambda u: (
            not bool(urlparse(u).path.strip("/")),
            -counts[u],
            first_idx[u],
        ),
    )
    for url in ranked_pool:
        if url not in seen:
            seen.add(url)
            ordered.append(url)

    return ordered


async def resolve_digg(
    url: str,
    http_client: httpx.AsyncClient,
    *,
    fetch_html: Callable[[str], Awaitable[str]] | None = None,
) -> SpecialHandlerResult:
    """Resolve a digg.com aggregator story page to the primary original publisher article URL."""
    if fetch_html is not None:
        html_text = await fetch_html(url)
    else:
        response = await http_client.get(url)
        response.raise_for_status()
        html_text = response.text

    targets = extract_digg_target_urls(html_text, url)
    if not targets:
        return SpecialHandlerResult(
            resolved_urls=[],
            note="no external publisher article link found on digg.com page",
        )
    return SpecialHandlerResult(
        resolved_urls=targets,
        note=f"resolved digg story -> {targets[0]}",
    )


# Map of function name (stored in domain_rules.json under `function`) -> async handler.
SPECIAL_HANDLERS: dict[str, SpecialHandlerFn] = {
    "resolve_jewishrhody": resolve_jewishrhody,
    "resolve_digg": resolve_digg,
}
