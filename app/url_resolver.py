"""Fast 2-tier resolution of Google News redirect links (`news.google.com/read/...` and `/articles/...`)."""

from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import urlparse


def is_google_news_url(url: str) -> bool:
    """Return True if `url` is a Google News redirect/read/article wrapper URL."""
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        return host == "news.google.com" or host.endswith(".news.google.com")
    except Exception:
        return False


def is_unresolved_wrapper(url: str) -> bool:
    """Return True if `url` is still stuck on a Google News or consent wrapper page."""
    try:
        host = (urlparse(url).hostname or "").lower()
        return (
            host == "news.google.com"
            or host.endswith(".news.google.com")
            or host == "consent.google.com"
            or host == "consent.yahoo.com"
        )
    except Exception:
        return True


def decode_google_news_url_sync(url: str, *, interval: float = 0.05) -> str | None:
    """Decode a Google News URL via `googlenewsdecoder` (fast HTTP/batchexecute RPC)."""
    if not is_google_news_url(url):
        return url
    try:
        from googlenewsdecoder import gnewsdecoder

        result = gnewsdecoder(url, interval=interval)
        if isinstance(result, dict) and result.get("status") and result.get("decoded_url"):
            decoded = str(result["decoded_url"]).strip()
            if decoded and not is_google_news_url(decoded):
                return decoded
    except Exception:
        return None
    return None


async def resolve_google_news_urls(
    urls: list[str],
    *,
    playwright_context: Any = None,
    decode_concurrency: int = 6,
    browser_concurrency: int = 4,
    timeout_ms: int = 8000,
) -> dict[str, str | None]:
    """Resolve a list of Google News URLs in parallel (Tier 1 HTTP decode -> Tier 2 Playwright)."""
    unique_urls = list(dict.fromkeys(urls))
    resolved: dict[str, str | None] = {}

    # Tier 1: Fast HTTP/RPC decoding.
    decode_sem = asyncio.Semaphore(decode_concurrency)

    async def _tier1(u: str) -> tuple[str, str | None]:
        if not is_google_news_url(u):
            return (u, u)
        async with decode_sem:
            dec = await asyncio.to_thread(decode_google_news_url_sync, u)
            return (u, dec if (dec and not is_unresolved_wrapper(dec)) else None)

    tier1_results = await asyncio.gather(*(_tier1(u) for u in unique_urls))
    needs_browser: list[str] = []
    for orig, dec in tier1_results:
        if dec is not None:
            resolved[orig] = dec
        else:
            resolved[orig] = None
            needs_browser.append(orig)

    # Tier 2: Playwright redirect fallback for links Tier 1 couldn't decode.
    if needs_browser and playwright_context is not None:
        browser_sem = asyncio.Semaphore(browser_concurrency)

        async def _tier2(u: str) -> tuple[str, str | None]:
            async with browser_sem:
                page = None
                try:
                    page = await playwright_context.new_page()
                    await page.route(
                        "**/*.{png,jpg,jpeg,gif,webp,svg,mp4,webm,woff,woff2,ttf,css}",
                        lambda route: route.abort(),
                    )
                    try:
                        await page.goto(u, wait_until="commit", timeout=timeout_ms)
                    except Exception:
                        pass
                    deadline = asyncio.get_running_loop().time() + (timeout_ms / 1000.0)
                    final_url = page.url
                    while asyncio.get_running_loop().time() < deadline:
                        current = page.url
                        if current and current != "about:blank" and not is_google_news_url(current):
                            final_url = current
                            break
                        await page.wait_for_timeout(120)
                    if is_unresolved_wrapper(final_url):
                        try:
                            await page.wait_for_load_state("domcontentloaded", timeout=2500)
                            if page.url and not is_unresolved_wrapper(page.url):
                                final_url = page.url
                        except Exception:
                            pass
                    return (
                        u,
                        final_url if (final_url and not is_unresolved_wrapper(final_url)) else None,
                    )
                except Exception:
                    return (u, None)
                finally:
                    if page is not None:
                        try:
                            await page.close()
                        except Exception:
                            pass

        tier2_results = await asyncio.gather(*(_tier2(u) for u in needs_browser))
        for orig, final_url in tier2_results:
            resolved[orig] = final_url

    return resolved
