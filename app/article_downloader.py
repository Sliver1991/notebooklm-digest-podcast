"""Playwright Chromium article downloader with bounded anti-infinite-scroll PDF rendering."""

from __future__ import annotations

import asyncio
import hashlib
import html as html_lib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


HTTP_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

_BLOCKED_WIDGET_URL_RE = re.compile(
    r"https?://(?:[^/]+\.)?(?:taboola|outbrain)\.com/",
    re.IGNORECASE,
)
_EXTERNAL_HTTP_RE = re.compile(r"^https?://", re.IGNORECASE)


@dataclass(frozen=True)
class OutboundLink:
    """An external link extracted from the rendered page body."""

    text: str
    href: str
    css_class: str = ""


@dataclass(frozen=True)
class DownloadedArticle:
    """Result of downloading and rendering a web article to PDF via Playwright."""

    url: str
    final_url: str
    http_status: int | None
    title: str
    pdf_path: Path | None
    classify_pdf_path: Path | None = None
    word_count: int = 0
    text_excerpt: str = ""
    external_links: tuple[OutboundLink, ...] = ()
    scroll_steps: int = 0
    scroll_stop_reason: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.pdf_path is not None and self.pdf_path.exists()


# JS snippet: identify and tag the primary article container before scrolling.
_TAG_PRIMARY_JS = r"""
() => {
  const articles = Array.from(document.querySelectorAll('article'));
  let primary = null;
  let bestLen = -1;
  for (const el of articles) {
    const rect = el.getBoundingClientRect();
    const len = (el.innerText || '').trim().length;
    if (rect.height > 80 && len > bestLen) {
      bestLen = len;
      primary = el;
    }
  }
  if (!primary) {
    primary = document.querySelector('main, [role="main"], .article-body, .story-body, #main-content');
  }
  if (primary) {
    primary.setAttribute('data-nlm-primary', '1');
  }
  const rect = primary ? primary.getBoundingClientRect() : null;
  return {
    pathname: window.location.pathname,
    articleCount: articles.length,
    hasPrimary: Boolean(primary),
    primaryBottom: rect ? rect.bottom + window.scrollY : null,
    primaryTextLen: primary ? (primary.innerText || '').trim().length : (document.body ? (document.body.innerText || '').trim().length : 0),
    viewportHeight: window.innerHeight,
  };
}
"""

# JS snippet: inspect current scroll state to detect infinite-scroll triggers.
_CHECK_SCROLL_STATE_JS = r"""
() => {
  const primary = document.querySelector('[data-nlm-primary="1"]');
  const articles = document.querySelectorAll('article');
  const rect = primary ? primary.getBoundingClientRect() : null;
  return {
    pathname: window.location.pathname,
    articleCount: articles.length,
    scrollY: window.scrollY,
    scrollHeight: document.documentElement ? document.documentElement.scrollHeight : 0,
    viewportHeight: window.innerHeight,
    primaryBottomInViewport: rect ? rect.bottom : null,
    primaryBottomAbs: rect ? rect.bottom + window.scrollY : null,
    primaryTextLen: primary ? (primary.innerText || '').trim().length : (document.body ? (document.body.innerText || '').trim().length : 0),
  };
}
"""

# JS snippet: extract page title, excerpt, word count, and candidate outbound links.
_EXTRACT_METADATA_JS = r"""
(sourceHost) => {
  const primary = document.querySelector('[data-nlm-primary="1"]') || document.querySelector('article, main, [role="main"]') || document.body;
  const rawText = primary ? (primary.innerText || '') : '';
  const cleanedText = rawText.replace(/\s+/g, ' ').trim();
  const words = cleanedText ? cleanedText.split(' ').length : 0;

  const links = [];
  const seen = new Set();
  const scope = primary || document;
  for (const a of scope.querySelectorAll('a[href]')) {
    const href = (a.href || '').trim();
    if (!href.startsWith('http://') && !href.startsWith('https://')) continue;
    let host = '';
    try { host = new URL(href).hostname.toLowerCase(); } catch { continue; }
    if (!host || host === sourceHost || host.endsWith('.' + sourceHost)) continue;
    if (seen.has(href)) continue;
    seen.add(href);
    const text = (a.innerText || a.textContent || '').replace(/\s+/g, ' ').trim().slice(0, 140);
    const cssClass = (typeof a.className === 'string' ? a.className : '').trim().slice(0, 120);
    links.push({ text, href, css_class: cssClass });
    if (links.length >= 25) break;
  }

  return {
    title: (document.title || '').trim(),
    wordCount: words,
    textExcerpt: cleanedText.slice(0, 2500),
    externalLinks: links,
  };
}
"""

# JS snippet: strip infinite-scroll sibling articles and noisy page chrome before clean PDF render.
_SANITIZE_DOM_JS = r"""
() => {
  const primary = document.querySelector('[data-nlm-primary="1"]');

  // If the primary container is an <article>, remove any additional <article> siblings loaded by infinite scroll.
  if (primary && primary.tagName.toLowerCase() === 'article') {
    for (const art of Array.from(document.querySelectorAll('article'))) {
      if (art !== primary && !primary.contains(art) && !art.contains(primary)) {
        art.remove();
      }
    }
  }

  // Remove standard non-article chrome (never removing primary or its ancestors).
  const selectors = [
    'nav',
    'footer',
    'aside',
    '[role="navigation"]',
    '[role="banner"]',
    '[role="contentinfo"]',
    'iframe[src*="doubleclick"]',
    'iframe[src*="googlesyndication"]',
    'iframe[id*="google_ads"]',
    '[class*="cookie-banner"]',
    '[class*="cookie-consent"]',
    '[id*="onetrust"]',
    '[class*="newsletter-signup"]',
    '[class*="related-articles"]',
    '[class*="recommended-stories"]',
    '[class*="more-stories"]',
    '[class*="taboola"]',
    '[class*="outbrain"]',
  ];
  for (const sel of selectors) {
    for (const el of Array.from(document.querySelectorAll(sel))) {
      if (primary && (el === primary || el.contains(primary))) continue;
      el.remove();
    }
  }

  // Neutralize fixed/sticky floating bars that overlap text across every printed PDF page.
  for (const el of Array.from(document.querySelectorAll('*'))) {
    if (primary && (el === primary || el.contains(primary))) continue;
    const style = window.getComputedStyle(el);
    if (style.position === 'fixed' || style.position === 'sticky') {
      el.style.setProperty('position', 'static', 'important');
    }
  }
}
"""


# JS snippet: extract clean reader-mode HTML from the primary article container after DOM cleanup.
_EXTRACT_READER_HTML_JS = r"""
() => {
  const primary = document.querySelector('[data-nlm-primary="1"]') || document.querySelector('article, main, [role="main"]') || document.body;
  if (!primary) return { title: document.title || '', bodyHtml: '' };

  const clone = primary.cloneNode(true);
  // Strip noisy non-content elements inside the article clone.
  const dropSelectors = [
    'script', 'style', 'noscript', 'iframe', 'svg', 'canvas', 'video', 'audio', 'form', 'button',
    'nav', 'footer', 'aside',
    '[role="navigation"]', '[role="banner"]', '[role="contentinfo"]', '[role="complementary"]',
    '#didomi-host', '[id*="didomi"]', '[class*="didomi"]',
    '[id*="onetrust"]', '[id*="sp_message"]', '[class*="cookie"]', '[class*="consent"]',
    '[class*="newsletter"]', '[class*="related"]', '[class*="recommended"]',
    '[class*="share"]', '[class*="social"]', '[class*="advertisement"]', '[class*="ad-"]',
    '[class*="taboola"]', '[class*="outbrain"]',
  ];
  for (const sel of dropSelectors) {
    for (const el of Array.from(clone.querySelectorAll(sel))) {
      el.remove();
    }
  }
  // Remove inline images/figures that bloat PDFs or break PDF text extraction.
  for (const img of Array.from(clone.querySelectorAll('img, picture, source, figure > figcaption + *'))) {
    img.remove();
  }
  // Remove additional nested/sibling <article> elements if any remain.
  if (clone.tagName.toLowerCase() === 'article') {
    for (const nested of Array.from(clone.querySelectorAll('article'))) {
      nested.remove();
    }
  }

  const h1 = document.querySelector('h1');
  const title = (h1 && h1.innerText ? h1.innerText.trim() : '') || (document.title || '').trim();
  return {
    title,
    bodyHtml: clone.innerHTML || '',
    textLen: (clone.innerText || '').trim().length,
  };
}
"""


def _build_reader_pdf_html(title: str, url: str, body_html: str) -> str:
    safe_title = html_lib.escape(title or "Article")
    safe_url = html_lib.escape(url)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{safe_title}</title>
<style>
  body {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 11.5pt;
    line-height: 1.55;
    color: #111;
    max-width: 720px;
    margin: 0 auto;
    padding: 0;
  }}
  header.nlm-header {{
    border-bottom: 1px solid #ccc;
    margin-bottom: 16px;
    padding-bottom: 10px;
  }}
  header.nlm-header h1 {{
    font-size: 18pt;
    line-height: 1.25;
    margin: 0 0 6px 0;
  }}
  header.nlm-header .nlm-source {{
    font-family: Arial, sans-serif;
    font-size: 9pt;
    color: #555;
    word-break: break-all;
  }}
  h1, h2, h3, h4 {{ font-family: Arial, sans-serif; margin-top: 16px; margin-bottom: 8px; }}
  p {{ margin: 0 0 10px 0; }}
  blockquote {{ border-left: 3px solid #999; margin: 10px 0; padding-left: 12px; color: #333; }}
  table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 10pt; }}
  th, td {{ border: 1px solid #ccc; padding: 6px; text-align: left; }}
  a {{ color: #111; text-decoration: none; }}
</style>
</head>
<body>
  <header class="nlm-header">
    <h1>{safe_title}</h1>
    <div class="nlm-source">Source: {safe_url}</div>
  </header>
  <main>
    {body_html}
  </main>
</body>
</html>
"""


def _safe_pdf_stem(url: str) -> str:
    parsed = urlparse(url)
    host = re.sub(r"[^A-Za-z0-9.-]+", "_", (parsed.hostname or "article").lower()).strip("_")
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:10]
    return f"{host}_{digest}"


def should_stop_scroll(
    *,
    initial_pathname: str,
    initial_article_count: int,
    current_pathname: str,
    current_article_count: int,
    primary_bottom_in_viewport: float | None,
    viewport_height: int,
    scroll_y: float,
    prev_scroll_y: float,
    text_growth: int,
    stagnant_steps: int,
) -> str | None:
    """Pure decision helper for bounded anti-infinite-scroll stop guards."""
    if current_pathname != initial_pathname:
        return "url_changed"
    if initial_article_count >= 1 and current_article_count > initial_article_count:
        return "new_article_appended"
    if primary_bottom_in_viewport is not None and scroll_y > 0 and primary_bottom_in_viewport <= viewport_height + 100:
        return "reached_article_end"
    if scroll_y <= prev_scroll_y:
        return "scroll_bottom_reached"
    if stagnant_steps >= 2 and text_growth < 150:
        return "content_stabilized"
    return None


class ArticleDownloader:
    """Shared Playwright Chromium downloader for converting web articles to clean PDFs."""

    def __init__(
        self,
        output_dir: Path,
        *,
        page_timeout_ms: int = 25000,
        total_timeout_s: float = 45.0,
        pdf_timeout_s: float = 15.0,
        max_scroll_steps: int = 12,
        scroll_step_px: int = 700,
        max_scroll_px: int = 10000,
        scroll_settle_ms: int = 350,
    ) -> None:
        self.output_dir = output_dir
        self.page_timeout_ms = page_timeout_ms
        self.total_timeout_s = float(total_timeout_s)
        self.pdf_timeout_s = float(pdf_timeout_s)
        self.max_scroll_steps = max_scroll_steps
        self.scroll_step_px = scroll_step_px
        self.max_scroll_px = max_scroll_px
        self.scroll_settle_ms = scroll_settle_ms
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None

    async def __aenter__(self) -> "ArticleDownloader":
        from playwright.async_api import async_playwright

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(
            headless=True,
            args=["--disable-http2"],
        )
        self._context = await self._browser.new_context(
            user_agent=HTTP_USER_AGENT,
            viewport={"width": 1280, "height": 900},
            locale="en-US",
        )
        await self._context.route(_BLOCKED_WIDGET_URL_RE, lambda route: route.abort())
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for obj, method_name in (
            (self._context, "close"),
            (self._browser, "close"),
            (self._pw, "stop"),
        ):
            if obj is not None:
                try:
                    await asyncio.wait_for(getattr(obj, method_name)(), timeout=5.0)
                except Exception:
                    pass
        self._context = None
        self._browser = None
        self._pw = None

    async def _download_article_inner(
        self,
        page: Any,
        url: str,
        clean_pdf_path: Path,
        classify_pdf_path: Path | None,
    ) -> DownloadedArticle:
        response = await page.goto(url, wait_until="domcontentloaded", timeout=self.page_timeout_ms)
        http_status = response.status if response is not None else None
        # Let initial client-side hydration settle briefly without hanging on endless ad trackers.
        try:
            await page.wait_for_load_state("networkidle", timeout=5000)
        except Exception:
            await page.wait_for_timeout(1200)

        initial = await page.evaluate(_TAG_PRIMARY_JS)
        initial_pathname = str(initial.get("pathname") or "")
        initial_article_count = int(initial.get("articleCount") or 0)
        prev_text_len = int(initial.get("primaryTextLen") or 0)

        steps_taken = 0
        stagnant_steps = 0
        stop_reason = "max_steps"
        prev_scroll_y = 0.0

        for step in range(1, self.max_scroll_steps + 1):
            target_y = min(step * self.scroll_step_px, self.max_scroll_px)
            await page.evaluate("(y) => window.scrollTo(0, y)", target_y)
            await page.wait_for_timeout(self.scroll_settle_ms)

            state = await page.evaluate(_CHECK_SCROLL_STATE_JS)
            steps_taken = step
            cur_text_len = int(state.get("primaryTextLen") or 0)
            text_growth = max(0, cur_text_len - prev_text_len)
            if text_growth < 150:
                stagnant_steps += 1
            else:
                stagnant_steps = 0
            prev_text_len = cur_text_len

            reason = should_stop_scroll(
                initial_pathname=initial_pathname,
                initial_article_count=initial_article_count,
                current_pathname=str(state.get("pathname") or ""),
                current_article_count=int(state.get("articleCount") or 0),
                primary_bottom_in_viewport=state.get("primaryBottomInViewport"),
                viewport_height=int(state.get("viewportHeight") or 900),
                scroll_y=float(state.get("scrollY") or 0.0),
                prev_scroll_y=prev_scroll_y,
                text_growth=text_growth,
                stagnant_steps=stagnant_steps,
            )
            prev_scroll_y = float(state.get("scrollY") or 0.0)
            if reason is not None:
                stop_reason = reason
                break
            if target_y >= self.max_scroll_px:
                stop_reason = "max_scroll_px"
                break

        await page.evaluate("() => window.scrollTo(0, 0)")
        await page.wait_for_timeout(150)

        source_host = (urlparse(page.url).hostname or "").lower()
        meta = await page.evaluate(_EXTRACT_METADATA_JS, source_host)
        ext_links = tuple(
            OutboundLink(
                text=str(item.get("text", "")),
                href=str(item.get("href", "")),
                css_class=str(item.get("css_class", "")),
            )
            for item in (meta.get("externalLinks") or [])
            if item.get("href")
        )

        # Capture raw visual PDF (capped to first 10 pages) BEFORE stripping overlays so Gemini sees paywalls/CAPTCHAs.
        if classify_pdf_path is not None:
            try:
                await asyncio.wait_for(
                    page.pdf(
                        path=str(classify_pdf_path),
                        format="A4",
                        print_background=True,
                        page_ranges="1-10",
                    ),
                    timeout=self.pdf_timeout_s,
                )
            except (asyncio.TimeoutError, Exception) as pdf_exc:
                print(
                    f"    [classify] Raw PDF print failed/timed out ({type(pdf_exc).__name__}); "
                    "continuing with reader PDF/text..."
                )
                classify_pdf_path = None

        # Strip infinite-scroll sibling articles and chrome, then render a clean reader-mode PDF for NotebookLM.
        await page.evaluate(_SANITIZE_DOM_JS)
        reader = await page.evaluate(_EXTRACT_READER_HTML_JS)
        reader_html = str(reader.get("bodyHtml") or "")
        reader_title = str(reader.get("title") or meta.get("title") or "").strip()
        reader_text_len = int(reader.get("textLen") or 0)

        if reader_html and reader_text_len >= 120:
            reader_page = await self._context.new_page()
            try:
                # Abort external HTTP requests in reader HTML so external fonts/assets cannot hang printToPDF.
                try:
                    await reader_page.route(_EXTERNAL_HTTP_RE, lambda route: route.abort())
                except Exception:
                    pass
                await asyncio.wait_for(
                    reader_page.set_content(
                        _build_reader_pdf_html(reader_title, page.url, reader_html),
                        wait_until="domcontentloaded",
                    ),
                    timeout=self.pdf_timeout_s,
                )
                await asyncio.wait_for(
                    reader_page.pdf(
                        path=str(clean_pdf_path),
                        format="A4",
                        print_background=False,
                        margin={"top": "14mm", "bottom": "14mm", "left": "14mm", "right": "14mm"},
                    ),
                    timeout=self.pdf_timeout_s,
                )
            finally:
                try:
                    await asyncio.wait_for(reader_page.close(), timeout=3.0)
                except Exception:
                    pass
        else:
            await asyncio.wait_for(
                page.pdf(
                    path=str(clean_pdf_path),
                    format="A4",
                    print_background=False,
                    margin={"top": "12mm", "bottom": "12mm", "left": "12mm", "right": "12mm"},
                ),
                timeout=self.pdf_timeout_s,
            )

        return DownloadedArticle(
            url=url,
            final_url=page.url,
            http_status=http_status,
            title=reader_title or str(meta.get("title") or "").strip() or urlparse(url).hostname or "Downloaded Article",
            pdf_path=clean_pdf_path,
            classify_pdf_path=classify_pdf_path,
            word_count=int(meta.get("wordCount") or 0),
            text_excerpt=str(meta.get("textExcerpt") or ""),
            external_links=ext_links,
            scroll_steps=steps_taken,
            scroll_stop_reason=stop_reason,
        )

    async def download_article(
        self,
        url: str,
        *,
        capture_for_classification: bool = False,
    ) -> DownloadedArticle:
        """Render a URL in Chromium with bounded scrolling, wall-clock timeouts, and clean PDF output."""
        if self._context is None:
            raise RuntimeError("ArticleDownloader must be used as an async context manager.")

        page = await self._context.new_page()
        page.set_default_timeout(self.page_timeout_ms)
        stem = _safe_pdf_stem(url)
        clean_pdf_path = self.output_dir / f"{stem}.pdf"
        classify_pdf_path = (
            self.output_dir / f"{stem}_classify.pdf" if capture_for_classification else None
        )

        try:
            return await asyncio.wait_for(
                self._download_article_inner(page, url, clean_pdf_path, classify_pdf_path),
                timeout=self.total_timeout_s,
            )
        except asyncio.TimeoutError:
            return DownloadedArticle(
                url=url,
                final_url=page.url or url,
                http_status=None,
                title="",
                pdf_path=None,
                classify_pdf_path=None,
                error=f"TimeoutError: Article download timed out after {int(round(self.total_timeout_s))}s",
            )
        except Exception as exc:
            first_line = str(exc).splitlines()[0].strip() if str(exc) else ""
            short_err = f"{type(exc).__name__}: {first_line}" if first_line else type(exc).__name__
            return DownloadedArticle(
                url=url,
                final_url=page.url or url,
                http_status=None,
                title="",
                pdf_path=None,
                classify_pdf_path=None,
                error=short_err,
            )
        finally:
            try:
                await asyncio.wait_for(page.close(), timeout=3.0)
            except Exception:
                pass
