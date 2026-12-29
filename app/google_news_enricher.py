"""Google News dashboard scraper + local Ollama topic matcher."""

from __future__ import annotations

import asyncio
import datetime as dt
import email.utils
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable
from urllib.parse import urlparse, urlunparse

import httpx
from pydantic import BaseModel, Field

from domain_db import DomainRuleStore
from smart_blacklist import normalize_domain
from url_resolver import resolve_google_news_urls


DEFAULT_GOOGLE_NEWS_URL = "https://news.google.com/home?hl=en-US&gl=US&ceid=US%3Aen"
DEFAULT_GOOGLE_NEWS_FORYOU_URL = "https://news.google.com/foryou?hl=en-US&gl=US&ceid=US%3Aen"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"

DEFAULT_MIN_TOPIC_ARTICLES = 3
DEFAULT_TARGET_TOPIC_ARTICLES = 4
DEFAULT_GNEWS_CACHE_MINUTES = 60.0
DEFAULT_GNEWS_MAX_AGE_HOURS = 48.0

LOCAL_BROWSER_PROFILE_DIR = Path(__file__).resolve().parent / "data" / "browser_profile" / "google_news"
LOCAL_SCRAPED_CACHE_FILE = Path(__file__).resolve().parent / "data" / "gnews_cache.json"


def default_gnews_profile_dir() -> Path:
    """Return the local persistent Playwright browser profile directory for Google News."""
    return LOCAL_BROWSER_PROFILE_DIR


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def derive_foryou_url(home_url: str) -> str:
    """Derive the matching Google News 'For you' URL preserving locale query parameters."""
    parsed = urlparse(home_url)
    if (parsed.hostname or "").lower().endswith("news.google.com"):
        return urlunparse(parsed._replace(path="/foryou"))
    return DEFAULT_GOOGLE_NEWS_FORYOU_URL


_RELATIVE_TIME_RE = re.compile(
    r"(?:^|\b)(\d+)\s*"
    r"(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h|days?|d|weeks?|wks?|w|months?|mos?)\b"
    r"(?:\s+ago)?",
    re.IGNORECASE,
)
_MONTH_DAY_YEAR_RE = re.compile(r"\b([A-Za-z]{3,9})\s+(\d{1,2})(?:,\s*(\d{4}))?\b")

_OVERLAP_STOP_WORDS: frozenset[str] = frozenset(
    {
        "about", "after", "amid", "and", "are", "article", "articles", "being",
        "could", "first", "for", "from", "have", "html", "into", "just", "make",
        "more", "most", "new", "news", "not", "over", "report", "reports", "said",
        "says", "should", "some", "story", "than", "that", "the", "their", "they",
        "this", "today", "week", "what", "when", "will", "with", "world", "would",
        "year", "years",
    }
)


def parse_article_timestamp(
    iso_str: str | None = None,
    relative_text: str | None = None,
    *,
    now_utc: dt.datetime | None = None,
) -> dt.datetime | None:
    """Parse an article timestamp from ISO-8601, RFC-2822, or relative age strings."""
    now = now_utc or utc_now()
    if now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)

    if iso_str:
        raw_iso = iso_str.strip()
        if raw_iso:
            try:
                norm_iso = raw_iso
                if norm_iso.endswith("Z"):
                    norm_iso = norm_iso[:-1] + "+00:00"
                elif re.search(r"[+-]\d{4}$", norm_iso):
                    norm_iso = norm_iso[:-2] + ":" + norm_iso[-2:]
                parsed = dt.datetime.fromisoformat(norm_iso)
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=dt.timezone.utc)
                return parsed.astimezone(dt.timezone.utc)
            except ValueError:
                pass
            try:
                parsed_rfc = email.utils.parsedate_to_datetime(raw_iso)
                if parsed_rfc is not None:
                    if parsed_rfc.tzinfo is None:
                        parsed_rfc = parsed_rfc.replace(tzinfo=dt.timezone.utc)
                    return parsed_rfc.astimezone(dt.timezone.utc)
            except (TypeError, ValueError):
                pass

    if not relative_text:
        return None
    text = relative_text.strip()
    if not text:
        return None
    lowered = text.lower()
    if any(tok in lowered for tok in ("just now", "moments ago", "seconds ago")) and not re.search(r"\d", lowered):
        return now
    if lowered in ("today", "now"):
        return now
    if "yesterday" in lowered:
        return now - dt.timedelta(days=1)

    match = _RELATIVE_TIME_RE.search(lowered)
    if match:
        amount = int(match.group(1))
        unit = match.group(2).lower()
        if unit.startswith("mo"):
            return now - dt.timedelta(days=amount * 30)
        if unit.startswith("w"):
            return now - dt.timedelta(weeks=amount)
        if unit.startswith("d"):
            return now - dt.timedelta(days=amount)
        if unit.startswith("h"):
            return now - dt.timedelta(hours=amount)
        if unit.startswith("m"):
            return now - dt.timedelta(minutes=amount)
        if unit.startswith("s"):
            return now - dt.timedelta(seconds=amount)

    date_match = _MONTH_DAY_YEAR_RE.search(text)
    if date_match:
        month_str, day_str, year_str = date_match.groups()
        year = int(year_str) if year_str else now.year
        for fmt in ("%b %d %Y", "%B %d %Y"):
            try:
                parsed_date = dt.datetime.strptime(f"{month_str} {day_str} {year}", fmt)
                candidate = parsed_date.replace(tzinfo=dt.timezone.utc)
                if not year_str and candidate > now + dt.timedelta(days=2):
                    candidate = candidate.replace(year=year - 1)
                return candidate
            except ValueError:
                continue
    return None


def is_within_hours(
    dt_utc: dt.datetime | None,
    max_hours: float,
    *,
    now_utc: dt.datetime | None = None,
) -> bool:
    if dt_utc is None:
        return False
    now = now_utc or utc_now()
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=dt.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)
    delta_sec = (now - dt_utc).total_seconds()
    return -3600 <= delta_sec <= (max_hours * 3600)


@dataclass
class DashboardArticle:
    """A single news article scraped from the Google News dashboard."""

    id: int
    title: str
    url: str
    domain: str = ""
    published_at: dt.datetime | None = None
    time_text: str = ""
    cluster_id: str | None = None

    def __post_init__(self) -> None:
        if not self.domain and self.url:
            self.domain = normalize_domain(self.url)

    def is_recent(self, max_age_hours: float, *, now_utc: dt.datetime | None = None) -> bool:
        if max_age_hours <= 0:
            return True
        if self.published_at is not None:
            return is_within_hours(self.published_at, max_age_hours, now_utc=now_utc)
        lowered = (self.time_text or "").strip().lower()
        return lowered in ("", "recent", "just now", "today")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "url": self.url,
            "domain": self.domain,
            "published_at": self.published_at.isoformat() if self.published_at else None,
            "time_text": self.time_text,
            "cluster_id": self.cluster_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DashboardArticle":
        pub = parse_article_timestamp(data.get("published_at")) if data.get("published_at") else None
        return cls(
            id=int(data.get("id", 0) or 0),
            title=str(data.get("title", "")).strip(),
            url=str(data.get("url", "")).strip(),
            domain=str(data.get("domain", "")).strip(),
            published_at=pub,
            time_text=str(data.get("time_text", "") or ""),
            cluster_id=data.get("cluster_id"),
        )


@dataclass
class SparseTopicQuery:
    """A clipboard digest topic that has fewer than `min_topic_articles` usable URLs."""

    block_index: int
    label: str
    text: str
    existing_urls: tuple[str, ...]
    needed: int


@dataclass
class GNewsEnrichmentResult:
    """Summary of Google News articles matched and added to sparse topics."""

    added_by_block: dict[int, list[DashboardArticle]] = field(default_factory=dict)
    scraped_count: int = 0
    used_cache_path: Path | None = None
    skipped_reason: str | None = None

    @property
    def total_added(self) -> int:
        return sum(len(items) for items in self.added_by_block.values())


class TopicArticleMatchSchema(BaseModel):
    """Structured per-topic Google News article match indices returned by local Ollama."""

    article_indices: list[int] = Field(
        description=(
            "Up to max_articles candidate article indices that report on the EXACT SAME "
            "specific news event as the target topic, ordered best-first, or [] if none match."
        )
    )


_EXTRACT_DASHBOARD_JS = r"""
() => {
  const results = [];
  const seenHref = new Set();
  const clusterMap = new WeakMap();
  let clusterCounter = 0;

  function findClusterId(anchor) {
    let el = anchor.parentElement;
    for (let depth = 0; depth < 7 && el && el !== document.body; depth++) {
      const tag = (el.tagName || '').toLowerCase();
      if (tag === 'main' || tag === 'section') break;
      const fullCoverageLinks = el.querySelectorAll('a[href^="./stories/"]');
      const uniqueStories = new Set();
      for (const s of fullCoverageLinks) {
        const sh = s.getAttribute('href') || '';
        if (sh) uniqueStories.add(sh);
      }
      if (uniqueStories.size > 1) break;
      if (uniqueStories.size === 1) {
        const storyLinks = el.querySelectorAll('a[href^="./read/"], a[href^="./articles/"]');
        const uniqueTargets = new Set();
        for (const link of storyLinks) {
          const h = link.getAttribute('href') || '';
          if (h) uniqueTargets.add(h);
        }
        if (uniqueTargets.size >= 2 && uniqueTargets.size <= 6) {
          if (!clusterMap.has(el)) {
            clusterCounter += 1;
            clusterMap.set(el, 'C' + clusterCounter);
          }
          return clusterMap.get(el);
        }
      }
      el = el.parentElement;
    }
    return null;
  }

  function findTimestamp(anchor) {
    let container = anchor.closest('article');
    if (container) {
      const t = container.querySelector('time');
      if (t) {
        return {
          datetime: t.getAttribute('datetime') || '',
          text: (t.innerText || t.textContent || '').trim(),
        };
      }
    }
    let el = anchor.parentElement;
    for (let depth = 0; depth < 5 && el && el !== document.body; depth++) {
      const t = el.querySelector('time');
      if (t) {
        return {
          datetime: t.getAttribute('datetime') || '',
          text: (t.innerText || t.textContent || '').trim(),
        };
      }
      el = el.parentElement;
    }
    return { datetime: '', text: '' };
  }

  function extractCleanTitle(anchor) {
    let raw = (anchor.innerText || anchor.textContent || '').trim();
    if (raw.length <= 12 && anchor.parentElement) {
      raw = (anchor.parentElement.innerText || '').trim();
    }
    if (!raw) return '';
    const lines = raw
      .split('\n')
      .map(s => s.replace(/chevron_right/g, '').trim())
      .filter(s => s.length > 0);
    if (lines.length === 0) return '';
    let title = (lines.length >= 2 && lines[0].length < 30 && lines[1].length > 18) ? lines[1] : lines[0];
    return title.replace(/\s+/g, ' ').trim();
  }

  const anchors = Array.from(document.querySelectorAll('a[href]'));
  for (const a of anchors) {
    const href = (a.getAttribute('href') || '').trim();
    if (!href.startsWith('./read/') && !href.startsWith('./articles/')) continue;
    const fullLink = 'https://news.google.com' + href.substring(1);
    if (seenHref.has(fullLink)) continue;

    const title = extractCleanTitle(a);
    if (title.length <= 14) continue;
    const lowerTitle = title.toLowerCase();
    if (
      lowerTitle.includes('see more') ||
      lowerTitle.includes('full coverage') ||
      lowerTitle === 'more' ||
      lowerTitle.startsWith('view full coverage')
    ) {
      continue;
    }

    seenHref.add(fullLink);
    const ts = findTimestamp(a);
    const clusterId = findClusterId(a);
    results.push({
      title,
      link: fullLink,
      datetime: ts.datetime,
      timeText: ts.text,
      clusterId,
    });
  }
  return results;
}
"""


async def _scroll_home_to_bottom(
    page: Any,
    *,
    max_steps: int = 30,
    settle_ms: int = 750,
) -> int:
    """Scroll Google News Home until scrollHeight & scrollY stabilize."""
    stable_at_bottom = 0
    prev_scroll_y = -1
    prev_scroll_height = -1
    steps = 0

    for step in range(1, max_steps + 1):
        steps = step
        await page.evaluate("window.scrollBy(0, Math.floor(window.innerHeight * 0.85))")
        await page.wait_for_timeout(settle_ms)
        state = await page.evaluate(
            """
            () => {
              const doc = document.scrollingElement || document.documentElement;
              return {
                scrollY: Math.round(window.scrollY || doc.scrollTop || 0),
                innerHeight: Math.round(window.innerHeight || 0),
                scrollHeight: Math.round(doc.scrollHeight || 0),
              };
            }
            """
        )
        scroll_y = int(state.get("scrollY") or 0)
        inner_h = int(state.get("innerHeight") or 0)
        scroll_h = int(state.get("scrollHeight") or 0)

        at_bottom = (scroll_y + inner_h) >= (scroll_h - 25)
        no_growth = (scroll_h == prev_scroll_height) and (scroll_y == prev_scroll_y)

        if at_bottom and no_growth:
            stable_at_bottom += 1
            if stable_at_bottom >= 2:
                break
        else:
            stable_at_bottom = 0

        prev_scroll_y = scroll_y
        prev_scroll_height = scroll_h

    await page.evaluate("window.scrollTo(0, 0)")
    await page.wait_for_timeout(300)
    return steps


def save_dashboard_cache(
    articles: list[DashboardArticle],
    path: Path = LOCAL_SCRAPED_CACHE_FILE,
    *,
    now_utc: dt.datetime | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "scraped_at": (now_utc or utc_now()).isoformat(),
        "articles": [a.to_dict() for a in articles],
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_fresh_dashboard_cache(
    candidate_paths: Iterable[Path],
    *,
    max_age_minutes: float = DEFAULT_GNEWS_CACHE_MINUTES,
    now_utc: dt.datetime | None = None,
) -> tuple[list[DashboardArticle], Path] | None:
    """Return the newest non-expired scraped dashboard cache among `candidate_paths`."""
    if max_age_minutes <= 0:
        return None
    now = now_utc or utc_now()
    best: tuple[dt.datetime, list[DashboardArticle], Path] | None = None

    for path in candidate_paths:
        try:
            if not path.exists() or not path.is_file():
                continue
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(raw, dict):
            continue
        scraped_raw = str(raw.get("scraped_at") or "").strip()
        scraped_dt = parse_article_timestamp(iso_str=scraped_raw, now_utc=now) if scraped_raw else None
        if scraped_dt is None:
            continue
        age_minutes = (now - scraped_dt).total_seconds() / 60.0
        if age_minutes < -5 or age_minutes > max_age_minutes:
            continue
        raw_articles = raw.get("articles")
        if not isinstance(raw_articles, list):
            continue
        articles = [
            DashboardArticle.from_dict(item)
            for item in raw_articles
            if isinstance(item, dict) and item.get("url") and item.get("title")
        ]
        if not articles:
            continue
        if best is None or scraped_dt > best[0]:
            best = (scraped_dt, articles, path)

    if best is None:
        return None
    _, articles, chosen_path = best
    for idx, art in enumerate(articles):
        art.id = idx
    return (articles, chosen_path)


def has_interactive_stdin() -> bool:
    """Return True only when stdin is attached to a real interactive console/TTY.

    On Windows, `subprocess.DEVNULL` (`NUL`) is a character device so `sys.stdin.isatty()`
    erroneously returns True even though no console is attached. Checking `GetConsoleMode`
    reliably detects `DEVNULL` and `pythonw.exe`.
    """
    if sys.stdin is None or getattr(sys.stdin, "closed", False):
        return False
    if sys.platform == "win32":
        try:
            import ctypes

            STD_INPUT_HANDLE = -10
            handle = ctypes.windll.kernel32.GetStdHandle(STD_INPUT_HANDLE)
            if handle in (0, -1):
                return False
            mode = ctypes.c_uint()
            return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)))
        except Exception:
            return False
    try:
        return bool(getattr(sys.stdin, "isatty", lambda: False)())
    except Exception:
        return False


async def _wait_for_gnews_signin(
    page: Any,
    sign_in_btn: Any,
    *,
    poll_interval: float = 2.0,
    max_polls: int = 150,
    interactive_stdin: bool | None = None,
    input_fn: Callable[[str], str] = input,
    notify_fn: Callable[[str, str], Awaitable[Any]] | None = None,
) -> None:
    """Wait for Google News sign-in via ENTER on a real console, or by polling the browser."""
    is_interactive = has_interactive_stdin() if interactive_stdin is None else bool(interactive_stdin)
    if is_interactive:
        try:
            await asyncio.to_thread(
                input_fn, "\nPress ENTER after signing in and seeing your feed... "
            )
            return
        except EOFError:
            print("[gnews] No interactive console available; switching to browser sign-in detection...")

    try:
        if notify_fn is not None:
            await notify_fn(
                "Google News Sign-In Required",
                "Please sign into your Google account in the open browser window to continue.",
            )
        else:
            from windows_notifier import send_windows_notification

            await send_windows_notification(
                "Google News Sign-In Required",
                "Please sign into your Google account in the open browser window to continue.",
            )
    except Exception:
        pass

    print("[gnews] Waiting up to 5 minutes for Google News sign-in in browser...")
    signed_in = False
    for _ in range(max_polls):
        if getattr(page, "is_closed", lambda: False)():
            raise RuntimeError("Browser window was closed before Google News sign-in completed.")
        await asyncio.sleep(poll_interval)
        if getattr(page, "is_closed", lambda: False)():
            raise RuntimeError("Browser window was closed before Google News sign-in completed.")
        cur_host = (urlparse(page.url).hostname or "").lower()
        try:
            btn_count = await sign_in_btn.count()
        except Exception:
            btn_count = 1
        if cur_host.endswith("news.google.com") and btn_count == 0:
            await asyncio.sleep(min(1.5, poll_interval))
            if getattr(page, "is_closed", lambda: False)():
                raise RuntimeError("Browser window was closed before Google News sign-in completed.")
            confirm_host = (urlparse(page.url).hostname or "").lower()
            try:
                confirm_btn_count = await sign_in_btn.count()
            except Exception:
                confirm_btn_count = 1
            if confirm_host.endswith("news.google.com") and confirm_btn_count == 0:
                signed_in = True
                break
    if not signed_in:
        raise RuntimeError("Timed out waiting for Google News sign-in.")
    print("[gnews] Sign-in detected; continuing Google News scrape.")


async def scrape_google_news_dashboard(
    *,
    news_url: str = DEFAULT_GOOGLE_NEWS_URL,
    include_foryou: bool = True,
    browser_profile_dir: Path | None = None,
    rule_store: DomainRuleStore | None = None,
    scroll_steps: int = 6,
    headless: bool = False,
) -> list[DashboardArticle]:
    """Open Google News Home (+ For you) in Playwright, scrape cards, and resolve URLs."""
    from playwright.async_api import async_playwright

    profile_dir = browser_profile_dir or default_gnews_profile_dir()
    profile_dir.mkdir(parents=True, exist_ok=True)
    now = utc_now()

    pages_to_scrape: list[tuple[str, str]] = [("Home", news_url)]
    if include_foryou:
        foryou_url = derive_foryou_url(news_url)
        if foryou_url != news_url:
            pages_to_scrape.append(("For you", foryou_url))

    print(
        f"[gnews] Opening Google News ({' + '.join(label for label, _ in pages_to_scrape)})..."
    )
    async with async_playwright() as pw:
        launch_kwargs: dict[str, Any] = {
            "user_data_dir": str(profile_dir),
            "headless": headless,
            "viewport": {"width": 1366, "height": 860},
            "args": ["--disable-blink-features=AutomationControlled"],
        }
        try:
            context = await pw.chromium.launch_persistent_context(channel="msedge", **launch_kwargs)
        except Exception:
            context = await pw.chromium.launch_persistent_context(**launch_kwargs)

        try:
            page = context.pages[0] if context.pages else await context.new_page()
            raw_items: list[dict[str, Any]] = []

            for page_idx, (page_label, page_url) in enumerate(pages_to_scrape):
                print(f"[gnews] Visiting '{page_label}': {page_url}")
                await page.goto(page_url, wait_until="domcontentloaded", timeout=25000)
                await page.wait_for_timeout(2500)

                if page_idx == 0:
                    sign_in_btn = page.locator('a:has-text("Sign in"), button:has-text("Sign in")')
                    if await sign_in_btn.count() > 0:
                        if headless:
                            raise RuntimeError(
                                "Google News session is not signed in. Re-run without --gnews-headless to sign in."
                            )
                        print("\n" + "=" * 64)
                        print("[!] Google News Sign-In Required")
                        print("    Sign into your Google account in the open browser window.")
                        print("    Once your personalized Google News feed is visible, continue.")
                        print("=" * 64)
                        await _wait_for_gnews_signin(page, sign_in_btn)
                        try:
                            await page.wait_for_load_state("networkidle", timeout=8000)
                        except Exception:
                            await page.wait_for_timeout(2000)
                    else:
                        print("[gnews] Authenticated Google News session detected.")

                if page_label == "Home":
                    steps_taken = await _scroll_home_to_bottom(page, max_steps=max(30, scroll_steps))
                    print(f"[gnews] Scrolled 'Home' to bottom in {steps_taken} step(s).")
                else:
                    for _ in range(scroll_steps):
                        await page.evaluate("window.scrollBy(0, Math.floor(window.innerHeight * 0.9))")
                        await page.wait_for_timeout(650)
                    await page.evaluate("window.scrollTo(0, 0)")
                    await page.wait_for_timeout(300)

                page_items: list[dict[str, Any]] = await page.evaluate(_EXTRACT_DASHBOARD_JS)
                for item in page_items:
                    if item.get("clusterId"):
                        item["clusterId"] = f"P{page_idx + 1}_{item['clusterId']}"
                print(f"[gnews] Extracted {len(page_items)} raw headline card(s) from '{page_label}'.")
                raw_items.extend(page_items)

            if not raw_items:
                return []

            deduped_raw: list[dict[str, Any]] = []
            seen_titles: set[str] = set()
            for item in raw_items:
                title_norm = re.sub(r"\s+", " ", str(item.get("title", "")).strip()).lower()
                if not title_norm or title_norm in seen_titles:
                    continue
                seen_titles.add(title_norm)
                deduped_raw.append(item)

            raw_links = [str(item["link"]) for item in deduped_raw]
            print(f"[gnews] Resolving {len(raw_links)} Google News link(s) to publisher URLs...")
            url_map = await resolve_google_news_urls(raw_links, playwright_context=context)

            articles: list[DashboardArticle] = []
            seen_final_urls: set[str] = set()
            blocked_count = 0
            unresolved_count = 0

            for item in deduped_raw:
                real_url = url_map.get(str(item["link"]))
                if not real_url:
                    unresolved_count += 1
                    continue
                if real_url in seen_final_urls:
                    continue
                if rule_store is not None:
                    hit = rule_store.lookup(real_url)
                    if hit is not None and hit[1].state == "BLOCK":
                        blocked_count += 1
                        continue

                seen_final_urls.add(real_url)
                published_at = parse_article_timestamp(
                    item.get("datetime"),
                    item.get("timeText"),
                    now_utc=now,
                )
                time_text = str(item.get("timeText") or "").strip() or (
                    "Recent" if published_at is None else ""
                )
                articles.append(
                    DashboardArticle(
                        id=len(articles),
                        title=str(item["title"]).strip(),
                        url=real_url,
                        domain=normalize_domain(real_url),
                        published_at=published_at,
                        time_text=time_text,
                        cluster_id=item.get("clusterId"),
                    )
                )

            print(
                f"[gnews] Ready: {len(articles)} article(s) "
                f"({blocked_count} blocked, {unresolved_count} unresolved)."
            )
            return articles
        finally:
            await context.close()


def check_ollama_ready(
    model: str = DEFAULT_OLLAMA_MODEL,
    *,
    host: str = DEFAULT_OLLAMA_HOST,
    timeout: float = 2.5,
) -> tuple[bool, str]:
    """Verify local Ollama is reachable and has `model` pulled."""
    try:
        resp = httpx.get(f"{host.rstrip('/')}/api/tags", timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        models = [str(m.get("name", "")) for m in (payload.get("models") or []) if isinstance(m, dict)]
    except Exception as exc:
        return (
            False,
            f"Ollama server not reachable at {host} ({type(exc).__name__}). Start Ollama to enable Google News topic enrichment.",
        )

    base = model.split(":", 1)[0].lower()
    if any(m.lower() == model.lower() or m.lower().startswith(f"{base}:") for m in models):
        return (True, f"Ollama ready with {model}")
    return (
        False,
        f"Ollama is running, but model '{model}' is not pulled (available: {', '.join(models) or 'none'}).",
    )


def _extract_overlap_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", text.lower())
        if tok not in _OVERLAP_STOP_WORDS
    }


def _url_slug_tokens(url: str) -> set[str]:
    try:
        path = urlparse(url).path or ""
    except Exception:
        return set()
    return _extract_overlap_tokens(re.sub(r"[-_/]+", " ", path))


def _compute_idf_weights(articles: list[DashboardArticle]) -> dict[str, float]:
    n_docs = len(articles)
    if n_docs == 0:
        return {}
    df: dict[str, int] = {}
    for art in articles:
        for tok in _extract_overlap_tokens(art.title):
            df[tok] = df.get(tok, 0) + 1
    return {
        tok: math.log((n_docs + 1) / (freq + 1)) + 1.0
        for tok, freq in df.items()
    }


def shortlist_articles_for_topic(
    topic: SparseTopicQuery,
    articles: list[DashboardArticle],
    *,
    excluded_urls: set[str] | None = None,
    rule_store: DomainRuleStore | None = None,
    max_age_hours: float = DEFAULT_GNEWS_MAX_AGE_HOURS,
    max_shortlist: int = 12,
    idf_weights: dict[str, float] | None = None,
    now_utc: dt.datetime | None = None,
) -> list[DashboardArticle]:
    """Rank up to `max_shortlist` lexically overlapping dashboard articles for a sparse topic."""
    if not articles or max_shortlist <= 0:
        return []

    now = now_utc or utc_now()
    excluded = set(excluded_urls or ()) | set(topic.existing_urls)

    eligible: list[DashboardArticle] = []
    by_cluster: dict[str, list[DashboardArticle]] = {}
    for art in articles:
        if not art.url or not art.title or art.url in excluded:
            continue
        if not art.is_recent(max_age_hours, now_utc=now):
            continue
        if rule_store is not None:
            hit = rule_store.lookup(art.url)
            if hit is not None and hit[1].state == "BLOCK":
                continue
        eligible.append(art)
        if art.cluster_id:
            by_cluster.setdefault(art.cluster_id, []).append(art)

    if not eligible:
        return []

    idf = idf_weights if idf_weights is not None else _compute_idf_weights(eligible)
    topic_tokens = _extract_overlap_tokens(topic.text)
    for u in topic.existing_urls[:4]:
        topic_tokens.update(_url_slug_tokens(u))
    if not topic_tokens:
        return []

    scored: list[tuple[tuple[float, int, float], DashboardArticle]] = []
    for art in eligible:
        art_tokens = _extract_overlap_tokens(art.title) | _url_slug_tokens(art.url)
        overlap = topic_tokens & art_tokens
        if not overlap:
            continue
        idf_score = sum(idf.get(tok, 1.0) for tok in overlap)
        recency_ts = art.published_at.timestamp() if art.published_at is not None else 0.0
        scored.append(((round(idf_score, 3), len(overlap), recency_ts), art))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    shortlisted: list[DashboardArticle] = []
    seen_urls: set[str] = set()

    for _, art in scored:
        if len(shortlisted) >= max_shortlist:
            break
        if art.url not in seen_urls:
            seen_urls.add(art.url)
            shortlisted.append(art)
        # Include Google News cluster siblings so Ollama can pick multi-outlet coverage of the same event.
        if art.cluster_id and len(shortlisted) < max_shortlist:
            for sib in by_cluster.get(art.cluster_id, []):
                if len(shortlisted) >= max_shortlist:
                    break
                if sib.url not in seen_urls:
                    seen_urls.add(sib.url)
                    shortlisted.append(sib)

    return shortlisted


_OLLAMA_ARTICLE_MATCH_SYSTEM_INSTRUCTION = (
    "You are a strict news-event matcher. Pick candidate article indices from a Google News "
    "dashboard that directly report on the EXACT SAME specific news event, vote, policy, "
    "announcement, court ruling, earnings release, or incident as the target digest topic.\n"
    "- NEVER match merely because both mention the same country, politician, company, or broad subject.\n"
    "- Prefer distinct publishers and recent coverage directly substantiating the target topic.\n"
    "- Return at most max_articles indices ordered best-first, or [] if none match this exact event."
)


def match_articles_with_ollama(
    topic: SparseTopicQuery,
    shortlist: list[DashboardArticle],
    *,
    model: str = DEFAULT_OLLAMA_MODEL,
    max_articles: int = 2,
    ollama_client: Any = None,
) -> list[DashboardArticle]:
    """Use local Ollama (`qwen2.5:7b`) with strict structured JSON output to match dashboard articles."""
    if not shortlist or max_articles <= 0:
        return []

    if ollama_client is None:
        import ollama as ollama_mod

        client = ollama_mod
    else:
        client = ollama_client

    candidate_lines = "\n".join(
        f"[{idx}] ({art.domain}, {art.time_text or 'Recent'}): {art.title}"
        for idx, art in enumerate(shortlist)
    )
    user_prompt = (
        f"max_articles={max_articles}\n"
        f"TARGET TOPIC ({topic.label}):\n{topic.text[:1400]}\n\n"
        f"CANDIDATE GOOGLE NEWS ARTICLES:\n{candidate_lines}"
    )

    try:
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": _OLLAMA_ARTICLE_MATCH_SYSTEM_INSTRUCTION},
                {"role": "user", "content": user_prompt},
            ],
            format=TopicArticleMatchSchema.model_json_schema(),
            options={"temperature": 0.0, "num_ctx": 2048},
        )
        content = (
            response["message"]["content"]
            if isinstance(response, dict)
            else response.message.content
        )
        parsed = TopicArticleMatchSchema.model_validate_json(content)
    except Exception as exc:
        print(f"  [gnews] Ollama matching failed for {topic.label}: {exc}")
        return []

    picked: list[DashboardArticle] = []
    seen_idx: set[int] = set()
    for idx in parsed.article_indices:
        if len(picked) >= max_articles:
            break
        if not isinstance(idx, int) or idx < 0 or idx >= len(shortlist) or idx in seen_idx:
            continue
        seen_idx.add(idx)
        picked.append(shortlist[idx])
    return picked


async def enrich_sparse_topics(
    sparse_topics: list[SparseTopicQuery],
    *,
    existing_digest_urls: set[str],
    rule_store: DomainRuleStore | None = None,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    news_url: str = DEFAULT_GOOGLE_NEWS_URL,
    include_foryou: bool = True,
    browser_profile_dir: Path | None = None,
    headless: bool = False,
    scroll_steps: int = 6,
    cache_minutes: float = DEFAULT_GNEWS_CACHE_MINUTES,
    max_age_hours: float = DEFAULT_GNEWS_MAX_AGE_HOURS,
    local_cache_path: Path = LOCAL_SCRAPED_CACHE_FILE,
    shared_cache_paths: Iterable[Path] | None = None,
    ollama_client: Any = None,
    scrape_fn: Callable[[], Awaitable[list[DashboardArticle]]] | None = None,
    now_utc: dt.datetime | None = None,
) -> GNewsEnrichmentResult:
    """Scrape (or load fresh cache of) Google News and match articles to sparse topics via Ollama."""
    if not sparse_topics:
        return GNewsEnrichmentResult()

    if ollama_client is None:
        ok, msg = await asyncio.to_thread(check_ollama_ready, ollama_model)
        if not ok:
            print(f"[gnews] Skipping enrichment: {msg}")
            return GNewsEnrichmentResult(skipped_reason=msg)

    now = now_utc or utc_now()
    cache_candidates = (
        list(shared_cache_paths)
        if shared_cache_paths is not None
        else [local_cache_path]
    )

    articles: list[DashboardArticle] = []
    used_cache_path: Path | None = None

    cached = load_fresh_dashboard_cache(
        cache_candidates, max_age_minutes=cache_minutes, now_utc=now
    )
    if cached is not None:
        articles, used_cache_path = cached
        print(
            f"[gnews] Reusing fresh cached Google News scrape ({len(articles)} article(s)) "
            f"from {used_cache_path}"
        )
    else:
        try:
            if scrape_fn is not None:
                articles = await scrape_fn()
            else:
                articles = await scrape_google_news_dashboard(
                    news_url=news_url,
                    include_foryou=include_foryou,
                    browser_profile_dir=browser_profile_dir,
                    rule_store=rule_store,
                    scroll_steps=scroll_steps,
                    headless=headless,
                )
        except Exception as exc:
            reason = f"Google News dashboard scrape failed: {exc}"
            print(f"[gnews] Warning: {reason}")
            return GNewsEnrichmentResult(skipped_reason=reason)

        if articles and cache_minutes > 0:
            try:
                save_dashboard_cache(articles, local_cache_path, now_utc=now)
            except Exception:
                pass

    if not articles:
        return GNewsEnrichmentResult(
            scraped_count=0,
            used_cache_path=used_cache_path,
            skipped_reason="no articles scraped from Google News dashboard",
        )

    idf = _compute_idf_weights(articles)
    used_urls: set[str] = set(existing_digest_urls)
    added_by_block: dict[int, list[DashboardArticle]] = {}

    print(
        f"[gnews] Matching {len(articles)} dashboard article(s) to {len(sparse_topics)} sparse topic(s) "
        f"using Ollama ({ollama_model})..."
    )
    for topic in sparse_topics:
        if topic.needed <= 0:
            continue
        shortlist = shortlist_articles_for_topic(
            topic,
            articles,
            excluded_urls=used_urls,
            rule_store=rule_store,
            max_age_hours=max_age_hours,
            idf_weights=idf,
            now_utc=now,
        )
        if not shortlist:
            print(f"  [gnews] {topic.label}: no lexically overlapping dashboard candidates.")
            continue

        matched = await asyncio.to_thread(
            match_articles_with_ollama,
            topic,
            shortlist,
            model=ollama_model,
            max_articles=topic.needed,
            ollama_client=ollama_client,
        )
        if matched:
            added_by_block[topic.block_index] = matched
            for art in matched:
                used_urls.add(art.url)
                print(f"  [gnews] + {topic.label} <- [{art.domain}] {art.title}")
        else:
            print(f"  [gnews] {topic.label}: 0 matches confirmed by Ollama.")

    return GNewsEnrichmentResult(
        added_by_block=added_by_block,
        scraped_count=len(articles),
        used_cache_path=used_cache_path,
    )
