"""Reddit subreddit sweep + local Ollama topic matching + comment extraction."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable

from pydantic import BaseModel, Field

from google_news_enricher import (
    DEFAULT_OLLAMA_MODEL,
    check_ollama_ready,
    is_within_hours,
    parse_article_timestamp,
    utc_now,
)


DEFAULT_REDDIT_CACHE_MINUTES = 60.0
DEFAULT_REDDIT_MAX_THREADS = 2
DEFAULT_REDDIT_MIN_COMMENTS = 15
DEFAULT_REDDIT_MAX_COMMENTS = 25
DEFAULT_REDDIT_MAX_AGE_DAYS = 7

DEFAULT_CATEGORIES_FILE = Path(__file__).resolve().parent / "categories.json"
LOCAL_REDDIT_CACHE_FILE = Path(__file__).resolve().parent / "data" / "reddit_feed_cache.json"

BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# Canonical subreddit casing avoids unnecessary case-normalization redirects on Reddit.
_DEFAULT_CATEGORY_SUBREDDITS: dict[str, tuple[str, ...]] = {
    "US & Politics": ("news", "politics", "ModeratePolitics"),
    "World News": ("worldnews", "geopolitics", "europe", "news"),
    "Technology": ("technology", "artificial", "cybersecurity", "technews"),
    "Economics": ("Economics", "business", "finance"),
    "Science & Culture": ("science", "movies", "gaming", "books"),
    "Other": ("news", "worldnews", "science", "movies", "gaming"),
}

TOP_WEEK_HUB_SUBREDDITS: frozenset[str] = frozenset(
    {"worldnews", "news", "politics", "technology", "Economics", "science"}
)

_IGNORED_AUTHORS: frozenset[str] = frozenset({"automoderator", "[deleted]", "[removed]"})
_PERMALINK_RE = re.compile(r"/r/([^/]+)/comments/([^/?#]+)")
_OVERLAP_STOP_WORDS: frozenset[str] = frozenset(
    {
        "about",
        "after",
        "amid",
        "and",
        "are",
        "being",
        "could",
        "first",
        "for",
        "from",
        "have",
        "into",
        "just",
        "make",
        "more",
        "most",
        "new",
        "news",
        "not",
        "over",
        "report",
        "reports",
        "said",
        "says",
        "should",
        "some",
        "than",
        "that",
        "the",
        "their",
        "they",
        "this",
        "today",
        "week",
        "what",
        "when",
        "will",
        "with",
        "would",
        "year",
        "years",
        "according",
        "across",
        "against",
        "anti",
        "around",
        "between",
        "during",
        "happening",
        "non",
        "post",
        "pre",
        "pro",
        "really",
        "reportedly",
        "under",
        "within",
        "without",
    }
)

# High-frequency newsroom terms that cause cross-story collisions when matched alone.
_GENERIC_NEWS_TOKENS: frozenset[str] = frozenset(
    {
        "west",
        "bank",
        "usa",
        "america",
        "american",
        "president",
        "china",
        "chinese",
        "russia",
        "russian",
        "ukraine",
        "europe",
        "world",
        "global",
        "international",
        "government",
        "coalition",
        "minister",
        "prime",
        "leader",
        "leaders",
        "official",
        "officials",
        "sources",
        "military",
        "army",
        "war",
        "attack",
        "attacks",
        "strike",
        "operation",
        "operations",
        "security",
        "defense",
        "police",
        "protest",
        "protests",
        "protesters",
        "court",
        "inquiry",
        "probe",
        "bill",
        "house",
        "senate",
        "congress",
        "lawmakers",
        "policy",
        "policies",
        "market",
        "markets",
        "economy",
        "economic",
        "stock",
        "stocks",
        "shares",
        "wall",
        "street",
        "tech",
        "technology",
        "artificial",
        "intelligence",
        "agent",
        "agents",
        "company",
        "companies",
        "firm",
        "business",
        "deal",
        "deals",
        "plan",
        "plans",
        "planning",
        "planned",
        "media",
        "journalist",
        "journalists",
        "report",
        "reports",
        "updates",
        "live",
        "new",
        "million",
        "billion",
        "millions",
        "billions",
        "trillion",
        "percent",
        "wealth",
        "private",
        "budget",
        "criticism",
        "potential",
        "removes",
        "removing",
    }
)

_DEFAULT_CATEGORY_KEYWORD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "US & Politics",
        re.compile(
            r"(?:\busa\b|\bu\.s\.?\b|united\s+states|\bamerica\b|\bcongress\b|\bsenate\b|white\s+house|\bpolitics\b|\belection\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "World News",
        re.compile(
            r"(?:\bglobal\b|\bworld\b|\binternational\b|\beurope\b|\basia\b|\bforeign\b|geopolit|\bukraine\b|\bchina\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "Technology",
        re.compile(
            r"(?:\btech|\bai\b|artificial\s+intelligence|\bcyber|\bsoftware\b|\bstartup|\bsemiconductor|\bchip|\brobotic)",
            re.IGNORECASE,
        ),
    ),
    (
        "Economics",
        re.compile(
            r"(?:financ|econom|\bmarket|\bwall\s+street\b|\bstock|\bbusiness|\binflation\b|\blayoff|\bfunding\b|\bfed\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "Science & Culture",
        re.compile(
            r"(?:\bscience\b|\bspace\b|\bhealth\b|\bclimate\b|\bmovie|\bfilm\b|\bculture\b|\bsport|\bgaming\b|\bbook)",
            re.IGNORECASE,
        ),
    ),
)


def load_category_subreddit_config(
    path: Path = DEFAULT_CATEGORIES_FILE,
) -> tuple[dict[str, tuple[str, ...]], tuple[tuple[str, re.Pattern[str]], ...]]:
    """Load subreddit mappings and keyword regexes from optional `categories.json`."""
    sub_map = dict(_DEFAULT_CATEGORY_SUBREDDITS)
    patterns = list(_DEFAULT_CATEGORY_KEYWORD_PATTERNS)

    if not path.exists():
        return sub_map, tuple(patterns)

    raw = json.loads(path.read_text(encoding="utf-8"))
    raw_cats = raw.get("categories") if isinstance(raw, dict) else None
    if not isinstance(raw_cats, list) or not raw_cats:
        return sub_map, tuple(patterns)

    loaded_subs: dict[str, tuple[str, ...]] = {}
    loaded_patterns: list[tuple[str, re.Pattern[str]]] = []
    for entry in raw_cats:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        raw_subs = entry.get("subreddits")
        if isinstance(raw_subs, list) and raw_subs:
            loaded_subs[name] = tuple(str(s).strip() for s in raw_subs if str(s).strip())
        raw_kws = entry.get("keywords")
        if isinstance(raw_kws, list) and raw_kws:
            joined = "|".join(f"(?:{str(k).strip()})" for k in raw_kws if str(k).strip())
            if joined:
                loaded_patterns.append((name, re.compile(joined, re.IGNORECASE)))

    if loaded_subs:
        sub_map = loaded_subs
    if loaded_patterns:
        patterns = loaded_patterns
    return sub_map, tuple(patterns)


CATEGORY_SUBREDDITS, _CATEGORY_KEYWORD_PATTERNS = load_category_subreddit_config()


@dataclass
class RedditComment:
    """A Reddit comment with optional top replies."""

    author: str
    score: int
    body: str
    replies: list["RedditComment"] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "author": self.author,
            "score": self.score,
            "body": self.body,
            "replies": [r.to_dict() for r in self.replies],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RedditComment":
        return cls(
            author=str(data.get("author", "[unknown]")),
            score=int(data.get("score", 0) or 0),
            body=str(data.get("body", "")),
            replies=[cls.from_dict(r) for r in (data.get("replies") or []) if isinstance(r, dict)],
        )


@dataclass
class RedditThread:
    """A Reddit discussion thread and its curated top comments."""

    thread_id: str
    title: str
    subreddit: str
    url: str
    score: int = 0
    num_comments: int = 0
    created_utc: dt.datetime | None = None
    selftext: str = ""
    comments: list[RedditComment] = field(default_factory=list)
    topic_title: str = ""

    @property
    def source_title(self) -> str:
        prefix = f"Reddit r/{self.subreddit}: "
        max_title = 190 - len(prefix)
        clean_title = self.title.strip()
        if len(clean_title) > max_title:
            clean_title = clean_title[: max_title - 3].rstrip() + "..."
        return f"{prefix}{clean_title}"

    def to_notebooklm_text(self) -> str:
        """Render the thread and its top comments as a clean Markdown source for NotebookLM."""
        lines: list[str] = [
            f"# Reddit Discussion: {self.title}",
            f"- **Subreddit:** r/{self.subreddit}",
            f"- **URL:** {self.url}",
            f"- **Score:** {self.score} | **Total Comments:** {self.num_comments}",
        ]
        if self.topic_title:
            lines.append(f"- **Related News Topic:** {self.topic_title}")
        if self.created_utc is not None:
            lines.append(f"- **Posted (UTC):** {self.created_utc.strftime('%Y-%m-%d %H:%M UTC')}")

        if self.selftext.strip():
            lines.extend(["", "## Original Post", self.selftext.strip()[:3000]])

        lines.extend(["", "## Top Community Comments"])
        if not self.comments:
            lines.append("(Comments could not be retrieved; refer to thread title and metadata.)")
        else:
            for idx, comment in enumerate(self.comments, start=1):
                body = comment.body.strip()
                lines.append(f"\n### Comment {idx} (u/{comment.author}, score: {comment.score})")
                lines.append(body)
                for reply in comment.replies:
                    reply_body = reply.body.strip().replace("\n", "\n> ")
                    lines.append(
                        f"\n> **Reply by u/{reply.author} (score: {reply.score}):**\n> {reply_body}"
                    )

        return "\n".join(lines).strip() + "\n"

    def to_dict(self) -> dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "title": self.title,
            "subreddit": self.subreddit,
            "url": self.url,
            "score": self.score,
            "num_comments": self.num_comments,
            "created_utc": self.created_utc.isoformat() if self.created_utc else None,
            "selftext": self.selftext,
            "comments": [c.to_dict() for c in self.comments],
            "topic_title": self.topic_title,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RedditThread":
        created = parse_article_timestamp(iso_str=str(data["created_utc"])) if data.get("created_utc") else None
        return cls(
            thread_id=str(data.get("thread_id", "")),
            title=str(data.get("title", "")),
            subreddit=str(data.get("subreddit", "")),
            url=str(data.get("url", "")),
            score=int(data.get("score", 0) or 0),
            num_comments=int(data.get("num_comments", 0) or 0),
            created_utc=created,
            selftext=str(data.get("selftext", "") or ""),
            comments=[RedditComment.from_dict(c) for c in (data.get("comments") or []) if isinstance(c, dict)],
            topic_title=str(data.get("topic_title", "") or ""),
        )


def render_combined_reddit_source(
    threads: Iterable[RedditThread],
    *,
    digest_title: str = "",
) -> tuple[str, str]:
    """Combine all matched Reddit threads into one structured Markdown source for NotebookLM."""
    unique_items: list[RedditThread] = []
    seen_ids: set[str] = set()
    for thread in threads:
        if thread.thread_id and thread.thread_id in seen_ids:
            continue
        if thread.thread_id:
            seen_ids.add(thread.thread_id)
        unique_items.append(thread)

    count = len(unique_items)
    thread_word = "thread" if count == 1 else "threads"
    source_title = f"Reddit Community Discussions ({count} {thread_word})"[:190]

    grouped: dict[str, list[RedditThread]] = {}
    for thread in unique_items:
        topic_label = thread.topic_title.strip() or "General Discussion"
        grouped.setdefault(topic_label, []).append(thread)

    lines: list[str] = ["# Reddit Community Discussions"]
    if digest_title.strip():
        lines.append(f"- **Digest:** {digest_title.strip()}")
    lines.append(f"- **Topics Covered:** {len(grouped)} | **Threads Included:** {count}")

    for topic_label, topic_threads in grouped.items():
        lines.extend(["", "---", f"## Topic: {topic_label}"])
        for thread in topic_threads:
            lines.extend(
                [
                    "",
                    f"### r/{thread.subreddit}: {thread.title}",
                    f"- **URL:** {thread.url}",
                    f"- **Score:** {thread.score} | **Total Comments:** {thread.num_comments}",
                ]
            )
            if thread.created_utc is not None:
                lines.append(f"- **Posted (UTC):** {thread.created_utc.strftime('%Y-%m-%d %H:%M UTC')}")
            if thread.selftext.strip():
                lines.extend(["", "#### Original Post", thread.selftext.strip()[:3000]])
            lines.extend(["", "#### Top Community Comments"])
            if not thread.comments:
                lines.append("(Comments could not be retrieved; refer to thread title and metadata.)")
            else:
                for idx, comment in enumerate(thread.comments, start=1):
                    lines.append(f"\n##### Comment {idx} (u/{comment.author}, score: {comment.score})")
                    lines.append(comment.body.strip())
                    for reply in comment.replies:
                        reply_body = reply.body.strip().replace("\n", "\n> ")
                        lines.append(
                            f"\n> **Reply by u/{reply.author} (score: {reply.score}):**\n> {reply_body}"
                        )

    return source_title, "\n".join(lines).strip() + "\n"


@dataclass(frozen=True)
class RedditTopicQuery:
    """A digest topic queued for Reddit discussion matching."""

    block_index: int
    label: str
    text: str
    section: str | None = None
    categories: tuple[str, ...] = ("Other",)


@dataclass
class RedditEnrichmentResult:
    """Summary of Reddit discussion threads matched and extracted across digest topics."""

    threads_by_block: dict[int, list[RedditThread]] = field(default_factory=dict)
    swept_count: int = 0
    eligible_count: int = 0
    subreddits: list[str] = field(default_factory=list)
    cached_subreddits: list[str] = field(default_factory=list)
    skipped_reason: str | None = None

    @property
    def total_threads(self) -> int:
        return sum(len(items) for items in self.threads_by_block.values())

    @property
    def unique_threads(self) -> list[RedditThread]:
        unique: list[RedditThread] = []
        seen: set[str] = set()
        for items in self.threads_by_block.values():
            for th in items:
                if th.thread_id not in seen:
                    seen.add(th.thread_id)
                    unique.append(th)
        return unique


class RedditMatchDecision(BaseModel):
    """Per-candidate exact-event verification produced by local Ollama."""

    index: int = Field(description="0-based index from CANDIDATE REDDIT THREADS.")
    same_event: bool = Field(
        description="True ONLY if the thread directly discusses the exact same specific event/story."
    )
    reason: str = Field(
        default="",
        description="Brief 1-sentence justification referencing shared concrete entities/actions.",
    )


class TopicRedditMatchSchema(BaseModel):
    """Structured per-topic Reddit match decisions returned by local Ollama."""

    matches: list[RedditMatchDecision] = Field(
        default_factory=list,
        description=(
            "Up to max_threads_per_topic verified exact-event decisions (`same_event=true`), "
            "ordered best-first, or [] if none discuss the exact same event."
        ),
    )
    thread_indices: list[int] = Field(
        default_factory=list,
        description="Optional fallback list of matching candidate indices (used only if `matches` is empty).",
    )


def infer_topic_categories(section: str | None, text: str) -> tuple[str, ...]:
    """Infer topic categories from a section heading, falling back to body text."""
    section_clean = re.sub(r"^#+\s*", "", (section or "")).strip()
    if section_clean:
        section_hits = [
            cat for cat, pattern in _CATEGORY_KEYWORD_PATTERNS if pattern.search(section_clean)
        ]
        if section_hits:
            return tuple(section_hits)

    text_hits = [cat for cat, pattern in _CATEGORY_KEYWORD_PATTERNS if pattern.search(text or "")]
    if text_hits:
        return tuple(text_hits)
    return ("Other",)


def select_subreddits_for_queries(
    queries: list[RedditTopicQuery],
    *,
    override_subreddits: Iterable[str] | None = None,
) -> list[str]:
    """Choose the deduplicated ordered list of subreddits to sweep for the digest topics."""
    seen_lower: set[str] = set()
    chosen: list[str] = []

    if override_subreddits:
        for raw in override_subreddits:
            cleaned = raw.strip().strip("/")
            if cleaned.lower().startswith("r/"):
                cleaned = cleaned[2:].strip("/")
            if not cleaned:
                continue
            key = cleaned.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                chosen.append(cleaned)
        if chosen:
            return chosen

    for query in queries:
        for cat in query.categories:
            for sub in CATEGORY_SUBREDDITS.get(cat, CATEGORY_SUBREDDITS["Other"]):
                key = sub.lower()
                if key not in seen_lower:
                    seen_lower.add(key)
                    chosen.append(sub)

    return chosen or ["worldnews", "news"]


def _is_truthy_flag(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes")
    return bool(val)


def parse_shreddit_posts(
    raw_posts: list[dict[str, Any]],
    *,
    fallback_subreddit: str = "reddit",
) -> list[RedditThread]:
    """Parse raw JS-extracted `<shreddit-post>` dictionaries into `RedditThread` objects."""
    threads: list[RedditThread] = []
    seen_ids: set[str] = set()

    for item in raw_posts:
        if not isinstance(item, dict):
            continue
        if _is_truthy_flag(item.get("nsfw")) or _is_truthy_flag(item.get("stickied")):
            continue

        title = str(item.get("title") or "").strip()
        permalink = str(item.get("permalink") or "").strip()
        if not title or not permalink:
            continue

        match = _PERMALINK_RE.search(permalink)
        if match:
            subreddit = match.group(1).strip()
            thread_id = match.group(2).strip()
        else:
            raw_sub = str(item.get("sub") or fallback_subreddit).strip()
            if raw_sub.lower().startswith("r/"):
                raw_sub = raw_sub[2:]
            subreddit = raw_sub or fallback_subreddit
            thread_id = permalink.rstrip("/").rsplit("/", 1)[-1][:24]

        if not thread_id or thread_id in seen_ids:
            continue
        seen_ids.add(thread_id)

        full_url = f"https://www.reddit.com{permalink}" if permalink.startswith("/") else permalink
        ts_raw = str(item.get("ts") or "").strip()
        created_dt = parse_article_timestamp(iso_str=ts_raw) if ts_raw else None

        try:
            score = int(item.get("score") or 0)
        except (TypeError, ValueError):
            score = 0
        try:
            num_comments = int(item.get("comments") or 0)
        except (TypeError, ValueError):
            num_comments = 0

        threads.append(
            RedditThread(
                thread_id=thread_id,
                title=title,
                subreddit=subreddit,
                url=full_url,
                score=score,
                num_comments=num_comments,
                created_utc=created_dt,
            )
        )

    return threads


def _clean_comment_body(raw: str, max_chars: int = 900) -> str:
    text = re.sub(r"\r\n?", "\n", raw).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text) > max_chars:
        text = text[: max_chars - 3].rstrip() + "..."
    return text


def parse_shreddit_comments(
    raw_comments: list[dict[str, Any]],
    *,
    max_comments: int = DEFAULT_REDDIT_MAX_COMMENTS,
    max_replies_per_comment: int = 2,
) -> list[RedditComment]:
    """Filter bots/deleted/stickied comments and construct `RedditComment` instances."""
    parsed: list[RedditComment] = []

    for item in raw_comments:
        if len(parsed) >= max_comments:
            break
        if not isinstance(item, dict) or _is_truthy_flag(item.get("stickied")):
            continue

        author = str(item.get("author") or "[unknown]").strip()
        body = str(item.get("body") or "").strip()
        if author.lower() in _IGNORED_AUTHORS or body.lower() in ("[deleted]", "[removed]", ""):
            continue

        try:
            score = int(item.get("score") or 0)
        except (TypeError, ValueError):
            score = 0

        replies: list[RedditComment] = []
        raw_replies = item.get("replies")
        if isinstance(raw_replies, list):
            for r_item in raw_replies:
                if len(replies) >= max_replies_per_comment:
                    break
                if not isinstance(r_item, dict) or _is_truthy_flag(r_item.get("stickied")):
                    continue
                r_author = str(r_item.get("author") or "[unknown]").strip()
                r_body = str(r_item.get("body") or "").strip()
                if (
                    r_author.lower() in _IGNORED_AUTHORS
                    or r_body.lower() in ("[deleted]", "[removed]", "")
                ):
                    continue
                try:
                    r_score = int(r_item.get("score") or 0)
                except (TypeError, ValueError):
                    r_score = 0
                replies.append(
                    RedditComment(
                        author=r_author,
                        score=r_score,
                        body=_clean_comment_body(r_body, max_chars=500),
                    )
                )

        parsed.append(
            RedditComment(
                author=author,
                score=score,
                body=_clean_comment_body(body, max_chars=900),
                replies=replies,
            )
        )

    return parsed


def load_reddit_feed_cache(
    candidate_paths: Path | Iterable[Path] = (LOCAL_REDDIT_CACHE_FILE,),
    *,
    max_age_minutes: float = DEFAULT_REDDIT_CACHE_MINUTES,
    now_utc: dt.datetime | None = None,
) -> dict[str, list[RedditThread]]:
    """Load non-expired cached subreddit feeds across candidate paths, keeping freshest per subreddit."""
    if max_age_minutes <= 0:
        return {}

    paths = [candidate_paths] if isinstance(candidate_paths, Path) else list(candidate_paths)
    now = now_utc or utc_now()
    if now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)

    best_by_sub: dict[str, tuple[dt.datetime, list[RedditThread]]] = {}
    max_age_sec = max_age_minutes * 60.0

    for path in paths:
        try:
            if not path.exists() or not path.is_file():
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue

        raw_subs = payload.get("subreddits") if isinstance(payload, dict) else None
        if not isinstance(raw_subs, dict):
            continue

        for sub_name, entry in raw_subs.items():
            if not isinstance(entry, dict):
                continue
            fetched_raw = str(entry.get("fetched_at") or "").strip()
            fetched_dt = parse_article_timestamp(iso_str=fetched_raw, now_utc=now) if fetched_raw else None
            if fetched_dt is None:
                continue
            age_sec = (now - fetched_dt).total_seconds()
            if age_sec < -300 or age_sec > max_age_sec:
                continue
            raw_threads = entry.get("threads")
            if not isinstance(raw_threads, list):
                continue
            threads = [
                RedditThread.from_dict(t)
                for t in raw_threads
                if isinstance(t, dict) and t.get("thread_id") and t.get("title")
            ]
            if not threads:
                continue
            sub_key = str(sub_name).strip().lower()
            prev = best_by_sub.get(sub_key)
            if prev is None or fetched_dt > prev[0]:
                best_by_sub[sub_key] = (fetched_dt, threads)

    return {sub_key: threads for sub_key, (_, threads) in best_by_sub.items()}


def save_reddit_feed_cache(
    cache_path: Path,
    fresh_by_sub: dict[str, list[RedditThread]],
    *,
    now_utc: dt.datetime | None = None,
) -> None:
    """Persist fresh subreddit sweeps to `cache_path` atomically, merging existing entries."""
    now = now_utc or utc_now()
    existing_subs: dict[str, Any] = {}
    try:
        if cache_path.exists():
            old_payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(old_payload, dict) and isinstance(old_payload.get("subreddits"), dict):
                existing_subs = dict(old_payload["subreddits"])
    except Exception:
        existing_subs = {}

    merged: dict[str, Any] = {}
    lower_to_key: dict[str, str] = {}
    for k, v in existing_subs.items():
        lk = str(k).lower()
        lower_to_key[lk] = str(k)
        merged[str(k)] = v

    for sub_name, threads in fresh_by_sub.items():
        if not threads:
            continue
        lk = sub_name.lower()
        old_key = lower_to_key.get(lk)
        if old_key and old_key != sub_name:
            merged.pop(old_key, None)
        lower_to_key[lk] = sub_name
        merged[sub_name] = {
            "fetched_at": now.isoformat(),
            "threads": [t.to_dict() for t in threads],
        }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps({"subreddits": merged}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(cache_path)


_EXTRACT_SHREDDIT_POSTS_JS = r"""
() => {
  const out = [];
  for (const post of document.querySelectorAll('shreddit-post')) {
    const title = post.getAttribute('post-title') || '';
    const permalink = post.getAttribute('permalink') || '';
    const score = parseInt(post.getAttribute('score') || '0', 10) || 0;
    const comments = parseInt(post.getAttribute('comment-count') || '0', 10) || 0;
    const sub = post.getAttribute('subreddit-prefixed-name') || '';
    const ts = post.getAttribute('created-timestamp') || '';
    const nsfw = post.hasAttribute('nsfw') || post.hasAttribute('is-nsfw');
    const stickied = post.hasAttribute('stickied') || post.hasAttribute('is-pinned');
    if (title && permalink) {
      out.push({ title, permalink, score, comments, sub, ts, nsfw, stickied });
    }
  }
  const snippet = (document.body ? document.body.innerText : '').slice(0, 240);
  return { posts: out, snippet };
}
"""

_EXTRACT_SHREDDIT_COMMENTS_JS = r"""
() => {
  const post = document.querySelector('shreddit-post');
  const selfEl = post ? post.querySelector('[slot="text-body"]') : null;
  const selftext = selfEl ? (selfEl.innerText || '').trim() : '';

  const comments = [];
  for (const el of document.querySelectorAll('shreddit-comment[depth="0"]')) {
    const author = el.getAttribute('author') || '[unknown]';
    const score = parseInt(el.getAttribute('score') || '0', 10) || 0;
    const stickied = el.hasAttribute('stickied') || el.hasAttribute('is-pinned');
    const bodySlot = Array.from(el.querySelectorAll('[slot="comment"]'))
      .find(s => s.closest('shreddit-comment') === el);
    const body = bodySlot ? (bodySlot.innerText || '').trim() : '';
    if (!body) continue;

    const replies = [];
    const childReplies = Array.from(el.querySelectorAll('shreddit-comment[depth="1"]'))
      .filter(r => r.parentElement && r.parentElement.closest('shreddit-comment') === el);
    for (const r of childReplies) {
      const rAuthor = r.getAttribute('author') || '[unknown]';
      const rScore = parseInt(r.getAttribute('score') || '0', 10) || 0;
      const rStickied = r.hasAttribute('stickied') || r.hasAttribute('is-pinned');
      const rSlot = Array.from(r.querySelectorAll('[slot="comment"]'))
        .find(s => s.closest('shreddit-comment') === r);
      const rBody = rSlot ? (rSlot.innerText || '').trim() : '';
      if (rBody) {
        replies.push({ author: rAuthor, score: rScore, body: rBody, stickied: rStickied });
      }
    }
    comments.push({ author, score, body, stickied, replies });
  }
  return { selftext, comments };
}
"""


async def _scrape_feed_on_page(
    page: Any,
    url: str,
    *,
    fallback_subreddit: str,
    scroll_steps: int,
) -> list[RedditThread]:
    """Navigate a single Playwright page to a subreddit feed and extract `<shreddit-post>` items."""
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=15000)
    except Exception as exc:
        print(f"    [~] Failed to load {url}: {exc}")
        return []

    for attempt in range(2):
        try:
            try:
                await page.wait_for_selector("shreddit-post", state="attached", timeout=10000)
            except Exception:
                pass

            prev_count = 0
            stagnant_steps = 0
            for _ in range(scroll_steps):
                cur_count = await page.evaluate(
                    "() => document.querySelectorAll('shreddit-post').length"
                )
                await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                await page.wait_for_timeout(1200)
                new_count = await page.evaluate(
                    "() => document.querySelectorAll('shreddit-post').length"
                )
                if new_count <= cur_count and new_count <= prev_count:
                    stagnant_steps += 1
                    if stagnant_steps >= 2:
                        break
                else:
                    stagnant_steps = 0
                prev_count = new_count

            payload = await page.evaluate(_EXTRACT_SHREDDIT_POSTS_JS)
            raw_posts = payload.get("posts") or []
            if not raw_posts:
                snippet = str(payload.get("snippet") or "").replace("\n", " ").strip()
                if "blocked by network security" in snippet.lower():
                    print(f"    [!] Reddit blocked {url}: {snippet[:140]}")
                return []
            return parse_shreddit_posts(raw_posts, fallback_subreddit=fallback_subreddit)
        except Exception as exc:
            if attempt == 0 and "Execution context was destroyed" in str(exc):
                await page.wait_for_timeout(1000)
                continue
            print(f"    [~] Feed extraction issue on r/{fallback_subreddit}: {exc}")
            return []
    return []


async def _scrape_subreddits_playwright(
    context: Any,
    subreddits: list[str],
    *,
    scroll_steps: int = 3,
    concurrency: int = 3,
) -> dict[str, list[RedditThread]]:
    """Sweep multiple subreddits concurrently in one Playwright BrowserContext."""
    sem = asyncio.Semaphore(max(1, concurrency))
    results: dict[str, list[RedditThread]] = {}

    async def _worker(sub: str) -> None:
        async with sem:
            page = await context.new_page()
            by_id: dict[str, RedditThread] = {}
            try:
                urls = [(f"https://www.reddit.com/r/{sub}/hot/", scroll_steps)]
                if sub in TOP_WEEK_HUB_SUBREDDITS:
                    urls.append((f"https://www.reddit.com/r/{sub}/top/?t=week", 1))

                for feed_url, steps in urls:
                    threads = await _scrape_feed_on_page(
                        page,
                        feed_url,
                        fallback_subreddit=sub,
                        scroll_steps=steps,
                    )
                    for t in threads:
                        existing = by_id.get(t.thread_id)
                        if existing is None or (t.num_comments, t.score) > (
                            existing.num_comments,
                            existing.score,
                        ):
                            by_id[t.thread_id] = t
            finally:
                await page.close()
            results[sub] = list(by_id.values())
            print(f"    [r/{sub}] Collected {len(results[sub])} unique thread(s).")

    await asyncio.gather(*(_worker(sub) for sub in subreddits))
    return results


async def _fetch_comments_on_page(
    page: Any,
    thread_url: str,
    *,
    max_comments: int = DEFAULT_REDDIT_MAX_COMMENTS,
    max_replies_per_comment: int = 2,
) -> tuple[str, list[RedditComment]]:
    """Open an individual Reddit thread page and extract OP selftext + top comments."""
    clean_url = thread_url.split("?", 1)[0].rstrip("/") + "/?sort=top"
    try:
        await page.goto(clean_url, wait_until="domcontentloaded", timeout=18000)
    except Exception:
        return ("", [])

    try:
        await page.wait_for_selector("shreddit-comment", state="attached", timeout=10000)
    except Exception:
        pass

    try:
        await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        await page.wait_for_timeout(1200)
        data = await page.evaluate(_EXTRACT_SHREDDIT_COMMENTS_JS)
    except Exception:
        return ("", [])

    selftext = str(data.get("selftext") or "").strip() if isinstance(data, dict) else ""
    raw_comments = (data.get("comments") or []) if isinstance(data, dict) else []
    comments = parse_shreddit_comments(
        raw_comments,
        max_comments=max_comments,
        max_replies_per_comment=max_replies_per_comment,
    )
    return (selftext, comments)


def _extract_overlap_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", text.lower())
        if tok not in _OVERLAP_STOP_WORDS
    }


def _filter_eligible_threads(
    all_threads: Iterable[RedditThread],
    *,
    min_comments: int,
    max_age_days: int,
    now_utc: dt.datetime | None = None,
) -> list[RedditThread]:
    """Deduplicate swept Reddit posts and retain recent threads meeting minimum engagement."""
    now = now_utc or utc_now()
    by_id: dict[str, RedditThread] = {}
    for thread in all_threads:
        existing = by_id.get(thread.thread_id)
        if existing is None or (thread.num_comments, thread.score) > (
            existing.num_comments,
            existing.score,
        ):
            by_id[thread.thread_id] = thread

    relaxed_floor = min(5, max(0, min_comments))
    eligible: list[RedditThread] = []
    for thread in by_id.values():
        if max_age_days > 0 and thread.created_utc is not None and not is_within_hours(
            thread.created_utc, max_age_days * 24.0, now_utc=now
        ):
            continue
        if thread.num_comments < relaxed_floor:
            continue
        eligible.append(thread)
    return eligible


def _compute_idf_weights(eligible_threads: list[RedditThread]) -> dict[str, float]:
    """Compute smoothed inverse-document-frequency weights across swept thread titles."""
    n_docs = len(eligible_threads)
    if n_docs == 0:
        return {}
    df: dict[str, int] = {}
    for thread in eligible_threads:
        for tok in _extract_overlap_tokens(thread.title):
            df[tok] = df.get(tok, 0) + 1
    return {
        tok: math.log((n_docs + 1) / (freq + 1)) + 1.0
        for tok, freq in df.items()
    }


def _has_strong_lexical_overlap(
    topic_tokens: set[str],
    thread_title: str,
    idf: dict[str, float],
    *,
    corpus_size: int,
) -> tuple[bool, float]:
    """Require specific multi-token or rare-entity overlap before sending candidates to Ollama."""
    overlap = topic_tokens & _extract_overlap_tokens(thread_title)
    if not overlap:
        return False, 0.0

    specific_overlap = {tok for tok in overlap if tok not in _GENERIC_NEWS_TOKENS}
    idf_score = sum(idf.get(tok, 1.0) for tok in overlap)
    if len(overlap) >= 2 and (specific_overlap or idf_score >= 3.5):
        return True, idf_score

    if len(specific_overlap) == 1:
        only_tok = next(iter(specific_overlap))
        tok_idf = idf.get(only_tok, 1.0)
        rare_threshold = min(2.2, math.log((max(1, corpus_size) + 1) / 2.0) + 0.95)
        if len(only_tok) >= 4 and tok_idf >= rare_threshold:
            return True, idf_score

    return False, 0.0


def shortlist_threads_for_topic(
    query: RedditTopicQuery,
    eligible_threads: list[RedditThread],
    *,
    min_comments: int = DEFAULT_REDDIT_MIN_COMMENTS,
    used_thread_ids: set[str] | None = None,
    max_shortlist: int = 10,
    idf_weights: dict[str, float] | None = None,
) -> list[RedditThread]:
    """Rank up to `max_shortlist` lexically overlapping Reddit candidates for one digest topic."""
    if not eligible_threads or max_shortlist <= 0:
        return []

    idf = idf_weights if idf_weights is not None else _compute_idf_weights(eligible_threads)
    topic_tokens = _extract_overlap_tokens(f"{query.label} {query.text}")
    if not topic_tokens:
        return []

    category_subs_lower: set[str] = set()
    for cat in query.categories:
        for sub in CATEGORY_SUBREDDITS.get(cat, CATEGORY_SUBREDDITS["Other"]):
            category_subs_lower.add(sub.lower())

    used = used_thread_ids or set()
    corpus_size = len(eligible_threads)
    scored: list[tuple[tuple[float, bool, int, int], RedditThread]] = []

    for thread in eligible_threads:
        if thread.thread_id in used:
            continue
        passed, idf_score = _has_strong_lexical_overlap(
            topic_tokens,
            thread.title,
            idf,
            corpus_size=corpus_size,
        )
        if not passed:
            continue
        if thread.subreddit.lower() in category_subs_lower:
            idf_score += 0.5
        scored.append(
            (
                (
                    round(idf_score, 3),
                    thread.num_comments >= min_comments,
                    thread.num_comments,
                    thread.score,
                ),
                thread,
            )
        )

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [thread for _, thread in scored[:max_shortlist]]


_OLLAMA_REDDIT_SYSTEM_INSTRUCTION = (
    "You are an ultra-strict news-discussion verifier. Populate `matches` with candidate Reddit threads "
    "that directly discuss the EXACT SAME specific news event, vote, policy announcement, court ruling, "
    "product deal, earnings release, or incident described in TARGET TOPIC.\n"
    "Strict rejection rules:\n"
    "- NEVER match merely because both mention the same country, political leader, "
    "company (Nvidia/Meta/Apple), or broad industry (AI/agents/markets).\n"
    "- NEVER match a different event or opposite market move (e.g., reject an older market drop for a rally, reject "
    "Cuba military planning for Israeli coalition politics, reject unrelated AI safety/startup stories for a specific bank AI rollout, "
    "and reject foreign Gaza/diplomacy threads for local domestic protests).\n"
    "- Only set `same_event=true` when the thread clearly covers the exact same event as TARGET TOPIC.\n"
    "- Prefer higher comment counts (>= preferred_min_comments) among true exact-event matches.\n"
    "- Return at most max_threads_per_topic entries with `same_event=true`, and when in doubt return `matches: []`."
)


def match_topic_threads_with_ollama(
    query: RedditTopicQuery,
    shortlist: list[RedditThread],
    *,
    model: str = DEFAULT_OLLAMA_MODEL,
    max_threads_per_topic: int = DEFAULT_REDDIT_MAX_THREADS,
    min_comments: int = DEFAULT_REDDIT_MIN_COMMENTS,
    ollama_client: Any = None,
) -> list[RedditThread]:
    """Use local Ollama (`qwen2.5:7b`) with structured JSON output to match threads to one topic."""
    if not shortlist or max_threads_per_topic <= 0:
        return []

    if ollama_client is None:
        import ollama as ollama_mod

        client = ollama_mod
    else:
        client = ollama_client

    candidate_lines = "\n".join(
        f"[{idx}] r/{th.subreddit} ({th.num_comments} comments): {th.title}"
        for idx, th in enumerate(shortlist)
    )
    user_prompt = (
        f"max_threads_per_topic={max_threads_per_topic}, preferred_min_comments={min_comments}\n"
        f"TARGET TOPIC ({query.label}):\n{query.text[:1400]}\n\n"
        f"CANDIDATE REDDIT THREADS:\n{candidate_lines}"
    )

    try:
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": _OLLAMA_REDDIT_SYSTEM_INSTRUCTION},
                {"role": "user", "content": user_prompt},
            ],
            format=TopicRedditMatchSchema.model_json_schema(),
            options={"temperature": 0.0, "num_ctx": 2048},
        )
        content = (
            response["message"]["content"]
            if isinstance(response, dict)
            else response.message.content
        )
        parsed = TopicRedditMatchSchema.model_validate_json(content)
    except Exception as exc:
        print(f"    [reddit] Ollama matching failed for {query.label}: {exc}")
        return []

    topic_tokens = _extract_overlap_tokens(f"{query.label} {query.text}")
    candidate_indices = (
        [m.index for m in parsed.matches if m.same_event]
        if parsed.matches
        else list(parsed.thread_indices)
    )

    picked: list[RedditThread] = []
    seen_idx: set[int] = set()
    for idx in candidate_indices:
        if len(picked) >= max_threads_per_topic:
            break
        if not isinstance(idx, int) or idx < 0 or idx >= len(shortlist) or idx in seen_idx:
            continue
        cand = shortlist[idx]
        if topic_tokens and not (topic_tokens & _extract_overlap_tokens(cand.title)):
            continue
        seen_idx.add(idx)
        cand.topic_title = query.label
        picked.append(cand)

    return picked


async def find_reddit_discussions(
    queries: list[RedditTopicQuery],
    *,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    max_threads_per_topic: int = DEFAULT_REDDIT_MAX_THREADS,
    min_comments: int = DEFAULT_REDDIT_MIN_COMMENTS,
    max_age_days: int = DEFAULT_REDDIT_MAX_AGE_DAYS,
    max_comments_per_thread: int = DEFAULT_REDDIT_MAX_COMMENTS,
    subreddits: Iterable[str] | None = None,
    cache_minutes: float = DEFAULT_REDDIT_CACHE_MINUTES,
    local_cache_path: Path = LOCAL_REDDIT_CACHE_FILE,
    shared_cache_paths: Iterable[Path] | None = None,
    ollama_client: Any = None,
    scrape_subreddits_fn: Callable[[list[str]], Awaitable[dict[str, list[RedditThread]]]] | None = None,
    fetch_comments_fn: Callable[[RedditThread], Awaitable[tuple[str, list[RedditComment]]]] | None = None,
    now_utc: dt.datetime | None = None,
) -> RedditEnrichmentResult:
    """Sweep subreddits in Playwright, match via local Ollama, and extract top community comments."""
    if not queries or max_threads_per_topic <= 0:
        return RedditEnrichmentResult()

    if ollama_client is None:
        ok, msg = await asyncio.to_thread(check_ollama_ready, ollama_model)
        if not ok:
            print(f"[reddit] Skipping Reddit discussions: {msg}")
            return RedditEnrichmentResult(skipped_reason=msg)

    now = now_utc or utc_now()
    target_subs = select_subreddits_for_queries(queries, override_subreddits=subreddits)
    cache_candidates = (
        list(shared_cache_paths)
        if shared_cache_paths is not None
        else [local_cache_path]
    )

    print(
        f"[reddit] Preparing discussions for {len(queries)} topic(s) "
        f"(min_comments={min_comments}, max_threads={max_threads_per_topic})..."
    )
    print(f"[reddit] Target subreddits ({len(target_subs)}): {', '.join('r/' + s for s in target_subs)}")

    cached_by_sub = (
        load_reddit_feed_cache(cache_candidates, max_age_minutes=cache_minutes, now_utc=now)
        if cache_minutes > 0
        else {}
    )
    threads_by_sub: dict[str, list[RedditThread]] = {}
    subs_to_scrape: list[str] = []
    cached_hits: list[str] = []

    for sub in target_subs:
        cached_list = cached_by_sub.get(sub.lower())
        if cached_list:
            threads_by_sub[sub] = cached_list
            cached_hits.append(sub)
        else:
            subs_to_scrape.append(sub)

    if cached_hits:
        print(
            f"[reddit] Reusing cached feeds (<={int(cache_minutes)}m) for: "
            + ", ".join("r/" + s for s in cached_hits)
        )

    pw_cm = None
    browser = None
    context = None

    async def _ensure_browser_context() -> Any:
        nonlocal pw_cm, browser, context
        if context is not None:
            return context
        from playwright.async_api import async_playwright

        pw_cm = async_playwright()
        pw = await pw_cm.__aenter__()
        browser = await pw.chromium.launch(headless=True)
        context = await browser.new_context(user_agent=BROWSER_USER_AGENT)
        return context

    try:
        if subs_to_scrape:
            print(
                f"[reddit] Sweeping {len(subs_to_scrape)} subreddit(s) via Playwright: "
                + ", ".join("r/" + s for s in subs_to_scrape)
            )
            if scrape_subreddits_fn is not None:
                fresh_by_sub = await scrape_subreddits_fn(subs_to_scrape)
            else:
                ctx = await _ensure_browser_context()
                fresh_by_sub = await _scrape_subreddits_playwright(ctx, subs_to_scrape)

            threads_by_sub.update(fresh_by_sub)
            non_empty_fresh = {sub: lst for sub, lst in fresh_by_sub.items() if lst}
            if cache_minutes > 0 and non_empty_fresh:
                try:
                    save_reddit_feed_cache(local_cache_path, non_empty_fresh, now_utc=now)
                except Exception:
                    pass

        all_swept: list[RedditThread] = [
            t for sub_threads in threads_by_sub.values() for t in sub_threads
        ]
        eligible_threads = _filter_eligible_threads(
            all_swept,
            min_comments=min_comments,
            max_age_days=max_age_days,
            now_utc=now,
        )
        print(
            f"[reddit] Pool ready: {len(all_swept)} swept post(s) -> "
            f"{len(eligible_threads)} recent active thread(s) (>= {min(5, max(0, min_comments))} comments)."
        )

        threads_by_block: dict[int, list[RedditThread]] = {}
        used_thread_ids: set[str] = set()
        if eligible_threads:
            idf_weights = _compute_idf_weights(eligible_threads)
            print(f"[reddit] Matching threads per topic with local Ollama ({ollama_model})...")
            for query in queries:
                shortlist = shortlist_threads_for_topic(
                    query,
                    eligible_threads,
                    min_comments=min_comments,
                    used_thread_ids=used_thread_ids,
                    max_shortlist=10,
                    idf_weights=idf_weights,
                )
                if not shortlist:
                    continue
                picked = await asyncio.to_thread(
                    match_topic_threads_with_ollama,
                    query,
                    shortlist,
                    model=ollama_model,
                    max_threads_per_topic=max_threads_per_topic,
                    min_comments=min_comments,
                    ollama_client=ollama_client,
                )
                if picked:
                    threads_by_block[query.block_index] = picked
                    for th in picked:
                        used_thread_ids.add(th.thread_id)

        unique_matched: dict[str, RedditThread] = {}
        for thread_list in threads_by_block.values():
            for th in thread_list:
                unique_matched.setdefault(th.thread_id, th)

        if unique_matched:
            print(
                f"[reddit] Extracting top comments from {len(unique_matched)} matched thread(s)..."
            )
            if fetch_comments_fn is not None:
                for th in unique_matched.values():
                    selftext, comments = await fetch_comments_fn(th)
                    if selftext and not th.selftext:
                        th.selftext = selftext
                    th.comments = comments
            else:
                ctx = await _ensure_browser_context()
                sem = asyncio.Semaphore(3)

                async def _extract_one(th: RedditThread) -> None:
                    async with sem:
                        page = await ctx.new_page()
                        try:
                            selftext, comments = await _fetch_comments_on_page(
                                page,
                                th.url,
                                max_comments=max_comments_per_thread,
                            )
                            if selftext and not th.selftext:
                                th.selftext = selftext
                            th.comments = comments
                        finally:
                            await page.close()

                await asyncio.gather(*(_extract_one(th) for th in unique_matched.values()))

        for query in queries:
            verified = threads_by_block.get(query.block_index, [])
            if verified:
                for th in verified:
                    print(
                        f"  [reddit] + {query.label} <- r/{th.subreddit}: {th.title[:68]} "
                        f"({th.num_comments} comments, extracted {len(th.comments)} top)"
                    )
            else:
                print(f"  [reddit] = {query.label}: 0 matching discussions found.")

        return RedditEnrichmentResult(
            threads_by_block=threads_by_block,
            swept_count=len(all_swept),
            eligible_count=len(eligible_threads),
            subreddits=target_subs,
            cached_subreddits=cached_hits,
        )
    except Exception as exc:
        reason = f"Reddit discussion enrichment failed: {exc}"
        print(f"[reddit] Warning: {reason}")
        return RedditEnrichmentResult(skipped_reason=reason)
    finally:
        if context is not None:
            await context.close()
        if browser is not None:
            await browser.close()
        if pw_cm is not None:
            await pw_cm.__aexit__(None, None, None)
