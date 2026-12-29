"""Unified Gemini topic grouping for clipboard digest stories + Google News dashboard articles."""

from __future__ import annotations

import datetime as dt
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from domain_classifier import get_paid_gemini_api_key
from google_news_enricher import DashboardArticle, parse_article_timestamp, utc_now
from reddit_enricher import infer_topic_categories
from smart_blacklist import normalize_domain

if TYPE_CHECKING:
    from digest_to_podcast import DigestBlock, ParsedDigest


DEFAULT_TOPIC_GEMINI_MODEL = "gemini-3.5-flash"
DEFAULT_CATEGORIES_FILE = Path(__file__).resolve().parent / "categories.json"

_DEFAULT_CATEGORY_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "US & Politics",
        "label_ru": "США и политика",
        "prompt_hint": "US domestic politics, Congress, Senate, White House, elections, courts, and US foreign policy decisions.",
        "aliases": ["us", "usa", "us news", "united states", "politics", "us politics", "global (usa focused) politics"],
    },
    {
        "name": "World News",
        "label_ru": "Мировые новости",
        "prompt_hint": "International politics, diplomacy, elections, conflicts, and foreign affairs around the globe.",
        "aliases": ["world", "international", "global", "foreign affairs"],
    },
    {
        "name": "Technology",
        "label_ru": "Технологии",
        "prompt_hint": "AI models and apps, software, chips and hardware, consumer tech, cybersecurity, and video games.",
        "aliases": ["tech", "ai", "software", "cybersecurity", "science & technology", "science and technology"],
    },
    {
        "name": "Economics",
        "label_ru": "Экономика",
        "prompt_hint": "Stock markets, central banks, interest rates, commodities, macroeconomy, corporate finance, layoffs, and startup funding.",
        "aliases": ["economy", "business", "finance", "finances", "markets"],
    },
    {
        "name": "Science & Culture",
        "label_ru": "Наука и культура",
        "prompt_hint": "Scientific discoveries, space, health, medicine, environment, movies, TV, books, arts, sports, and lifestyle.",
        "aliases": ["science", "culture", "entertainment", "sports", "health"],
    },
    {
        "name": "Other",
        "label_ru": "Разное",
        "prompt_hint": "Any notable story that does not clearly fit the categories above.",
        "aliases": ["misc", "general"],
    },
)


def load_category_definitions(
    path: Path = DEFAULT_CATEGORIES_FILE,
) -> tuple[tuple[str, ...], dict[str, str], dict[str, str], str]:
    """Load category names, Russian labels, aliases, and Gemini prompt hints.

    Reads optional `categories.json` if present, falling back to generic international defaults.
    """
    specs: list[dict[str, Any]] = [dict(s) for s in _DEFAULT_CATEGORY_SPECS]
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw_cats = raw.get("categories") if isinstance(raw, dict) else None
        if isinstance(raw_cats, list) and raw_cats:
            parsed_specs: list[dict[str, Any]] = []
            for entry in raw_cats:
                if not isinstance(entry, dict):
                    continue
                name = str(entry.get("name") or "").strip()
                if not name:
                    continue
                parsed_specs.append(
                    {
                        "name": name,
                        "label_ru": str(entry.get("label_ru") or name).strip(),
                        "prompt_hint": str(entry.get("prompt_hint") or "").strip(),
                        "aliases": [str(a).strip().lower() for a in (entry.get("aliases") or []) if str(a).strip()],
                    }
                )
            if parsed_specs:
                if not any(s["name"].lower() == "other" for s in parsed_specs):
                    parsed_specs.append(
                        {"name": "Other", "label_ru": "Разное", "prompt_hint": "Any other notable story.", "aliases": ["misc", "general"]}
                    )
                specs = parsed_specs

    names = tuple(s["name"] for s in specs)
    labels_ru = {s["name"]: s["label_ru"] for s in specs}
    aliases: dict[str, str] = {}
    hint_lines: list[str] = []
    for idx, s in enumerate(specs, start=1):
        for alias in s.get("aliases", ()):
            aliases[alias] = s["name"]
        desc = s.get("prompt_hint") or s["name"]
        hint_lines.append(f"{idx}. {s['name']}: {desc}")

    system_instruction = (
        "You are an expert news editor organizing curated digest stories and scraped headlines into specific, tightly-scoped topics.\n\n"
        "CATEGORIES (pick the single best category for each topic):\n"
        + "\n".join(hint_lines)
        + "\n\n"
        "GROUPING RULES:\n"
        "1. Merge 2+ story units into ONE topic whenever they report on the EXACT SAME specific real-world event, vote, announcement, leak, policy dispute, film/game release, or market reaction — including merging `[CURATED DIGEST]` stories with matching Google News headlines on that exact event!\n"
        "2. Keep distinct events as SEPARATE topics!\n"
        "   - NEVER create generic umbrella topics like \"Miscellaneous News\" or \"Tech Industry Updates\".\n"
        "   - NEVER merge separate `[CURATED DIGEST]` stories covering different events.\n"
        "3. Every single input unit ID MUST appear once and only once across `topics`. Never invent or drop IDs."
    )
    return names, labels_ru, aliases, system_instruction


MASTER_CATEGORIES, CATEGORY_LABELS_RU, _CATEGORY_ALIASES, _GEMINI_SYSTEM_INSTRUCTION = (
    load_category_definitions(DEFAULT_CATEGORIES_FILE)
)

CATEGORY_INDEX: dict[str, int] = {
    name: idx for idx, name in enumerate(MASTER_CATEGORIES, start=1)
}

_CATEGORY_LOOKUP: dict[str, str] = {name.lower(): name for name in MASTER_CATEGORIES}

_STOP_TOKENS: frozenset[str] = frozenset(
    {
        "about",
        "after",
        "amid",
        "another",
        "article",
        "articles",
        "around",
        "back",
        "because",
        "been",
        "before",
        "being",
        "between",
        "both",
        "breaking",
        "briefing",
        "business",
        "could",
        "culture",
        "daily",
        "december",
        "details",
        "does",
        "doesn",
        "during",
        "each",
        "entertainment",
        "even",
        "every",
        "exclusive",
        "film",
        "first",
        "following",
        "from",
        "good",
        "have",
        "here",
        "highlights",
        "html",
        "international",
        "into",
        "just",
        "latest",
        "life",
        "like",
        "live",
        "liveblog",
        "long",
        "look",
        "looks",
        "make",
        "makes",
        "many",
        "middleeast",
        "more",
        "most",
        "much",
        "must",
        "national",
        "near",
        "never",
        "news",
        "next",
        "night",
        "only",
        "other",
        "our",
        "over",
        "page",
        "pages",
        "part",
        "people",
        "politics",
        "post",
        "really",
        "report",
        "reports",
        "review",
        "reviews",
        "said",
        "same",
        "says",
        "shows",
        "some",
        "still",
        "story",
        "stories",
        "such",
        "take",
        "takes",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "time",
        "today",
        "told",
        "turn",
        "turns",
        "under",
        "update",
        "updates",
        "very",
        "want",
        "wants",
        "week",
        "weeks",
        "well",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "without",
        "world",
        "would",
        "year",
        "years",
        "your",
        "2025",
        "2026",
        "2027",
    }
)

def normalize_category(raw: str | None) -> str:
    """Map an LLM or digest section category string onto one of MASTER_CATEGORIES."""
    if not raw:
        return "Other"
    cleaned = re.sub(r"^\d+\.\s*", "", raw.lstrip("#").strip()).strip()
    lowered = cleaned.lower()
    if lowered in _CATEGORY_LOOKUP:
        return _CATEGORY_LOOKUP[lowered]
    if lowered in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[lowered]
    for canonical_lower, canonical in _CATEGORY_LOOKUP.items():
        if canonical_lower in lowered:
            return canonical
    return "Other"


@dataclass
class SelectableTopic:
    """A grouped news topic presented on the web selection page."""

    topic_id: str
    category: str
    title: str
    summary: str = ""
    articles: list[DashboardArticle] = field(default_factory=list)
    from_clipboard: bool = False
    clipboard_text: str = ""
    last_updated: dt.datetime | None = None
    title_ru: str = ""
    summary_ru: str = ""
    article_titles_ru: dict[str, str] = field(default_factory=dict)

    def recompute_last_updated(self) -> dt.datetime | None:
        timestamps = [a.published_at for a in self.articles if a.published_at is not None]
        self.last_updated = max(timestamps) if timestamps else None
        return self.last_updated

    def is_active(self, max_age_hours: float, *, now_utc: dt.datetime | None = None) -> bool:
        if self.from_clipboard or max_age_hours <= 0:
            return True
        return any(a.is_recent(max_age_hours, now_utc=now_utc) for a in self.articles)

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic_id": self.topic_id,
            "category": self.category,
            "title": self.title,
            "summary": self.summary,
            "articles": [a.to_dict() for a in self.articles],
            "from_clipboard": self.from_clipboard,
            "clipboard_text": self.clipboard_text,
            "last_updated": self.last_updated.isoformat() if self.last_updated else None,
            "title_ru": self.title_ru,
            "summary_ru": self.summary_ru,
            "article_titles_ru": dict(self.article_titles_ru),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SelectableTopic":
        raw_lu = data.get("last_updated")
        lu = parse_article_timestamp(str(raw_lu)) if raw_lu else None
        articles = [
            DashboardArticle.from_dict(item)
            for item in (data.get("articles") or [])
            if isinstance(item, dict)
        ]
        raw_titles_ru = data.get("article_titles_ru") or {}
        article_titles_ru = (
            {str(k): str(v) for k, v in raw_titles_ru.items()}
            if isinstance(raw_titles_ru, dict)
            else {}
        )
        obj = cls(
            topic_id=str(data.get("topic_id") or ""),
            category=str(data.get("category") or "Other"),
            title=str(data.get("title") or ""),
            summary=str(data.get("summary") or ""),
            articles=articles,
            from_clipboard=bool(data.get("from_clipboard", False)),
            clipboard_text=str(data.get("clipboard_text") or ""),
            last_updated=lu,
            title_ru=str(data.get("title_ru") or ""),
            summary_ru=str(data.get("summary_ru") or ""),
            article_titles_ru=article_titles_ru,
        )
        if obj.last_updated is None and obj.articles:
            obj.recompute_last_updated()
        return obj


class GroupedTopicSchema(BaseModel):
    """Single tightly-scoped news topic produced by Gemini structured grouping."""

    category: str = Field(
        description="One of the configured master news categories listed in the system prompt."
    )
    topic_title: str = Field(
        description=(
            "Concise, specific 3 to 10 word title naming the exact single story or event. "
            "Never generic like 'Miscellaneous News' or 'Tech Industry Updates'."
        )
    )
    summary: str = Field(description="One concise sentence summarizing this specific story.")
    unit_ids: list[int] = Field(
        description="Exact integer IDs of the input story units covering this EXACT same single event."
    )


class TopicGroupingResponse(BaseModel):
    """Structured JSON response from Gemini for topic grouping."""

    topics: list[GroupedTopicSchema]


@dataclass
class _StoryUnit:
    articles: list[DashboardArticle]
    from_clipboard: bool = False
    clipboard_title: str = ""
    clipboard_summary: str = ""
    clipboard_text: str = ""
    clipboard_category: str = "Other"


def _clean_singleton_title(title: str, max_len: int = 90) -> str:
    cleaned = re.sub(r"\s+", " ", title).strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def _split_clipboard_headline_and_summary(text: str) -> tuple[str, str]:
    collapsed = re.sub(r"\s+", " ", text).strip()
    if not collapsed:
        return ("Digest Story", "")
    first_line = text.splitlines()[0].strip()
    if ":" in first_line[:140]:
        head, tail = first_line.split(":", 1)
        rest_lines = "\n".join(text.splitlines()[1:]).strip()
        summary = " ".join(part for part in (tail.strip(), rest_lines) if part).strip()
        if not summary:
            summary = collapsed
        if len(summary) > 320:
            summary = summary[:317].rstrip() + "..."
        return (head.strip() or _clean_singleton_title(collapsed), summary)

    head = _clean_singleton_title(collapsed, max_len=100)
    summary = collapsed if len(collapsed) <= 320 else collapsed[:317].rstrip() + "..."
    return (head, summary)


def _meaningful_tokens(article: DashboardArticle) -> set[str]:
    """Extract meaningful normalized tokens from both title and URL slug for coherence checks."""
    slug = urlparse(article.url).path.replace("/", " ").replace("-", " ").replace("_", " ")
    combined = f"{article.title} {slug}".lower()
    raw_words = re.findall(r"[a-z0-9]{4,}", combined)
    return {w for w in raw_words if w not in _STOP_TOKENS and not w.isdigit()}


def _articles_share_token(tokens_a: set[str], tokens_b: set[str]) -> bool:
    """Return True if two token sets share an exact token or a 5+-char prefix stem."""
    if tokens_a & tokens_b:
        return True
    for ta in tokens_a:
        if len(ta) < 5:
            continue
        pref = ta[:5]
        for tb in tokens_b:
            if len(tb) >= 5 and tb.startswith(pref):
                return True
    return False


def _build_coherent_units(articles: list[DashboardArticle]) -> list[list[DashboardArticle]]:
    """Pre-merge verified Google News `cluster_id` groups after splitting incoherent outliers."""
    if not articles:
        return []

    by_cluster: dict[str, list[tuple[int, DashboardArticle]]] = {}
    units_with_order: list[tuple[int, list[DashboardArticle]]] = []

    for idx, art in enumerate(articles):
        if art.cluster_id:
            by_cluster.setdefault(art.cluster_id, []).append((idx, art))
        else:
            units_with_order.append((idx, [art]))

    for _cid, indexed_members in by_cluster.items():
        if len(indexed_members) == 1:
            idx, art = indexed_members[0]
            units_with_order.append((idx, [art]))
            continue

        n = len(indexed_members)
        token_sets = [_meaningful_tokens(art) for _, art in indexed_members]
        adj: list[list[int]] = [[] for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if _articles_share_token(token_sets[i], token_sets[j]):
                    adj[i].append(j)
                    adj[j].append(i)

        visited = [False] * n
        for start in range(n):
            if visited[start]:
                continue
            stack = [start]
            visited[start] = True
            comp_indices: list[int] = []
            while stack:
                cur = stack.pop()
                comp_indices.append(cur)
                for nxt in adj[cur]:
                    if not visited[nxt]:
                        visited[nxt] = True
                        stack.append(nxt)
            comp_items = [indexed_members[k] for k in sorted(comp_indices)]
            first_orig_idx = min(orig_i for orig_i, _ in comp_items)
            units_with_order.append((first_orig_idx, [art for _, art in comp_items]))

    units_with_order.sort(key=lambda pair: pair[0])
    return [unit for _, unit in units_with_order]


def _pick_representative_article(articles: list[DashboardArticle]) -> DashboardArticle:
    return max(
        articles,
        key=lambda a: (
            a.published_at is not None,
            a.published_at.timestamp() if a.published_at is not None else 0.0,
        ),
    )


def _format_unit_line(unit_id: int, unit: _StoryUnit) -> str:
    if unit.from_clipboard:
        return (
            f"[{unit_id}] [CURATED DIGEST | {unit.clipboard_category}] "
            f"{unit.clipboard_title}: {unit.clipboard_summary[:180]}"
        )
    rep = _pick_representative_article(unit.articles)
    if len(unit.articles) == 1:
        return f"[{unit_id}] {rep.title} ({rep.domain})"
    others = [a.title for a in unit.articles if a is not rep]
    extra_hint = f" / Also: {others[0][:80]}" if others else ""
    return f"[{unit_id}] [{len(unit.articles)} articles] {rep.title} ({rep.domain}){extra_hint}"


def _call_gemini_grouping(
    client: Any,
    model: str,
    unit_items: list[tuple[int, _StoryUnit]],
    *,
    max_attempts: int = 3,
) -> TopicGroupingResponse:
    from google.genai import types

    lines = [_format_unit_line(uid, unit) for uid, unit in unit_items]
    user_prompt = (
        f"Organize these {len(unit_items)} story units into categories and specific same-event topics:\n\n"
        + "\n".join(lines)
    )
    config = types.GenerateContentConfig(
        system_instruction=_GEMINI_SYSTEM_INSTRUCTION,
        response_mime_type="application/json",
        response_schema=TopicGroupingResponse,
        temperature=0.0,
    )

    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=user_prompt,
                config=config,
            )
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, TopicGroupingResponse):
                return parsed
            return TopicGroupingResponse.model_validate_json(response.text)
        except Exception as exc:
            last_exc = exc
            if attempt < max_attempts:
                wait_sec = 3 * attempt
                print(f"  [gemini retry {attempt}/{max_attempts}] {exc} — retrying in {wait_sec}s...")
                time.sleep(wait_sec)
    assert last_exc is not None
    raise last_exc


def _hydrate_topics_from_gemini(
    parsed: TopicGroupingResponse,
    units_by_id: dict[int, _StoryUnit],
) -> tuple[list[SelectableTopic], list[tuple[int, _StoryUnit]]]:
    used_unit_ids: set[int] = set()
    hydrated: list[SelectableTopic] = []

    for grp in parsed.topics:
        clipboard_units: list[_StoryUnit] = []
        gnews_articles: list[DashboardArticle] = []
        seen_urls: set[str] = set()
        merged_articles: list[DashboardArticle] = []

        for uid in grp.unit_ids:
            unit = units_by_id.get(uid)
            if unit is None or uid in used_unit_ids:
                continue
            used_unit_ids.add(uid)
            if unit.from_clipboard:
                clipboard_units.append(unit)
                for art in unit.articles:
                    if art.url not in seen_urls:
                        seen_urls.add(art.url)
                        merged_articles.append(art)
            else:
                for art in unit.articles:
                    gnews_articles.append(art)

        for art in gnews_articles:
            if art.url not in seen_urls:
                seen_urls.add(art.url)
                merged_articles.append(art)

        if not merged_articles and not clipboard_units:
            continue

        is_clipboard = bool(clipboard_units)
        if is_clipboard:
            first_cb = clipboard_units[0]
            title = first_cb.clipboard_title or grp.topic_title.strip()
            summary = first_cb.clipboard_summary or grp.summary.strip()
            clipboard_text = "\n\n".join(
                u.clipboard_text for u in clipboard_units if u.clipboard_text.strip()
            ).strip()
            category = normalize_category(grp.category or first_cb.clipboard_category)
        else:
            rep = _pick_representative_article(merged_articles)
            title = grp.topic_title.strip() or _clean_singleton_title(rep.title)
            summary = grp.summary.strip() or rep.title
            clipboard_text = ""
            category = normalize_category(grp.category)

        hydrated.append(
            SelectableTopic(
                topic_id="",
                category=category,
                title=title,
                summary=summary,
                articles=merged_articles,
                from_clipboard=is_clipboard,
                clipboard_text=clipboard_text,
            )
        )

    omitted = [(uid, unit) for uid, unit in units_by_id.items() if uid not in used_unit_ids]
    return hydrated, omitted


def _sort_and_index_topics(
    topics: list[SelectableTopic],
    *,
    max_age_hours: float = 48.0,
    now_utc: dt.datetime | None = None,
) -> list[SelectableTopic]:
    now = now_utc or utc_now()
    active: list[SelectableTopic] = []
    for topic in topics:
        topic.recompute_last_updated()
        if topic.is_active(max_age_hours, now_utc=now):
            active.append(topic)

    by_category: dict[str, list[SelectableTopic]] = {cat: [] for cat in MASTER_CATEGORIES}
    for topic in active:
        by_category.setdefault(normalize_category(topic.category), []).append(topic)

    ordered: list[SelectableTopic] = []
    for cat_num, category in enumerate(MASTER_CATEGORIES, start=1):
        cat_topics = by_category.get(category, [])
        cat_topics.sort(
            key=lambda t: (
                not t.from_clipboard,
                -(t.last_updated.timestamp() if t.last_updated is not None else 0.0),
                -len(t.articles),
            )
        )
        for idx, topic in enumerate(cat_topics, start=1):
            topic.category = category
            topic.topic_id = f"{cat_num}.{idx}"
            ordered.append(topic)

    return ordered


def _clipboard_block_to_unit(
    block: Any,
    *,
    now: dt.datetime,
    next_id_start: int,
) -> tuple[_StoryUnit, int]:
    cb_title, cb_summary = _split_clipboard_headline_and_summary(block.text)
    inferred = infer_topic_categories(getattr(block, "section", None), block.text)
    cb_category = inferred[0] if inferred else "Other"
    articles: list[DashboardArticle] = []
    cur_id = next_id_start
    for url in getattr(block, "urls", ()):
        articles.append(
            DashboardArticle(
                id=cur_id,
                title=cb_title,
                url=url,
                domain=normalize_domain(url),
                published_at=now,
                time_text="Digest",
            )
        )
        cur_id += 1
    return (
        _StoryUnit(
            articles=articles,
            from_clipboard=True,
            clipboard_title=cb_title,
            clipboard_summary=cb_summary,
            clipboard_text=block.text,
            clipboard_category=cb_category,
        ),
        cur_id,
    )


def build_selectable_topics(
    parsed_digest: Any | None,
    dashboard_articles: list[DashboardArticle],
    *,
    model: str = DEFAULT_TOPIC_GEMINI_MODEL,
    max_age_hours: float = 48.0,
    now_utc: dt.datetime | None = None,
    gemini_client: Any = None,
    api_key: str | None = None,
) -> list[SelectableTopic]:
    """Combine clipboard digest topics + Google News articles into grouped `SelectableTopic`s."""
    now = now_utc or utc_now()
    units: list[_StoryUnit] = []
    clipboard_urls: set[str] = set()
    next_art_id = 0

    if parsed_digest is not None:
        for block in getattr(parsed_digest, "blocks", ()):
            if getattr(block, "kind", None) != "topic":
                continue
            unit, next_art_id = _clipboard_block_to_unit(block, now=now, next_id_start=next_art_id)
            units.append(unit)
            for art in unit.articles:
                clipboard_urls.add(art.url)

    filtered_dashboard: list[DashboardArticle] = []
    seen_dash_urls: set[str] = set(clipboard_urls)
    for art in dashboard_articles:
        if not art.url or art.url in seen_dash_urls:
            continue
        seen_dash_urls.add(art.url)
        filtered_dashboard.append(art)

    # Fast path: only clipboard digest stories exist (no Google News articles to merge).
    if not filtered_dashboard:
        direct_topics = [
            SelectableTopic(
                topic_id="",
                category=normalize_category(u.clipboard_category),
                title=u.clipboard_title,
                summary=u.clipboard_summary,
                articles=list(u.articles),
                from_clipboard=True,
                clipboard_text=u.clipboard_text,
            )
            for u in units
        ]
        return _sort_and_index_topics(direct_topics, max_age_hours=max_age_hours, now_utc=now)

    gnews_groups = _build_coherent_units(filtered_dashboard)
    premerged_count = sum(1 for grp in gnews_groups if len(grp) > 1)
    if premerged_count:
        print(
            f"[gemini] Pre-merged {len(filtered_dashboard)} Google News article(s) into "
            f"{len(gnews_groups)} story unit(s) ({premerged_count} coherent cluster(s))."
        )
    for grp in gnews_groups:
        units.append(_StoryUnit(articles=grp, from_clipboard=False))

    if gemini_client is None:
        from google import genai

        key = api_key or get_paid_gemini_api_key()
        client = genai.Client(api_key=key)
    else:
        client = gemini_client

    indexed_units = list(enumerate(units))
    units_by_id = dict(indexed_units)

    print(f"[gemini] Grouping {len(indexed_units)} story unit(s) into topics with {model}...")
    response = _call_gemini_grouping(client, model, indexed_units)
    raw_topics, omitted = _hydrate_topics_from_gemini(response, units_by_id)

    if omitted:
        print(f"[gemini] Recovering {len(omitted)} omitted story unit(s)...")
        try:
            retry_resp = _call_gemini_grouping(client, model, omitted)
            recovered, still_omitted = _hydrate_topics_from_gemini(retry_resp, dict(omitted))
            raw_topics.extend(recovered)
            omitted = still_omitted
        except Exception:
            pass

    for _uid, unit in omitted:
        if unit.from_clipboard:
            raw_topics.append(
                SelectableTopic(
                    topic_id="",
                    category=normalize_category(unit.clipboard_category),
                    title=unit.clipboard_title,
                    summary=unit.clipboard_summary,
                    articles=list(unit.articles),
                    from_clipboard=True,
                    clipboard_text=unit.clipboard_text,
                )
            )
        else:
            rep = _pick_representative_article(unit.articles)
            raw_topics.append(
                SelectableTopic(
                    topic_id="",
                    category="Other",
                    title=_clean_singleton_title(rep.title),
                    summary=rep.title,
                    articles=list(unit.articles),
                    from_clipboard=False,
                )
            )

    total_before = len(raw_topics)
    sorted_topics = _sort_and_index_topics(raw_topics, max_age_hours=max_age_hours, now_utc=now)
    dropped_stale = total_before - len(sorted_topics)
    if max_age_hours > 0 and dropped_stale > 0:
        print(
            f"[gemini] Retained {len(sorted_topics)} active topic(s) "
            f"(filtered out {dropped_stale} Google News topic(s) older than {int(max_age_hours)}h)."
        )
    else:
        print(f"[gemini] Organized into {len(sorted_topics)} selectable topic(s).")
    return sorted_topics


def selectable_topics_to_parsed_digest(
    selected_topics: list[SelectableTopic],
    *,
    title: str,
    excluded_note: str | None = None,
) -> "ParsedDigest":
    """Convert selected `SelectableTopic` objects back into a `ParsedDigest` for publishing."""
    main_mod = sys.modules.get("digest_to_podcast") or sys.modules.get("__main__")
    if (
        main_mod is not None
        and hasattr(main_mod, "ParsedDigest")
        and hasattr(main_mod, "DigestBlock")
    ):
        ParsedDigestCls = main_mod.ParsedDigest
        DigestBlockCls = main_mod.DigestBlock
    else:
        from digest_to_podcast import DigestBlock as DigestBlockCls, ParsedDigest as ParsedDigestCls

    grouped: dict[str, list[SelectableTopic]] = {cat: [] for cat in MASTER_CATEGORIES}
    for topic in selected_topics:
        grouped.setdefault(normalize_category(topic.category), []).append(topic)

    blocks: list["DigestBlock"] = []
    all_urls: list[str] = []
    seen_all: set[str] = set()

    for category in MASTER_CATEGORIES:
        cat_topics = grouped.get(category, [])
        if not cat_topics:
            continue
        section_str = f"### {category}"
        blocks.append(
            DigestBlockCls(kind="heading", text=section_str, section=section_str)
        )
        for topic in cat_topics:
            topic_urls: list[str] = []
            seen_topic: set[str] = set()
            for art in topic.articles:
                u = (art.url or "").strip()
                if not u:
                    continue
                if u not in seen_topic:
                    seen_topic.add(u)
                    topic_urls.append(u)
                if u not in seen_all:
                    seen_all.add(u)
                    all_urls.append(u)

            if topic.clipboard_text.strip():
                topic_text = topic.clipboard_text.strip()
            elif topic.summary.strip() and topic.summary.strip() != topic.title.strip():
                topic_text = f"{topic.title.strip()}: {topic.summary.strip()}"
            else:
                topic_text = topic.title.strip()

            blocks.append(
                DigestBlockCls(
                    kind="topic",
                    text=topic_text,
                    urls=tuple(topic_urls),
                    section=section_str,
                )
            )

    prompt = "\n\n".join(block.text for block in blocks if block.text).strip()
    return ParsedDigestCls(
        title=title,
        urls=all_urls,
        prompt=prompt,
        excluded_note=excluded_note,
        blocks=tuple(blocks),
    )
