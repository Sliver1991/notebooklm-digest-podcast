"""Zero-token Russian translation helpers using free Google Translate & MyMemory endpoints."""

from __future__ import annotations

import asyncio
import datetime as dt
import re
import urllib.parse
from typing import TYPE_CHECKING, Iterable

import httpx

from google_news_enricher import utc_now

if TYPE_CHECKING:
    from topic_grouper import SelectableTopic


GOOGLE_CLIENTS5_URL = "https://clients5.google.com/translate_a/t"
MYMEMORY_URL = "https://api.mymemory.translated.net/get"


def is_predominantly_cyrillic(text: str) -> bool:
    """Return True if at least 60% of alphabetic characters in `text` are Cyrillic."""
    cyrillic = len(re.findall(r"[\u0400-\u04FF]", text))
    other_alpha = len(re.findall(r"[A-Za-z\u0590-\u05FF\u0600-\u06FF]", text))
    total = cyrillic + other_alpha
    if total == 0:
        return False
    return (cyrillic / total) >= 0.6


def format_relative_age_ru(
    dt_utc: dt.datetime | None,
    *,
    now_utc: dt.datetime | None = None,
    from_clipboard: bool = False,
) -> str:
    """Format a UTC timestamp into a concise Russian relative-age label."""
    if dt_utc is None:
        return "Из дайджеста" if from_clipboard else "Недавно"
    now = now_utc or utc_now()
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=dt.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)

    delta_sec = (now - dt_utc).total_seconds()
    if delta_sec < 60:
        return "Только что"
    minutes = int(delta_sec // 60)
    if minutes < 60:
        return f"{minutes} мин назад"
    hours = int(delta_sec // 3600)
    if hours < 24:
        return f"{hours} ч назад"
    days = int(delta_sec // 86400)
    if days == 1:
        return "Вчера"
    if days < 14:
        return f"{days} дн назад"
    return dt_utc.strftime("%d.%m.%Y")


def _detect_source_lang(text: str) -> str:
    """Detect whether `text` is predominantly Hebrew, Arabic, or Latin/English."""
    hebrew = len(re.findall(r"[\u0590-\u05FF]", text))
    arabic = len(re.findall(r"[\u0600-\u06FF]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if hebrew > 0 and hebrew >= latin:
        return "he"
    if arabic > 0 and arabic >= latin:
        return "ar"
    return "en"


def _extract_clients5_batch(payload: object, expected_len: int) -> list[str] | None:
    if not isinstance(payload, list) or len(payload) != expected_len:
        return None
    results: list[str] = []
    for entry in payload:
        val: str | None = None
        if isinstance(entry, str):
            val = entry.strip()
        elif isinstance(entry, (list, tuple)) and entry and isinstance(entry[0], str):
            val = entry[0].strip()
        if not val:
            return None
        results.append(val)
    return results


async def _fetch_clients5_batch(
    client: httpx.AsyncClient,
    items: list[str],
    *,
    target_lang: str = "ru",
) -> list[str] | None:
    params: list[tuple[str, str]] = [
        ("client", "dict-chrome-ex"),
        ("sl", "auto"),
        ("tl", target_lang),
    ]
    params.extend(("q", item) for item in items)
    resp = await client.get(GOOGLE_CLIENTS5_URL, params=params)
    resp.raise_for_status()
    return _extract_clients5_batch(resp.json(), len(items))


async def _fetch_mymemory_single(
    client: httpx.AsyncClient,
    text: str,
    *,
    target_lang: str = "ru",
) -> str | None:
    if len(text) > 480:
        return None
    src_lang = _detect_source_lang(text)
    resp = await client.get(
        MYMEMORY_URL,
        params={
            "q": text,
            "langpair": f"{src_lang}|{target_lang}",
        },
    )
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, dict) or data.get("responseStatus") != 200:
        return None
    resp_data = data.get("responseData")
    if not isinstance(resp_data, dict):
        return None
    translated = resp_data.get("translatedText")
    if not isinstance(translated, str):
        return None
    stripped = translated.strip()
    if not stripped or "MYMEMORY WARNING" in stripped.upper():
        return None
    return stripped


async def translate_texts_to_russian(
    texts: Iterable[str],
    *,
    timeout: float = 10.0,
    max_batch_chars: int = 1800,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[str]:
    """Translate an iterable of strings to Russian (`0` LLM tokens).

    - Deduplicates identical inputs and skips empty / already-Russian strings.
    - Packs multiple items per GET request using repeated `q` params against
      Google Translate (`clients5.google.com`) with safe URL-length limits.
    - Falls back cleanly to per-item `clients5` / MyMemory requests on HTTP or
      shape errors, and leaves the original string intact on total failure.
    """
    originals = [t if isinstance(t, str) else str(t or "") for t in texts]
    if not originals:
        return []

    unique_to_translate: list[str] = []
    seen_norm: dict[str, str] = {}
    translated_map: dict[str, str] = {}

    for raw in originals:
        norm = re.sub(r"\s+", " ", raw).strip()
        seen_norm[raw] = norm
        if not norm or is_predominantly_cyrillic(norm):
            translated_map[norm] = raw
            continue
        if norm not in translated_map:
            translated_map[norm] = raw  # default fallback
            unique_to_translate.append(norm)

    if not unique_to_translate:
        return originals

    # Build chunks bounded by item count, raw chars, and URL-encoded query length.
    batches: list[list[str]] = []
    cur_batch: list[str] = []
    cur_chars = 0
    cur_encoded_chars = 0
    for item in unique_to_translate:
        item_len = len(item)
        item_encoded_len = len(urllib.parse.quote(item, safe="")) + 4
        if cur_batch and (
            len(cur_batch) >= 20
            or cur_chars + item_len > max_batch_chars
            or cur_encoded_chars + item_encoded_len > 3500
        ):
            batches.append(cur_batch)
            cur_batch = [item]
            cur_chars = item_len
            cur_encoded_chars = item_encoded_len
        else:
            cur_batch.append(item)
            cur_chars += item_len
            cur_encoded_chars += item_encoded_len
    if cur_batch:
        batches.append(cur_batch)

    sem = asyncio.Semaphore(4)

    async def _translate_single(
        client: httpx.AsyncClient,
        item: str,
        *,
        try_clients5: bool = True,
    ) -> None:
        if try_clients5:
            try:
                async with sem:
                    res_list = await _fetch_clients5_batch(client, [item])
                if res_list and res_list[0]:
                    translated_map[item] = res_list[0]
                    return
            except Exception:
                pass
        try:
            async with sem:
                mm_res = await _fetch_mymemory_single(client, item)
            if mm_res:
                translated_map[item] = mm_res
        except Exception:
            pass

    async def _translate_batch(client: httpx.AsyncClient, batch: list[str]) -> None:
        rate_limited = False
        try:
            async with sem:
                res_list = await _fetch_clients5_batch(client, batch)
            if res_list is not None:
                for src_item, ru_text in zip(batch, res_list):
                    translated_map[src_item] = ru_text
                return
        except httpx.HTTPStatusError as exc:
            if exc.response is not None and exc.response.status_code == 429:
                rate_limited = True
        except Exception:
            pass

        if rate_limited:
            await asyncio.gather(
                *(_translate_single(client, item, try_clients5=False) for item in batch)
            )
            return

        if len(batch) > 1:
            await asyncio.gather(
                *(_translate_single(client, item, try_clients5=True) for item in batch)
            )
        else:
            await _translate_single(client, batch[0], try_clients5=False)

    try:
        async with httpx.AsyncClient(
            timeout=timeout,
            transport=transport,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                )
            },
        ) as client:
            await asyncio.gather(*(_translate_batch(client, batch) for batch in batches))
    except Exception:
        # Leave default original strings intact if client setup failed.
        pass

    return [translated_map.get(seen_norm[raw], raw) for raw in originals]


async def translate_topics_to_russian(
    topics: list["SelectableTopic"],
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """Populate `title_ru`, `summary_ru`, and `article_titles_ru` on `topics` in-place."""
    if not topics:
        return

    all_inputs: list[str] = []
    for topic in topics:
        if topic.title.strip():
            all_inputs.append(topic.title)
        if topic.summary.strip():
            all_inputs.append(topic.summary)
        for art in topic.articles:
            if art.title.strip():
                all_inputs.append(art.title)

    if not all_inputs:
        return

    translated = await translate_texts_to_russian(all_inputs, transport=transport)
    lookup = dict(zip(all_inputs, translated))

    for topic in topics:
        topic.title_ru = lookup.get(topic.title, topic.title)
        topic.summary_ru = lookup.get(topic.summary, topic.summary)
        for art in topic.articles:
            if art.url and art.title:
                topic.article_titles_ru[art.url] = lookup.get(art.title, art.title)
