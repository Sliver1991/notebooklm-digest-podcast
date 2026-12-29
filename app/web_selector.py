"""Ephemeral mobile-first Russian topic selector HTTP server + Cloudflare Quick Tunnel."""

from __future__ import annotations

import asyncio
import datetime as dt
import html
import json
import queue
import re
import secrets
import shutil
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Literal

from google_news_enricher import utc_now
from notifier import (
    DEFAULT_SELECT_MESSAGE,
    NotificationConfig,
    is_placeholder_recipient,
    send_whatsapp_notification,
)
from topic_grouper import CATEGORY_LABELS_RU, MASTER_CATEGORIES, SelectableTopic, normalize_category
from translator import format_relative_age_ru
from windows_notifier import send_windows_notification


DEFAULT_SELECT_TIMEOUT_MINUTES = 240.0
DEFAULT_SELECT_LINK_DELAY_SECONDS = 10.0
TRYCLOUDFLARE_URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com", re.IGNORECASE)

TunnelMode = Literal["auto", "docker", "cloudflared", "none"]

_RU_MONTHS_GENITIVE: tuple[str, ...] = (
    "",
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
)


def _format_ru_date(d: dt.date | None = None) -> str:
    cur = d or dt.date.today()
    return f"{cur.day} {_RU_MONTHS_GENITIVE[cur.month]} {cur.year}"


def _ru_plural(n: int, form1: str, form2: str, form5: str) -> str:
    mod10 = abs(n) % 10
    mod100 = abs(n) % 100
    if 11 <= mod100 <= 14:
        return form5
    if mod10 == 1:
        return form1
    if 2 <= mod10 <= 4:
        return form2
    return form5


def _format_en_date(d: dt.date | None = None) -> str:
    cur = d or dt.date.today()
    return cur.strftime("%B %d, %Y").replace(" 0", " ")


def _en_plural(n: int, singular: str, plural: str) -> str:
    return singular if abs(n) == 1 else plural


def _format_relative_age_en(
    dt_utc: dt.datetime | None,
    *,
    now_utc: dt.datetime | None = None,
    from_clipboard: bool = False,
) -> str:
    if dt_utc is None:
        return "From digest" if from_clipboard else "Recent"
    now = now_utc or utc_now()
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=dt.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)
    delta_sec = (now - dt_utc).total_seconds()
    if delta_sec < 60:
        return "Just now"
    minutes = int(delta_sec // 60)
    if minutes < 60:
        return f"{minutes} min ago"
    hours = int(delta_sec // 3600)
    if hours < 24:
        return f"{hours} hr ago"
    days = int(delta_sec // 86400)
    if days == 1:
        return "Yesterday"
    if days < 14:
        return f"{days} days ago"
    return dt_utc.strftime("%b %d, %Y").replace(" 0", " ")


def render_already_submitted_html(
    *,
    selected_count: int = 0,
    ui_lang: Literal["ru", "en"] = "ru",
    notify_via_whatsapp: bool | None = None,
) -> str:
    """Render a clean confirmation page if the one-time selection link is reopened."""
    via_wa = (ui_lang == "ru") if notify_via_whatsapp is None else notify_via_whatsapp
    if ui_lang == "en":
        count_line = (
            f"<p>Selected <strong>{selected_count}</strong> "
            f"{_en_plural(selected_count, 'topic', 'topics')}.</p>"
            if selected_count > 0
            else ""
        )
        notify_line = (
            "Your podcast is being generated — you will get a WhatsApp message when it is ready."
            if via_wa
            else "Your podcast is being generated — you will get a Windows notification when it is ready."
        )
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Selection already submitted</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
    background: #f1f5f9; color: #0f172a; margin: 0; padding: 24px 16px;
    display: flex; align-items: center; justify-content: center; min-height: 100vh;
  }}
  .card {{
    background: #fff; border-radius: 16px; padding: 28px 22px; max-width: 460px; width: 100%;
    box-shadow: 0 4px 20px rgba(15, 23, 42, 0.08); text-align: center;
  }}
  .icon {{ font-size: 44px; margin-bottom: 10px; }}
  h1 {{ font-size: 21px; margin: 0 0 10px; }}
  p {{ color: #475569; font-size: 16px; line-height: 1.5; margin: 8px 0; }}
</style>
</head>
<body>
  <div class="card">
    <div class="icon">✅</div>
    <h1>Selection already submitted</h1>
    {count_line}
    <p>{html.escape(notify_line)}</p>
    <p>You can close this tab.</p>
  </div>
</body>
</html>
"""

    count_line = (
        f"<p>Выбрано <strong>{selected_count}</strong> "
        f"{_ru_plural(selected_count, 'тема', 'темы', 'тем')}.</p>"
        if selected_count > 0
        else ""
    )
    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Выбор уже отправлен</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
    background: #f1f5f9; color: #0f172a; margin: 0; padding: 24px 16px;
    display: flex; align-items: center; justify-content: center; min-height: 100vh;
  }}
  .card {{
    background: #fff; border-radius: 16px; padding: 28px 22px; max-width: 460px; width: 100%;
    box-shadow: 0 4px 20px rgba(15, 23, 42, 0.08); text-align: center;
  }}
  .icon {{ font-size: 44px; margin-bottom: 10px; }}
  h1 {{ font-size: 21px; margin: 0 0 10px; }}
  p {{ color: #475569; font-size: 16px; line-height: 1.5; margin: 8px 0; }}
</style>
</head>
<body>
  <div class="card">
    <div class="icon">✅</div>
    <h1>Выбор уже отправлен</h1>
    {count_line}
    <p>Подкаст сейчас создаётся. Когда всё будет готово, вы получите сообщение в WhatsApp.</p>
    <p>Эту страницу можно закрыть.</p>
  </div>
</body>
</html>
"""


def render_selector_html(
    topics: list[SelectableTopic],
    *,
    token: str,
    now_utc: dt.datetime | None = None,
    ui_lang: Literal["ru", "en"] = "ru",
    notify_via_whatsapp: bool | None = None,
) -> str:
    """Render the mobile-first topic selection HTML page in Russian or English."""
    is_en = ui_lang == "en"
    via_wa = (not is_en) if notify_via_whatsapp is None else notify_via_whatsapp

    grouped: dict[str, list[SelectableTopic]] = {cat: [] for cat in MASTER_CATEGORIES}
    for topic in topics:
        grouped.setdefault(normalize_category(topic.category), []).append(topic)

    total_topics = len(topics)
    digest_count = sum(1 for t in topics if t.from_clipboard)
    date_label = html.escape(_format_en_date() if is_en else _format_ru_date())

    sections_html: list[str] = []
    for cat_idx, category in enumerate(MASTER_CATEGORIES):
        cat_topics = grouped.get(category, [])
        if not cat_topics:
            continue
        cat_label = html.escape(category if is_en else CATEGORY_LABELS_RU.get(category, category))
        cat_key = f"cat-{cat_idx}"
        cards_html: list[str] = []

        for topic in cat_topics:
            tid_esc = html.escape(topic.topic_id)
            disp_title = (topic.title if is_en else (topic.title_ru or topic.title)).strip()
            title_esc = html.escape(disp_title)
            summary_raw = (topic.summary if is_en else (topic.summary_ru or topic.summary)).strip()
            summary_esc = html.escape(summary_raw) if summary_raw and summary_raw != disp_title else ""
            checked_attr = " checked" if topic.from_clipboard else ""
            digest_attr = "1" if topic.from_clipboard else "0"
            card_cls = "topic-card selected" if topic.from_clipboard else "topic-card"

            age_label = html.escape(
                _format_relative_age_en(
                    topic.last_updated,
                    now_utc=now_utc,
                    from_clipboard=topic.from_clipboard,
                )
                if is_en
                else format_relative_age_ru(
                    topic.last_updated,
                    now_utc=now_utc,
                    from_clipboard=topic.from_clipboard,
                )
            )
            art_count = len(topic.articles)
            art_badge = (
                f"{art_count} {_en_plural(art_count, 'article', 'articles')}"
                if is_en
                else f"{art_count} {_ru_plural(art_count, 'статья', 'статьи', 'статей')}"
            )

            badges: list[str] = []
            if topic.from_clipboard:
                badges.append(
                    f'<span class="badge badge-digest">{"⭐ From Digest" if is_en else "⭐ Из дайджеста"}</span>'
                )
            badges.append(f'<span class="badge badge-age">{age_label}</span>')
            badges.append(f'<span class="badge badge-count">{html.escape(art_badge)}</span>')
            badges_html = "".join(badges)

            source_items: list[str] = []
            search_parts = [
                category,
                CATEGORY_LABELS_RU.get(category, ""),
                topic.title,
                topic.title_ru,
                summary_raw,
            ]
            for art in topic.articles:
                art_title = (
                    (art.title or art.url)
                    if is_en
                    else (topic.article_titles_ru.get(art.url) or art.title or art.url)
                ).strip()
                domain_esc = html.escape(art.domain or ("source" if is_en else "источник"))
                url_esc = html.escape(art.url)
                art_title_esc = html.escape(art_title)
                search_parts.extend([art.title, art_title, art.domain])
                source_items.append(
                    f'<li><a href="{url_esc}" target="_blank" rel="noopener noreferrer">'
                    f'{art_title_esc}</a> <span class="src-domain">({domain_esc})</span></li>'
                )

            sources_label = f"Show sources ({art_count})" if is_en else f"Показать источники ({art_count})"
            sources_block = (
                f'<details class="sources"><summary>{sources_label}</summary>'
                f'<ul>{"".join(source_items)}</ul></details>'
                if source_items
                else ""
            )
            search_blob = html.escape(" ".join(p for p in search_parts if p).lower())
            summary_html = f'<p class="topic-summary">{summary_esc}</p>' if summary_esc else ""

            cards_html.append(
                f'<div class="{card_cls}" data-cat="{cat_key}" data-search="{search_blob}">'
                f'<label class="card-main">'
                f'<input type="checkbox" class="topic-checkbox" value="{tid_esc}" '
                f'data-cat="{cat_key}" data-digest="{digest_attr}" '
                f'data-articles="{art_count}"{checked_attr} />'
                f'<div class="card-body">'
                f'<div class="badges">{badges_html}</div>'
                f'<div class="topic-title">{title_esc}</div>'
                f'{summary_html}'
                f'</div>'
                f'</label>'
                f'{sources_block}'
                f'</div>'
            )

        topic_word = (
            _en_plural(len(cat_topics), "topic", "topics")
            if is_en
            else _ru_plural(len(cat_topics), "тема", "темы", "тем")
        )
        toggle_cat_text = "Select / Deselect" if is_en else "Выбрать / Снять"
        sections_html.append(
            f'<section class="cat-section" data-cat="{cat_key}">'
            f'<div class="cat-header">'
            f'<h2>{cat_label} <span class="cat-count">({len(cat_topics)} {topic_word})</span></h2>'
            f'<button type="button" class="btn-cat" onclick="toggleCategory(\'{cat_key}\', this)">{toggle_cat_text}</button>'
            f'</div>'
            f'{"".join(cards_html)}'
            f'</section>'
        )

    token_js = json.dumps(token)
    digest_btn_label = f"⭐ Digest only ({digest_count})" if is_en else f"⭐ Только дайджест ({digest_count})"
    digest_btn_html = (
        f'<button type="button" class="pill-btn pill-digest" onclick="selectDigestOnly()">'
        f'{digest_btn_label}</button>'
        if digest_count > 0
        else ""
    )

    ui_strings = {
        "is_en": is_en,
        "none_selected": "Nothing selected" if is_en else "Ничего не выбрано",
        "sending": "Submitting..." if is_en else "Отправка...",
        "submit_label": "Create Podcast →" if is_en else "Создать подкаст →",
        "done_title": "Done!" if is_en else "Готово!",
        "done_detail": (
            "Your podcast is being generated — you will get a WhatsApp message when it is ready."
            if (is_en and via_wa)
            else "Your podcast is being generated — you will get a Windows notification when it is ready."
            if is_en
            else "Подкаст скоро начнёт создаваться — вы получите сообщение в WhatsApp, когда он запустится."
        ),
        "done_close": "You can close this tab." if is_en else "Эту страницу можно закрыть.",
        "err_prefix": "Failed to submit selection: " if is_en else "Не удалось отправить выбор: ",
    }
    ui_js = json.dumps(ui_strings, ensure_ascii=False)

    page_title = "Select News for Podcast" if is_en else "Выбор новостей для подкаста"
    total_word = (
        _en_plural(total_topics, "topic", "topics")
        if is_en
        else _ru_plural(total_topics, "тема", "темы", "тем")
    )
    subtitle_text = (
        f"{date_label} · {total_topics} {total_word} total"
        if is_en
        else f"{date_label} · Всего {total_topics} {total_word}"
    )
    search_ph = "Search topics..." if is_en else "Поиск по темам..."
    btn_all_text = "Select all" if is_en else "Выбрать все"
    btn_clear_text = "Clear all" if is_en else "Снять все"
    init_stats = "Selected: 0" if is_en else "Выбрано: 0"
    submit_btn_text = "Create Podcast →" if is_en else "Создать подкаст →"
    html_lang = "en" if is_en else "ru"

    return f"""<!DOCTYPE html>
<html lang="{html_lang}">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<title>{page_title}</title>
<style>
  :root {{
    --bg: #f1f5f9; --surface: #ffffff; --border: #cbd5e1; --text: #0f172a;
    --muted: #475569; --accent: #2563eb; --accent-bg: #eff6ff;
    --digest-bg: #fef3c7; --digest-fg: #92400e; --digest-border: #fcd34d;
    --submit: #16a34a; --submit-hover: #15803d;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
    background: var(--bg); color: var(--text); margin: 0;
    padding: 0 0 96px; line-height: 1.45;
  }}
  .top-bar {{
    background: #fff; border-bottom: 1px solid var(--border);
    padding: 16px 14px 12px; position: sticky; top: 0; z-index: 20;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
  }}
  .container {{ max-width: 760px; margin: 0 auto; padding: 0 12px; }}
  h1 {{ font-size: 20px; margin: 0 0 4px; }}
  .subtitle {{ font-size: 13px; color: var(--muted); margin-bottom: 10px; }}
  .search-box {{
    width: 100%; padding: 10px 12px; font-size: 15px; border: 1px solid var(--border);
    border-radius: 10px; margin-bottom: 10px; background: #f8fafc;
  }}
  .toolbar {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .pill-btn {{
    padding: 8px 12px; border-radius: 999px; border: 1px solid var(--border);
    background: #fff; color: var(--text); font-size: 13px; font-weight: 600;
    cursor: pointer; -webkit-tap-highlight-color: transparent;
  }}
  .pill-digest {{ background: var(--digest-bg); color: var(--digest-fg); border-color: var(--digest-border); }}
  .cat-section {{ margin-top: 18px; }}
  .cat-header {{
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    margin-bottom: 8px; padding: 4px 2px;
  }}
  .cat-header h2 {{ font-size: 16px; margin: 0; color: #1e293b; }}
  .cat-count {{ font-weight: 500; color: var(--muted); font-size: 13px; }}
  .btn-cat {{
    padding: 6px 10px; font-size: 12px; font-weight: 600; border-radius: 8px;
    border: 1px solid var(--border); background: #fff; color: #334155; cursor: pointer;
  }}
  .topic-card {{
    background: var(--surface); border: 2px solid transparent; border-radius: 14px;
    margin-bottom: 10px; box-shadow: 0 1px 4px rgba(15, 23, 42, 0.06);
    overflow: hidden; transition: border-color 0.15s, background 0.15s;
  }}
  .topic-card.selected {{ border-color: #60a5fa; background: var(--accent-bg); }}
  .topic-card.hidden {{ display: none; }}
  .card-main {{
    display: flex; align-items: flex-start; gap: 12px; padding: 14px; cursor: pointer;
    -webkit-tap-highlight-color: transparent;
  }}
  .topic-checkbox {{
    width: 24px; height: 24px; min-width: 24px; margin-top: 2px;
    accent-color: var(--accent); cursor: pointer;
  }}
  .card-body {{ flex: 1; min-width: 0; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 6px; }}
  .badge {{
    font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px;
    display: inline-block;
  }}
  .badge-digest {{ background: var(--digest-bg); color: var(--digest-fg); }}
  .badge-age {{ background: #e0f2fe; color: #075985; }}
  .badge-count {{ background: #e2e8f0; color: #334155; }}
  .topic-title {{ font-size: 16px; font-weight: 700; color: var(--text); margin-bottom: 4px; }}
  .topic-summary {{ font-size: 14px; color: #334155; margin: 0; }}
  .sources {{
    border-top: 1px solid rgba(148, 163, 184, 0.3); padding: 8px 14px 12px 50px;
    font-size: 13px; background: rgba(248, 250, 252, 0.7);
  }}
  .sources summary {{ cursor: pointer; color: #1d4ed8; font-weight: 600; padding: 4px 0; }}
  .sources ul {{ margin: 8px 0 0; padding-left: 16px; }}
  .sources li {{ margin-bottom: 6px; }}
  .sources a {{ color: #1d4ed8; text-decoration: none; }}
  .sources a:hover {{ text-decoration: underline; }}
  .src-domain {{ color: var(--muted); font-size: 12px; }}
  .bottom-bar {{
    position: fixed; left: 0; right: 0; bottom: 0; background: #fff;
    border-top: 1px solid var(--border); padding: 10px 14px;
    box-shadow: 0 -4px 14px rgba(15, 23, 42, 0.08); z-index: 30;
  }}
  .bottom-inner {{
    max-width: 760px; margin: 0 auto; display: flex; align-items: center;
    justify-content: space-between; gap: 12px;
  }}
  .sel-stats {{ font-size: 14px; font-weight: 600; color: #1e293b; }}
  .btn-submit {{
    padding: 12px 20px; border-radius: 12px; border: none; background: var(--submit);
    color: #fff; font-size: 16px; font-weight: 700; cursor: pointer; white-space: nowrap;
  }}
  .btn-submit:disabled {{ background: #94a3b8; cursor: not-allowed; }}
  .error-banner {{
    background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5;
    border-radius: 10px; padding: 10px 12px; margin-top: 12px; display: none;
    font-size: 14px;
  }}
  .done-card {{
    background: #fff; border-radius: 16px; padding: 32px 20px; margin: 40px auto;
    max-width: 480px; text-align: center; box-shadow: 0 4px 20px rgba(15, 23, 42, 0.08);
  }}
  .done-card .icon {{ font-size: 48px; margin-bottom: 12px; }}
</style>
</head>
<body>
  <div id="app">
    <div class="top-bar">
      <div class="container">
        <h1>{page_title}</h1>
        <div class="subtitle">{subtitle_text}</div>
        <input id="search-input" class="search-box" type="search" placeholder="{search_ph}" oninput="applySearch()" />
        <div class="toolbar">
          {digest_btn_html}
          <button type="button" class="pill-btn" onclick="selectAllVisible()">{btn_all_text}</button>
          <button type="button" class="pill-btn" onclick="clearAllVisible()">{btn_clear_text}</button>
        </div>
        <div id="error-banner" class="error-banner"></div>
      </div>
    </div>

    <div class="container">
      {"".join(sections_html)}
    </div>

    <div class="bottom-bar">
      <div class="bottom-inner">
        <div class="sel-stats" id="sel-stats">{init_stats}</div>
        <button id="submit-btn" type="button" class="btn-submit" onclick="submitSelection()">{submit_btn_text}</button>
      </div>
    </div>
  </div>

<script>
  const TOKEN = {token_js};
  const UI = {ui_js};

  function plural(n, f1, f2, f5) {{
    if (UI.is_en) return Math.abs(n) === 1 ? f1 : f2;
    const m10 = n % 10, m100 = n % 100;
    if (m100 >= 11 && m100 <= 14) return f5;
    if (m10 === 1) return f1;
    if (m10 >= 2 && m10 <= 4) return f2;
    return f5;
  }}

  function refreshUI() {{
    const boxes = document.querySelectorAll('.topic-checkbox');
    let topicsCount = 0;
    let articlesCount = 0;
    boxes.forEach(cb => {{
      const card = cb.closest('.topic-card');
      if (cb.checked) {{
        card.classList.add('selected');
        topicsCount += 1;
        articlesCount += parseInt(cb.dataset.articles || '0', 10);
      }} else {{
        card.classList.remove('selected');
      }}
    }});
    const stats = document.getElementById('sel-stats');
    const btn = document.getElementById('submit-btn');
    if (topicsCount === 0) {{
      stats.textContent = UI.none_selected;
      btn.disabled = true;
    }} else {{
      stats.textContent = UI.is_en
        ? `Selected: ${{topicsCount}} ${{plural(topicsCount, 'topic', 'topics', 'topics')}} (${{articlesCount}} ${{plural(articlesCount, 'article', 'articles', 'articles')}})`
        : `Выбрано: ${{topicsCount}} ${{plural(topicsCount, 'тема', 'темы', 'тем')}} (${{articlesCount}} ${{plural(articlesCount, 'статья', 'статьи', 'статей')}})`;
      btn.disabled = false;
    }}
  }}

  document.addEventListener('change', (e) => {{
    if (e.target && e.target.classList.contains('topic-checkbox')) refreshUI();
  }});

  function applySearch() {{
    const q = (document.getElementById('search-input').value || '').trim().toLowerCase();
    document.querySelectorAll('.topic-card').forEach(card => {{
      const hay = card.dataset.search || '';
      card.classList.toggle('hidden', q !== '' && !hay.includes(q));
    }});
    document.querySelectorAll('.cat-section').forEach(sec => {{
      const visible = sec.querySelectorAll('.topic-card:not(.hidden)').length;
      sec.style.display = visible > 0 ? '' : 'none';
    }});
  }}

  function selectAllVisible() {{
    document.querySelectorAll('.topic-card:not(.hidden) .topic-checkbox').forEach(cb => cb.checked = true);
    refreshUI();
  }}

  function clearAllVisible() {{
    document.querySelectorAll('.topic-card:not(.hidden) .topic-checkbox').forEach(cb => cb.checked = false);
    refreshUI();
  }}

  function selectDigestOnly() {{
    document.querySelectorAll('.topic-checkbox').forEach(cb => {{
      cb.checked = cb.dataset.digest === '1';
    }});
    refreshUI();
  }}

  function toggleCategory(catKey) {{
    const boxes = Array.from(document.querySelectorAll(`.topic-card[data-cat="${{catKey}}"]:not(.hidden) .topic-checkbox`));
    const allChecked = boxes.length > 0 && boxes.every(cb => cb.checked);
    boxes.forEach(cb => cb.checked = !allChecked);
    refreshUI();
  }}

  async function submitSelection() {{
    const selectedIds = Array.from(document.querySelectorAll('.topic-checkbox:checked')).map(cb => cb.value);
    if (selectedIds.length === 0) return;

    const btn = document.getElementById('submit-btn');
    const errBox = document.getElementById('error-banner');
    errBox.style.display = 'none';
    btn.disabled = true;
    btn.textContent = UI.sending;

    try {{
      const resp = await fetch(`/pick/${{encodeURIComponent(TOKEN)}}/submit`, {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ selected_ids: selectedIds }})
      }});
      const data = await resp.json();
      if (!resp.ok || !data.ok) {{
        throw new Error(data.error || `HTTP ${{resp.status}}`);
      }}
      const cnt = data.selected_count || selectedIds.length;
      const doneLine = UI.is_en
        ? `Selected <strong>${{cnt}}</strong> ${{plural(cnt, 'topic', 'topics', 'topics')}}.`
        : `Выбрано <strong>${{cnt}}</strong> ${{plural(cnt, 'тема', 'темы', 'тем')}}.`;
      document.getElementById('app').innerHTML = `
        <div class="container">
          <div class="done-card">
            <div class="icon">✅</div>
            <h1>${{UI.done_title}}</h1>
            <p>${{doneLine}}</p>
            <p>${{UI.done_detail}}</p>
            <p style="color:#64748b;font-size:14px;">${{UI.done_close}}</p>
          </div>
        </div>`;
    }} catch (err) {{
      errBox.textContent = UI.err_prefix + (err.message || err);
      errBox.style.display = 'block';
      btn.disabled = false;
      btn.textContent = UI.submit_label;
    }}
  }}

  refreshUI();
</script>
</body>
</html>
"""


class TopicSelectionServer:
    """Ephemeral localhost ThreadingHTTPServer serving the one-shot topic selector page."""

    def __init__(
        self,
        topics: list[SelectableTopic],
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        token: str | None = None,
        now_utc: dt.datetime | None = None,
        ui_lang: Literal["ru", "en"] = "ru",
        notify_via_whatsapp: bool | None = None,
    ) -> None:
        self.topics = list(topics)
        self.valid_ids: set[str] = {t.topic_id for t in self.topics}
        self.host = host
        self.requested_port = port
        self.token = token or secrets.token_urlsafe(18)
        self.now_utc = now_utc
        self.ui_lang = ui_lang
        self.notify_via_whatsapp = notify_via_whatsapp

        self._lock = threading.Lock()
        self._submitted = False
        self._selected_ids: list[str] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._done_event: asyncio.Event | None = None
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._httpd is None:
            raise RuntimeError("TopicSelectionServer is not started.")
        return int(self._httpd.server_address[1])

    @property
    def submitted(self) -> bool:
        with self._lock:
            return self._submitted

    @property
    def selected_ids(self) -> list[str]:
        with self._lock:
            return list(self._selected_ids)

    def bind_async_event(self, loop: asyncio.AbstractEventLoop, event: asyncio.Event) -> None:
        self._loop = loop
        self._done_event = event

    def _notify_done(self) -> None:
        if self._loop is not None and self._done_event is not None:
            self._loop.call_soon_threadsafe(self._done_event.set)

    def start(self) -> None:
        if self._httpd is not None:
            return
        selector_server = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send_bytes(status, "application/json; charset=utf-8", body)

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path == "/health":
                    self._send_bytes(200, "text/plain; charset=utf-8", b"ok")
                    return
                if path != f"/pick/{selector_server.token}":
                    self._send_bytes(404, "text/plain; charset=utf-8", b"Not Found")
                    return

                with selector_server._lock:
                    already = selector_server._submitted
                    cnt = len(selector_server._selected_ids)

                page_html = (
                    render_already_submitted_html(
                        selected_count=cnt,
                        ui_lang=selector_server.ui_lang,
                        notify_via_whatsapp=selector_server.notify_via_whatsapp,
                    )
                    if already
                    else render_selector_html(
                        selector_server.topics,
                        token=selector_server.token,
                        now_utc=selector_server.now_utc,
                        ui_lang=selector_server.ui_lang,
                        notify_via_whatsapp=selector_server.notify_via_whatsapp,
                    )
                )
                self._send_bytes(200, "text/html; charset=utf-8", page_html.encode("utf-8"))

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path != f"/pick/{selector_server.token}/submit":
                    self._send_json(404, {"ok": False, "error": "Not Found"})
                    return

                try:
                    length = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    self._send_json(400, {"ok": False, "error": "Invalid Content-Length"})
                    return

                raw = self.rfile.read(min(length, 512 * 1024))
                try:
                    data = json.loads(raw.decode("utf-8"))
                except Exception:
                    self._send_json(400, {"ok": False, "error": "Invalid JSON body"})
                    return

                raw_ids = data.get("selected_ids") if isinstance(data, dict) else None
                if not isinstance(raw_ids, list):
                    self._send_json(400, {"ok": False, "error": "selected_ids must be a list"})
                    return

                chosen: list[str] = []
                seen: set[str] = set()
                for item in raw_ids:
                    tid = str(item).strip()
                    if tid in selector_server.valid_ids and tid not in seen:
                        seen.add(tid)
                        chosen.append(tid)

                if not chosen:
                    err_msg = (
                        "Please select at least one topic."
                        if selector_server.ui_lang == "en"
                        else "Выберите хотя бы одну тему."
                    )
                    self._send_json(400, {"ok": False, "error": err_msg})
                    return

                with selector_server._lock:
                    if selector_server._submitted:
                        dup_msg = (
                            "Selection has already been submitted."
                            if selector_server.ui_lang == "en"
                            else "Выбор уже отправлен."
                        )
                        self._send_json(409, {"ok": False, "error": dup_msg})
                        return
                    selector_server._submitted = True
                    selector_server._selected_ids = chosen

                self._send_json(200, {"ok": True, "selected_count": len(chosen)})
                selector_server._notify_done()

        self._httpd = ThreadingHTTPServer((self.host, self.requested_port), _Handler)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="TopicSelectionServer",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
            except Exception:
                pass
            try:
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


class CloudflareTunnel:
    """Async context manager exposing a local port via Cloudflare Quick Tunnel (Docker or native)."""

    def __init__(
        self,
        *,
        local_port: int,
        mode: TunnelMode = "auto",
        startup_timeout: float = 90.0,
    ) -> None:
        self.local_port = local_port
        self.mode = mode
        self.startup_timeout = startup_timeout
        self.public_url: str | None = None
        self.container_name: str | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._used_docker = False

    def _resolve_backend(self) -> Literal["cloudflared", "docker", "none"]:
        if self.mode == "none":
            return "none"
        if self.mode == "cloudflared":
            if shutil.which("cloudflared") is None:
                raise RuntimeError("cloudflared executable not found on PATH.")
            return "cloudflared"
        if self.mode == "docker":
            if shutil.which("docker") is None:
                raise RuntimeError("docker executable not found on PATH.")
            return "docker"
        if shutil.which("cloudflared") is not None:
            return "cloudflared"
        if shutil.which("docker") is not None:
            return "docker"
        raise RuntimeError(
            "Neither `cloudflared` nor `docker` was found on PATH. "
            "Start Docker Desktop or pass `--tunnel none` for localhost-only testing."
        )

    async def __aenter__(self) -> str:
        backend = self._resolve_backend()
        if backend == "none":
            self.public_url = f"http://127.0.0.1:{self.local_port}"
            return self.public_url

        if backend == "cloudflared":
            cmd = [
                "cloudflared",
                "tunnel",
                "--no-autoupdate",
                "--url",
                f"http://127.0.0.1:{self.local_port}",
            ]
        else:
            self._used_docker = True
            self.container_name = f"nlm_selector_{secrets.token_hex(4)}"
            cmd = [
                "docker",
                "run",
                "--rm",
                "--name",
                self.container_name,
                "--add-host=host.docker.internal:host-gateway",
                "cloudflare/cloudflared:latest",
                "tunnel",
                "--no-autoupdate",
                "--url",
                f"http://host.docker.internal:{self.local_port}",
            ]

        creation_flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creation_flags,
        )

        line_queue: queue.Queue[str | None] = queue.Queue()
        recent_lines: list[str] = []

        def _reader() -> None:
            assert self._proc is not None and self._proc.stdout is not None
            try:
                for line in self._proc.stdout:
                    line_queue.put(line)
            finally:
                line_queue.put(None)

        threading.Thread(target=_reader, daemon=True).start()

        deadline = asyncio.get_running_loop().time() + self.startup_timeout
        if self._used_docker:
            print("[tunnel] Starting Cloudflare Quick Tunnel via Docker (may pull image on first run)...")
        else:
            print("[tunnel] Starting Cloudflare Quick Tunnel...")

        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                await self.__aexit__(None, None, None)
                tail = " | ".join(recent_lines[-5:])
                raise TimeoutError(
                    f"Timed out waiting {int(self.startup_timeout)}s for trycloudflare.com URL"
                    + (f" ({tail})" if tail else "")
                )

            try:
                line = await asyncio.to_thread(line_queue.get, True, min(remaining, 1.0))
            except queue.Empty:
                continue

            if line is None:
                await self.__aexit__(None, None, None)
                tail = " | ".join(recent_lines[-5:])
                raise RuntimeError(
                    "Cloudflare tunnel process exited before emitting a public URL"
                    + (f": {tail}" if tail else "")
                )

            cleaned = line.strip()
            if cleaned:
                recent_lines.append(cleaned)
                if len(recent_lines) > 25:
                    recent_lines.pop(0)
            match = TRYCLOUDFLARE_URL_RE.search(cleaned)
            if match:
                self.public_url = match.group(0).rstrip("/")
                return self.public_url

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.terminate()
                await asyncio.to_thread(proc.wait, 3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass

        if self._used_docker and self.container_name:
            cname = self.container_name
            self.container_name = None
            creation_flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            try:
                await asyncio.to_thread(
                    subprocess.run,
                    ["docker", "rm", "-f", cname],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=6,
                    check=False,
                    creationflags=creation_flags,
                )
            except Exception:
                pass


async def run_web_topic_selection(
    topics: list[SelectableTopic],
    *,
    notify_config: NotificationConfig | None = None,
    target_recipient: str = "",
    select_message_template: str | None = None,
    notebook_title: str = "",
    tunnel_mode: TunnelMode = "auto",
    server_host: str = "127.0.0.1",
    port: int = 0,
    timeout_minutes: float = DEFAULT_SELECT_TIMEOUT_MINUTES,
    link_delay_seconds: float = DEFAULT_SELECT_LINK_DELAY_SECONDS,
    now_utc: dt.datetime | None = None,
    ui_lang: Literal["ru", "en"] = "ru",
    auto_open_browser: bool = False,
    windows_notify: bool = False,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> list[SelectableTopic] | None:
    """Host topic selector (`ru` or `en`), expose via tunnel/local browser, notify, and wait."""
    if not topics:
        return []

    def _emit(payload: dict[str, Any]) -> None:
        if on_event is None:
            return
        try:
            on_event(payload)
        except Exception:
            pass

    server = TopicSelectionServer(
        topics,
        host=server_host,
        port=port,
        now_utc=now_utc,
        ui_lang=ui_lang,
        notify_via_whatsapp=(notify_config is not None),
    )
    done_event = asyncio.Event()
    server.bind_async_event(asyncio.get_running_loop(), done_event)
    server.start()
    local_url = f"http://127.0.0.1:{server.port}/pick/{server.token}"

    try:
        async with CloudflareTunnel(local_port=server.port, mode=tunnel_mode) as tunnel_base:
            public_url = f"{tunnel_base}/pick/{server.token}"
            is_public_tunnel = tunnel_mode != "none" and not tunnel_base.startswith(
                ("http://127.0.0.1", "http://localhost")
            )
            effective_delay = link_delay_seconds if is_public_tunnel else 0.0
            ui_label = "ENGLISH UI" if ui_lang == "en" else "RUSSIAN UI"
            print("\n" + "=" * 72)
            print(f"  WEB TOPIC SELECTOR READY ({ui_label})")
            print("=" * 72)
            print(f"  Public URL : {public_url}")
            print(f"  Local URL  : {local_url}")
            timeout_desc = (
                f"{int(timeout_minutes)} min" if timeout_minutes > 0 else "unlimited (Ctrl+C to cancel)"
            )
            print(f"  Waiting    : up to {timeout_desc} for submission...")
            print("=" * 72)

            _emit(
                {
                    "event": "selection_ready",
                    "public_url": public_url,
                    "local_url": local_url,
                    "is_public_tunnel": is_public_tunnel,
                    "link_delay_seconds": effective_delay,
                    "timeout_minutes": timeout_minutes,
                }
            )

            if auto_open_browser:
                try:
                    webbrowser.open(public_url if is_public_tunnel else local_url)
                except Exception:
                    pass

            if notify_config is not None:
                if is_placeholder_recipient(target_recipient):
                    msg = (
                        "Selection link not sent via WhatsApp: "
                        "recipient/test_recipient phone number is not configured."
                    )
                    print(f"[whatsapp warning] {msg}")
                    _emit({"event": "selection_link_sent", "ok": False, "info": msg})
                else:
                    if is_public_tunnel and link_delay_seconds > 0 and not done_event.is_set():
                        delay_label = int(round(link_delay_seconds))
                        print(
                            f"[tunnel] Waiting {delay_label}s for public URL DNS/edge propagation "
                            "before sending WhatsApp link..."
                        )
                        try:
                            await asyncio.wait_for(done_event.wait(), timeout=link_delay_seconds)
                        except asyncio.TimeoutError:
                            pass

                    if not done_event.is_set():
                        msg_template = (
                            select_message_template or notify_config.select_message or DEFAULT_SELECT_MESSAGE
                        )
                        ok, info = await send_whatsapp_notification(
                            notify_config,
                            target_recipient=target_recipient,
                            message_override=msg_template,
                            title=notebook_title,
                            url=public_url,
                        )
                        prefix = "[whatsapp]" if ok else "[whatsapp warning]"
                        print(f"{prefix} Selection link -> {info}")
                        _emit({"event": "selection_link_sent", "ok": ok, "info": info})
            elif windows_notify and not done_event.is_set():
                ok, info = await send_windows_notification(
                    "NotebookLM Digest: Select Topics",
                    f"{len(topics)} topics are ready to review in your browser.",
                )
                prefix = "[windows-notify]" if ok else "[windows-notify warning]"
                print(f"{prefix} {info}")
                _emit({"event": "selection_link_sent", "ok": ok, "info": info})

            wait_timeout = timeout_minutes * 60.0 if timeout_minutes > 0 else None
            try:
                await asyncio.wait_for(done_event.wait(), timeout=wait_timeout)
            except asyncio.TimeoutError:
                print(
                    f"\n[web-select] Timed out after {int(timeout_minutes)} minute(s) waiting for selection."
                )
                _emit({"event": "selection_timeout", "timeout_minutes": timeout_minutes})
                return None

            # Brief flush pause so the mobile browser finishes reading the JSON 200 OK confirmation.
            await asyncio.sleep(0.5)
    finally:
        server.stop()

    chosen_set = set(server.selected_ids)
    chosen_topics = [t for t in topics if t.topic_id in chosen_set]
    print(f"[web-select] Received selection: {len(chosen_topics)} topic(s) chosen; server & tunnel closed.")
    _emit(
        {
            "event": "selection_submitted",
            "selected_ids": list(server.selected_ids),
            "selected_count": len(chosen_topics),
        }
    )
    return chosen_topics
