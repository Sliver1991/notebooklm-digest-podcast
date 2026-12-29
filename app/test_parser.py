import asyncio
import datetime as dt
import json
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from article_downloader import ArticleDownloader, DownloadedArticle, OutboundLink, should_stop_scroll
import digest_to_podcast
from digest_to_podcast import (
    RoutingResult,
    attach_reddit_threads_to_topics,
    attach_urls_to_topics,
    build_reddit_topic_queries,
    build_audio_overview_prompt,
    clear_stage_checkpoints,
    collect_digest_reddit_threads,
    count_kept_topics_and_reddit,
    extract_syndicated_target_url,
    filter_digest_by_accepted_urls,
    find_sparse_topics,
    load_fresh_grouped_topics_cache,
    load_run_snapshot,
    load_stage_checkpoint,
    normalize_language,
    parse_digest,
    remap_digest_urls,
    resolve_adaptive_audio_length,
    resolve_source_urls,
    route_urls_with_rules,
    run_notebooklm,
    save_grouped_topics_cache,
    save_run_snapshot,
    save_stage_checkpoint,
    unwrap_google_search_url,
)
from domain_classifier import (
    DomainClassification,
    GeminiDomainClassifier,
    format_special_source_alert,
    get_paid_gemini_api_key,
)
from domain_db import DEFAULT_SEED_FILE, DomainRuleStore, candidate_domains
from google_news_enricher import (
    DashboardArticle,
    SparseTopicQuery,
    _wait_for_gnews_signin,
    enrich_sparse_topics,
    has_interactive_stdin,
    load_fresh_dashboard_cache,
    match_articles_with_ollama,
    save_dashboard_cache,
    shortlist_articles_for_topic,
)
from local_server import LocalDashboardServer, RunManager
from notifier import (
    DEFAULT_NOTIFY_MESSAGE,
    NotificationConfig,
    format_gowa_phone,
    format_waha_chat_id,
    is_placeholder_recipient,
    render_message,
    send_whatsapp_notification,
)
from reddit_enricher import (
    RedditComment,
    RedditThread,
    RedditTopicQuery,
    find_reddit_discussions,
    infer_topic_categories,
    load_category_subreddit_config,
    match_topic_threads_with_ollama,
    parse_shreddit_comments,
    parse_shreddit_posts,
    render_combined_reddit_source,
    select_subreddits_for_queries,
    shortlist_threads_for_topic,
)
from smart_blacklist import SmartBlacklistStore, normalize_domain
from topic_grouper import (
    GroupedTopicSchema,
    SelectableTopic,
    TopicGroupingResponse,
    build_selectable_topics,
    load_category_definitions,
    selectable_topics_to_parsed_digest,
)
from translator import (
    format_relative_age_ru,
    is_predominantly_cyrillic,
    translate_texts_to_russian,
    translate_topics_to_russian,
)
from profiles import (
    DEFAULT_GROUPED_REUSE_HOURS,
    USER_PROFILES,
    get_user_profile,
    load_profiles_from_json,
)
from web_selector import (
    TRYCLOUDFLARE_URL_RE,
    TopicSelectionServer,
    render_already_submitted_html,
    render_selector_html,
    run_web_topic_selection,
)
from windows_notifier import send_windows_notification, send_windows_notification_sync


SAMPLE_PATH = Path(__file__).parent / "sample_digest.txt"


class TestDigestParser(unittest.TestCase):
    def setUp(self) -> None:
        self.sample_text = SAMPLE_PATH.read_text(encoding="utf-8")

    def test_sample_digest_excludes_final_note_by_default(self) -> None:
        parsed = parse_digest(self.sample_text, exclude_final_note=True)

        self.assertEqual(parsed.title, "News Digest - Thursday, December 3, 2026")
        self.assertEqual(len(parsed.urls), 14)
        self.assertEqual(
            parsed.urls[0],
            "https://apnews.com/article/sample-infrastructure-oversight-bill-2026",
        )
        self.assertEqual(
            parsed.urls[-1],
            "https://www.washingtonpost.com/business/2026/12/03/sample-markets-rates/",
        )
        self.assertIsNotNone(parsed.excluded_note)
        self.assertIn("Sports section was omitted", parsed.excluded_note or "")
        self.assertNotIn("Sports section was omitted", parsed.prompt)
        self.assertNotIn("https://", parsed.prompt)
        self.assertIn("### US & Politics", parsed.prompt)
        self.assertIn("### World News", parsed.prompt)
        self.assertIn("### Technology", parsed.prompt)
        self.assertIn("### Economics", parsed.prompt)
        self.assertIn("Global Markets Finish Mixed", parsed.prompt)

    def test_sample_digest_keeps_final_note_when_disabled(self) -> None:
        parsed = parse_digest(self.sample_text, exclude_final_note=False)

        self.assertIsNone(parsed.excluded_note)
        self.assertIn("Sports section was omitted", parsed.prompt)
        self.assertEqual(len(parsed.urls), 14)

    def test_non_note_trailing_paragraph_is_not_excluded(self) -> None:
        text = (
            "### Tech\n\n"
            "Big release today.\n"
            "https://example.com/release\n\n"
            "Final regular paragraph without note prefix."
        )
        parsed = parse_digest(text, exclude_final_note=True)

        self.assertIsNone(parsed.excluded_note)
        self.assertEqual(parsed.urls, ["https://example.com/release"])
        self.assertIn("Final regular paragraph without note prefix.", parsed.prompt)

    def test_inline_markdown_links_and_deduplication(self) -> None:
        text = (
            "Read [Example News](https://example.com/a) and also https://example.com/a.\n"
            "[https://example.com/b](https://example.com/b)\n\n"
            "Note: trailing plain note."
        )
        parsed = parse_digest(text, exclude_final_note=True)

        self.assertEqual(parsed.urls, ["https://example.com/a", "https://example.com/b"])
        self.assertIn("Read Example News", parsed.prompt)
        self.assertNotIn("https://", parsed.prompt)
        self.assertEqual(parsed.excluded_note, "Note: trailing plain note.")

    def test_glued_urls_without_whitespace_and_edge_delimiters(self) -> None:
        text = (
            "Congress Scrambles to Avert Midnight Shutdown as House Rebukes Trump's Iran War Powers: "
            "With federal funding expiring at midnight Friday, Senate Majority Leader John Thune moved to take up "
            "a House-passed stopgap spending bill (344–74) through March 19, 2027 after a broader year-end package "
            "stalled in the Senate over Iran war funding. Separately, four Republicans joined Democrats on Thursday "
            "in a fourth House vote rebuking President Donald Trump's unauthorized military operations against Iran."
            "https://www.aljazeera.com/news/2026/12/11/will-the-us-government-shut-down-heres-what-to-know"
            "https://www.cnn.com/2026/12/10/politics/house-votes-trump-iran-rebuke"
            "https://www.cnn.com/2026/12/11/politics/iran-war-funding-shutdown-democrats-trump"
            "https://www.aa.com.tr/en/americas/us-senate-fails-to-advance-government-funding-bill-to-avert-dec-11-shutdown/4153785"
            "https://www.meritalk.com/articles/senate-turns-to-house-passed-funding-bill-as-shutdown-deadline-looms/"
        )
        parsed = parse_digest(text, exclude_final_note=True)
        expected = [
            "https://www.aljazeera.com/news/2026/12/11/will-the-us-government-shut-down-heres-what-to-know",
            "https://www.cnn.com/2026/12/10/politics/house-votes-trump-iran-rebuke",
            "https://www.cnn.com/2026/12/11/politics/iran-war-funding-shutdown-democrats-trump",
            "https://www.aa.com.tr/en/americas/us-senate-fails-to-advance-government-funding-bill-to-avert-dec-11-shutdown/4153785",
            "https://www.meritalk.com/articles/senate-turns-to-house-passed-funding-bill-as-shutdown-deadline-looms/",
        ]
        self.assertEqual(parsed.urls, expected)
        self.assertTrue(parsed.prompt.endswith("unauthorized military operations against Iran."))
        self.assertNotIn("https://", parsed.prompt)
        self.assertEqual(len(parsed.blocks), 1)
        self.assertEqual(parsed.blocks[0].kind, "topic")
        self.assertEqual(list(parsed.blocks[0].urls), expected)

        # Also check trailing slashes, zero-width spaces, and glued Markdown links.
        edge_text = (
            "Second story: Summary.\n"
            "https://a.com/one/https://b.com/two/\u200bhttps://c.com/three/\n"
            "[https://d.com](https://d.com)[https://e.com](https://e.com)"
        )
        edge_parsed = parse_digest(edge_text, exclude_final_note=True)
        self.assertEqual(
            edge_parsed.urls,
            [
                "https://a.com/one/",
                "https://b.com/two/",
                "https://c.com/three/",
                "https://d.com",
                "https://e.com",
            ],
        )
        self.assertEqual(edge_parsed.prompt, "Second story: Summary.")

    def test_unwrap_google_search_and_redirect_urls(self) -> None:
        yahoo_target = (
            "https://finance.yahoo.com/technology/articles/"
            "nvidia-ceo-huang-lays-out-sweeping-export-controls-in-statement-to-house-intelligence-committee-191504873.html"
        )
        wrapped_md = f"[https://www.google.com/search?q={yahoo_target}](https://www.google.com/search?q={yahoo_target})"
        digest_text = (
            "Nvidia CEO Proposes Retaining Ownership of Cloud AI Systems: Summary.\n"
            f"{wrapped_md}\n"
            "https://finance.yahoo.com/technology/articles/other-story.html\n"
        )
        parsed = parse_digest(digest_text)
        self.assertEqual(
            parsed.urls,
            [yahoo_target, "https://finance.yahoo.com/technology/articles/other-story.html"],
        )
        self.assertFalse(any("google.com" in u for u in parsed.urls))
        self.assertNotIn("https://", parsed.prompt)

        # Unencoded search wrapper with target params + trailing Google tracking params
        self.assertEqual(
            unwrap_google_search_url(
                "https://www.google.com/search?q=https://example.com/news?id=42&lang=en&sa=U&ved=2ahUKE"
            ),
            "https://example.com/news?id=42&lang=en",
        )
        # URL-encoded /url redirect wrapper & regional google domain
        self.assertEqual(
            unwrap_google_search_url(
                "https://www.google.co.il/url?q=https%3A%2F%2Fexample.com%2Fstory%3Fp%3D1&sa=D&usg=AOvVaw123"
            ),
            "https://example.com/story?p=1",
        )
        # Normal Google keyword search and news.google.com remain unchanged
        self.assertEqual(
            unwrap_google_search_url("https://www.google.com/search?q=nvidia+news"),
            "https://www.google.com/search?q=nvidia+news",
        )
        gnews_url = "https://news.google.com/home?hl=en-US"
        self.assertEqual(unwrap_google_search_url(gnews_url), gnews_url)

        # Glued URL + Google search wrapper + URL without whitespace preserves exact order
        glued = (
            "Headline: Text."
            "https://a.com/1"
            "https://www.google.com/search?q=https://b.com/2"
            "https://c.com/3"
        )
        glued_parsed = parse_digest(glued)
        self.assertEqual(glued_parsed.urls, ["https://a.com/1", "https://b.com/2", "https://c.com/3"])
        self.assertEqual(glued_parsed.prompt, "Headline: Text.")


class TestUrlResolutionAndBlacklist(unittest.TestCase):
    def test_extract_jewishrhody_continuation_link(self) -> None:
        html = """
        <div class="main-body">
          <p>Summary paragraph.</p>
          <p><a class='btn btn-default continuation-link'
                href="https://www.jpost.com/middle-east/article-916674">Continue reading at The Jerusalem Post »</a></p>
        </div>
        """
        src = "https://www.jewishrhody.com/stories/trump-briefed-on-gaza-plan,192954"
        self.assertEqual(
            extract_syndicated_target_url(html, src),
            "https://www.jpost.com/middle-east/article-916674",
        )

    def test_resolve_replaces_and_deduplicates_jewishrhody(self) -> None:
        jr_url = "https://www.jewishrhody.com/stories/trump-briefed-on-gaza-plan,192954"
        jpost_url = "https://www.jpost.com/middle-east/article-916674"
        other_url = "https://apnews.com/article/example"

        async def fake_fetch(url: str) -> str:
            self.assertEqual(url, jr_url)
            return f'<a class="continuation-link" href="{jpost_url}">Continue reading at JPost</a>'

        report = asyncio.run(
            resolve_source_urls([jr_url, other_url, jpost_url], fetch_html=fake_fetch)
        )
        self.assertEqual(report.urls, [jpost_url, other_url])
        self.assertEqual(report.resolved, [(jr_url, jpost_url)])
        self.assertEqual(report.dropped, [])

    def test_unresolved_jewishrhody_is_dropped(self) -> None:
        jr_url = "https://www.jewishrhody.com/stories/no-link,192954"
        other_url = "https://apnews.com/article/example"

        async def fake_fetch(url: str) -> str:
            return "<html><body><p>No external link here.</p></body></html>"

        report = asyncio.run(
            resolve_source_urls([jr_url, other_url], fetch_html=fake_fetch)
        )
        self.assertEqual(report.urls, [other_url])
        self.assertEqual(len(report.dropped), 1)
        self.assertEqual(report.dropped[0][0], jr_url)

    def test_blocked_domain_strips_exact_and_subdomains(self) -> None:
        urls = [
            "https://www.jewishrhody.com/stories/test,123",
            "https://sub.spamnews.com/article",
            "https://apnews.com/article/ok",
        ]
        report = asyncio.run(
            resolve_source_urls(
                urls,
                blocked_domains=["spamnews.com"],
                resolve_syndicated=False,
            )
        )
        self.assertEqual(report.urls, ["https://apnews.com/article/ok"])
        self.assertEqual(len(report.dropped), 2)


class TestLanguageNormalization(unittest.TestCase):
    def test_friendly_names_and_codes(self) -> None:
        self.assertEqual(normalize_language("english"), "en")
        self.assertEqual(normalize_language("English"), "en")
        self.assertEqual(normalize_language("russian"), "ru")
        self.assertEqual(normalize_language("hebrew"), "he")
        self.assertEqual(normalize_language("en"), "en")
        self.assertEqual(normalize_language("RU"), "ru")
        self.assertEqual(normalize_language("es_mx"), "es_MX")
        self.assertEqual(normalize_language("Русский"), "ru")


class TestSmartBlacklist(unittest.TestCase):
    def test_persists_across_jobs_and_blacklists_at_five_consecutive_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "source_health.json"

            # Jobs 1..4: 1 failure each (alternating www. and bare domain)
            for idx in range(4):
                store = SmartBlacklistStore.load(store_path)
                url = (
                    f"https://www.washingtonpost.com/story-{idx}"
                    if idx % 2 == 0
                    else f"https://washingtonpost.com/story-{idx}"
                )
                summary = store.record_job_outcomes(
                    passed_urls=["https://apnews.com/ok"],
                    failed_urls=[(url, "paywall")],
                    threshold=5,
                )
                store.save()
                self.assertEqual(summary.newly_blacklisted, [])
                self.assertEqual(store.blacklisted_domains(threshold=5), [])
                self.assertEqual(store.domains["washingtonpost.com"].consecutive_failures, idx + 1)

            # Job 5: 5th consecutive failure triggers auto-blacklist
            store = SmartBlacklistStore.load(store_path)
            summary = store.record_job_outcomes(
                passed_urls=[],
                failed_urls=[("https://www.washingtonpost.com/story-5", "paywall")],
                threshold=5,
            )
            store.save()
            self.assertEqual(summary.newly_blacklisted, [("washingtonpost.com", 5)])

            # Reload from disk and verify blacklisted
            reloaded = SmartBlacklistStore.load(store_path)
            self.assertEqual(reloaded.blacklisted_domains(threshold=5), ["washingtonpost.com"])
            self.assertTrue(reloaded.domains["washingtonpost.com"].blacklisted)

    def test_same_job_pass_resets_counter_even_if_reaching_five_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "source_health.json"
            store = SmartBlacklistStore.load(store_path)

            # 4 prior failures saved from earlier jobs
            store.record_job_outcomes(
                passed_urls=[],
                failed_urls=[(f"https://fortune.com/a{i}", "err") for i in range(4)],
                threshold=5,
            )
            self.assertEqual(store.domains["fortune.com"].consecutive_failures, 4)

            # Same job has 2 failures (would hit 6 >= 5) AND 1 pass -> must reset to 0!
            summary = store.record_job_outcomes(
                passed_urls=["https://fortune.com/ok-article"],
                failed_urls=[
                    ("https://fortune.com/fail-1", "err"),
                    ("https://fortune.com/fail-2", "err"),
                ],
                threshold=5,
            )
            self.assertEqual(summary.newly_blacklisted, [])
            self.assertEqual(summary.reset_domains, ["fortune.com"])
            self.assertEqual(store.domains["fortune.com"].consecutive_failures, 0)
            self.assertFalse(store.domains["fortune.com"].blacklisted)
            self.assertEqual(store.blacklisted_domains(threshold=5), [])

    def test_five_fails_and_one_pass_in_single_job_resets_counter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SmartBlacklistStore.load(Path(tmp) / "source_health.json")
            summary = store.record_job_outcomes(
                passed_urls=["https://time.com/works"],
                failed_urls=[(f"https://time.com/fail-{i}", "err") for i in range(5)],
                threshold=5,
            )
            self.assertEqual(summary.newly_blacklisted, [])
            self.assertEqual(summary.reset_domains, ["time.com"])
            self.assertEqual(store.domains["time.com"].consecutive_failures, 0)
            self.assertFalse(store.domains["time.com"].blacklisted)

    def test_unblock_and_smart_blacklist_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "source_health.json"
            store = SmartBlacklistStore.load(store_path)
            store.record_job_outcomes(
                passed_urls=[],
                failed_urls=[(f"https://jpost.com/f{i}", "err") for i in range(5)],
                threshold=5,
            )
            store.save()
            self.assertEqual(store.blacklisted_domains(threshold=5), ["jpost.com"])

            # Verify resolve_source_urls drops both direct and resolved smart-blacklisted URLs
            jr_url = "https://www.jewishrhody.com/stories/test,123"
            jpost_url = "https://www.jpost.com/middle-east/article-916674"

            async def fake_fetch(_: str) -> str:
                return f'<a class="continuation-link" href="{jpost_url}">Continue reading</a>'

            report = asyncio.run(
                resolve_source_urls(
                    [jr_url, "https://www.jpost.com/other", "https://apnews.com/ok"],
                    smart_blocked_domains=store.blacklisted_domains(threshold=5),
                    fetch_html=fake_fetch,
                )
            )
            self.assertEqual(report.urls, ["https://apnews.com/ok"])
            self.assertEqual(len(report.dropped), 2)

            # Unblock clears blacklist and resets counter
            self.assertTrue(store.unblock("www.jpost.com"))
            self.assertEqual(store.blacklisted_domains(threshold=5), [])
            self.assertEqual(store.domains["jpost.com"].consecutive_failures, 0)
            self.assertEqual(normalize_domain("https://www.Example.COM/path"), "example.com")


class TestWhatsAppNotifier(unittest.TestCase):
    def test_phone_formatting_and_placeholders(self) -> None:
        self.assertEqual(format_waha_chat_id("+1-555-123-4567"), "15551234567@c.us")
        self.assertEqual(format_waha_chat_id("15551234567@c.us"), "15551234567@c.us")
        self.assertEqual(format_gowa_phone("+1 555 123 4567"), "15551234567@s.whatsapp.net")
        self.assertTrue(is_placeholder_recipient("1555XXXXXXX"))
        self.assertTrue(is_placeholder_recipient(""))
        self.assertFalse(is_placeholder_recipient("15551234567"))

    def test_waha_request_payload_and_headers(self) -> None:
        captured: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["api_key"] = request.headers.get("x-api-key")
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(201, json={"id": "msg-1"})

        config = NotificationConfig(
            enabled=True,
            provider="waha",
            base_url="http://127.0.0.1:3000",
            api_key="secret-key-123",
            session="default",
            recipient="15551234567",
            test_recipient="15559999999",
            message="Your podcast is ready!",
        )
        ok, info = asyncio.run(
            send_whatsapp_notification(
                config,
                transport=httpx.MockTransport(handler),
            )
        )
        self.assertTrue(ok)
        self.assertIn("15551234567@c.us", info)
        self.assertEqual(captured["url"], "http://127.0.0.1:3000/api/sendText")
        self.assertEqual(captured["api_key"], "secret-key-123")
        self.assertEqual(
            captured["body"],
            {
                "session": "default",
                "chatId": "15551234567@c.us",
                "text": "Your podcast is ready!",
            },
        )

    def test_template_rendering_and_override_recipient(self) -> None:
        captured: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(200, json={"ok": True})

        config = NotificationConfig(
            provider="waha",
            recipient="15551234567",
            test_recipient="15559999999",
            message="Ready: {title}",
        )
        ok, _ = asyncio.run(
            send_whatsapp_notification(
                config,
                target_recipient=config.test_recipient,
                title="Dec 4",
                transport=httpx.MockTransport(handler),
            )
        )
        self.assertTrue(ok)
        self.assertEqual(captured["body"]["chatId"], "15559999999@c.us")
        self.assertEqual(captured["body"]["text"], "Ready: Dec 4")
        self.assertEqual(render_message("Plain {unknown} {title}", title="A"), "Plain {unknown} A")

    def test_graceful_error_on_connect_or_http_failure(self) -> None:
        def failing_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

        config = NotificationConfig(recipient="15551234567")
        ok, err = asyncio.run(
            send_whatsapp_notification(
                config,
                transport=httpx.MockTransport(failing_handler),
            )
        )
        self.assertFalse(ok)
        self.assertIn("Could not connect", err)

        def unauthorized_handler(_: httpx.Request) -> httpx.Response:
            return httpx.Response(401, text="Unauthorized")

        ok2, err2 = asyncio.run(
            send_whatsapp_notification(
                config,
                transport=httpx.MockTransport(unauthorized_handler),
            )
        )
        self.assertFalse(ok2)
        self.assertIn("HTTP 401", err2)


class TestTopicFiltering(unittest.TestCase):
    def setUp(self) -> None:
        self.sample_text = SAMPLE_PATH.read_text(encoding="utf-8")

    def test_drops_single_topic_but_keeps_section_and_siblings(self) -> None:
        parsed = parse_digest(self.sample_text, exclude_final_note=True)
        econ_url = "https://www.washingtonpost.com/business/2026/12/03/sample-markets-rates/"
        accepted = [u for u in parsed.urls if u != econ_url]

        filtered_prompt, dropped = filter_digest_by_accepted_urls(parsed, accepted)

        self.assertEqual(len(dropped), 0)
        self.assertIn("### Economics", filtered_prompt)
        self.assertIn("Global Markets Finish Mixed", filtered_prompt)

    def test_drops_entire_section_heading_when_all_section_topics_fail(self) -> None:
        parsed = parse_digest(self.sample_text, exclude_final_note=False)
        # Accept ONLY World News URL
        world_urls = [
            "https://www.bbc.com/news/articles/sample-grid-storage-targets-2026",
        ]

        filtered_prompt, dropped = filter_digest_by_accepted_urls(parsed, world_urls)

        self.assertEqual(len(dropped), 3)
        self.assertNotIn("### US & Politics", filtered_prompt)
        self.assertNotIn("Bipartisan Infrastructure", filtered_prompt)
        self.assertNotIn("### Economics", filtered_prompt)
        self.assertNotIn("Global Markets Finish Mixed", filtered_prompt)
        self.assertIn("Here's your curated news headlines digest", filtered_prompt)
        self.assertIn("### World News", filtered_prompt)
        self.assertIn("Global Energy Ministers Agree", filtered_prompt)
        # Kept trailing note still survives without keeping the empty Economics heading above it
        self.assertIn("Sports section was omitted", filtered_prompt)

    def test_keeps_topic_when_at_least_one_url_passes(self) -> None:
        parsed = parse_digest(self.sample_text, exclude_final_note=True)
        # Only 1 of 4 US & Politics URLs passes
        accepted = [
            "https://apnews.com/article/sample-infrastructure-oversight-bill-2026",
        ]
        filtered_prompt, dropped = filter_digest_by_accepted_urls(parsed, accepted)

        self.assertEqual(len(dropped), 3)
        self.assertIn("### US & Politics", filtered_prompt)
        self.assertIn("Bipartisan Infrastructure", filtered_prompt)
        self.assertNotIn("### World News", filtered_prompt)

    def test_remaps_resolved_jewishrhody_url_to_topic(self) -> None:
        jr_url = "https://www.jewishrhody.com/stories/sample-plan,192954"
        target_url = "https://www.bbc.com/news/articles/sample-target"
        text = (
            "### World News\n\n"
            "Syndicated Story: Summary here.\n"
            f"[{jr_url}]({jr_url})\n\n"
            "### Tech\n\n"
            "Blocked Story: Summary here.\n"
            "https://blocked.example.com/story\n"
        )
        parsed = parse_digest(text)

        async def fake_fetch(_: str) -> str:
            return f'<a class="continuation-link" href="{target_url}">Continue reading</a>'

        report = asyncio.run(
            resolve_source_urls(
                parsed.urls,
                blocked_domains=["blocked.example.com"],
                fetch_html=fake_fetch,
            )
        )
        remapped = remap_digest_urls(parsed, report.url_map)

        # If target_url is accepted by NotebookLM, World News stays and Tech is dropped
        filtered_prompt, dropped = filter_digest_by_accepted_urls(remapped, [target_url])
        self.assertEqual(len(dropped), 1)
        self.assertIn("Blocked Story", dropped[0].label)
        self.assertIn("### World News", filtered_prompt)
        self.assertIn("Syndicated Story", filtered_prompt)
        self.assertNotIn("### Tech", filtered_prompt)

        # If target_url also fails in NotebookLM, World News is dropped too
        filtered_empty, dropped_all = filter_digest_by_accepted_urls(remapped, [])
        self.assertEqual(len(dropped_all), 2)
        self.assertEqual(filtered_empty, "")

    def test_blank_line_between_story_and_urls_attaches_to_topic(self) -> None:
        text = (
            "### World\n\n"
            "Story A: Details about A.\n\n"
            "https://example.com/a\n\n"
            "Story B: Details about B.\n\n"
            "https://example.com/b\n"
        )
        parsed = parse_digest(text)
        filtered_prompt, dropped = filter_digest_by_accepted_urls(
            parsed, ["https://example.com/b"]
        )
        self.assertEqual(len(dropped), 1)
        self.assertIn("Story A", dropped[0].label)
        self.assertNotIn("Story A", filtered_prompt)
        self.assertIn("### World", filtered_prompt)
        self.assertIn("Story B", filtered_prompt)


class TestDomainRulesAndRouting(unittest.TestCase):
    def test_candidate_domains_respects_multipart_tlds(self) -> None:
        self.assertEqual(candidate_domains("https://edition.cnn.com/story"), ["edition.cnn.com", "cnn.com"])
        self.assertEqual(candidate_domains("https://en.globes.co.il/article"), ["en.globes.co.il", "globes.co.il"])
        self.assertEqual(candidate_domains("https://www.timesofisrael.com/x"), ["timesofisrael.com"])

    def test_migration_from_legacy_source_health_and_reclassify_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            legacy_path = Path(tmp) / "source_health.json"
            rules_path = Path(tmp) / "domain_rules.json"
            legacy_path.write_text(
                json.dumps(
                    {
                        "domains": {
                            "apnews.com": {"total_successes": 3, "total_failures": 0, "consecutive_failures": 0, "blacklisted": False},
                            "cnn.com": {"total_successes": 0, "total_failures": 2, "consecutive_failures": 2, "blacklisted": False},
                            "paywall.com": {"total_successes": 0, "total_failures": 5, "consecutive_failures": 5, "blacklisted": True},
                        }
                    }
                ),
                encoding="utf-8",
            )

            store = DomainRuleStore.load(rules_path, legacy_health_path=legacy_path, seed_path=None)
            self.assertEqual(store.lookup("https://www.jewishrhody.com/stories/x,1")[1].state, "SPECIAL")
            self.assertEqual(store.lookup("https://www.jewishrhody.com/stories/x,1")[1].function, "resolve_jewishrhody")
            self.assertEqual(store.lookup("https://apnews.com/a")[1].state, "PASS")
            self.assertEqual(store.lookup("https://paywall.com/a")[1].state, "BLOCK")
            # Failing non-blacklisted cnn.com stays unknown so Gemini classifies it
            self.assertIsNone(store.lookup("https://cnn.com/a"))

            # 3 consecutive failures on a PASS domain triggers needs_reclassify
            s1 = store.record_outcomes([], [("https://apnews.com/1", "err"), ("https://apnews.com/2", "err")], reclassify_threshold=3)
            self.assertEqual(s1.needs_reclassify, [])
            s2 = store.record_outcomes([], [("https://apnews.com/3", "err")], reclassify_threshold=3)
            self.assertEqual(s2.needs_reclassify, [("apnews.com", 3)])

            # Pass in same job resets failure streak
            s3 = store.record_outcomes(["https://apnews.com/ok"], [("https://apnews.com/fail", "err")], reclassify_threshold=3)
            self.assertEqual(s3.reset_domains, ["apnews.com"])
            self.assertEqual(store.domains["apnews.com"].consecutive_failures, 0)

    def test_anti_infinite_scroll_guards(self) -> None:
        self.assertEqual(
            should_stop_scroll(
                initial_pathname="/story-1",
                initial_article_count=1,
                current_pathname="/story-2",
                current_article_count=1,
                primary_bottom_in_viewport=2000,
                viewport_height=900,
                scroll_y=700,
                prev_scroll_y=0,
                text_growth=500,
                stagnant_steps=0,
            ),
            "url_changed",
        )
        self.assertEqual(
            should_stop_scroll(
                initial_pathname="/story-1",
                initial_article_count=1,
                current_pathname="/story-1",
                current_article_count=2,
                primary_bottom_in_viewport=2000,
                viewport_height=900,
                scroll_y=700,
                prev_scroll_y=0,
                text_growth=500,
                stagnant_steps=0,
            ),
            "new_article_appended",
        )
        self.assertEqual(
            should_stop_scroll(
                initial_pathname="/story-1",
                initial_article_count=1,
                current_pathname="/story-1",
                current_article_count=1,
                primary_bottom_in_viewport=850,
                viewport_height=900,
                scroll_y=1400,
                prev_scroll_y=700,
                text_growth=400,
                stagnant_steps=0,
            ),
            "reached_article_end",
        )
        self.assertIsNone(
            should_stop_scroll(
                initial_pathname="/story-1",
                initial_article_count=1,
                current_pathname="/story-1",
                current_article_count=1,
                primary_bottom_in_viewport=2500,
                viewport_height=900,
                scroll_y=700,
                prev_scroll_y=0,
                text_growth=600,
                stagnant_steps=0,
            )
        )

    def test_route_urls_with_mocked_gemini_classification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rules_path = tmp_path / "domain_rules.json"
            store = DomainRuleStore.load(rules_path)
            store.set_rule("knownpass.com", "PASS", reason="known")
            store.set_rule("knowndl.com", "DL", reason="known dl")
            store.set_rule("knownblock.com", "BLOCK", reason="paywall")

            fake_pdf = tmp_path / "sample.pdf"
            fake_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")

            class FakeDownloader:
                async def download_article(self, url: str, *, capture_for_classification: bool = False) -> DownloadedArticle:
                    return DownloadedArticle(
                        url=url,
                        final_url=url,
                        http_status=200,
                        title="Fake Article",
                        pdf_path=fake_pdf,
                        classify_pdf_path=fake_pdf if capture_for_classification else None,
                        word_count=500,
                        external_links=(OutboundLink(text="Read more", href="https://target.com/1"),),
                    )

            class FakeClassifier:
                async def classify(self, article: DownloadedArticle, *, notebooklm_failed_direct: bool = False) -> DomainClassification:
                    if "newpass.com" in article.url:
                        return DomainClassification(
                            state="PASS", confidence="high", reason="Clean article",
                            is_paywall=False, is_captcha_or_bot_wall=False, is_interstitial_or_stub=False,
                        )
                    if "newdl.com" in article.url:
                        return DomainClassification(
                            state="DL", confidence="high", reason="JS heavy",
                            is_paywall=False, is_captcha_or_bot_wall=False, is_interstitial_or_stub=False,
                        )
                    if "newblock.com" in article.url:
                        return DomainClassification(
                            state="BLOCK", confidence="high", reason="Hard paywall",
                            is_paywall=True, is_captcha_or_bot_wall=False, is_interstitial_or_stub=False,
                        )
                    return DomainClassification(
                        state="SPECIAL", confidence="high", reason="Stub linking out",
                        is_paywall=False, is_captcha_or_bot_wall=False, is_interstitial_or_stub=True,
                        special_summary="Short teaser with external link",
                        special_pattern="syndication_stub",
                        special_outbound_urls=["https://target.com/1"],
                        special_recommended_action="Extract external link",
                    )

            urls = [
                "https://knownpass.com/a",
                "https://knowndl.com/b",
                "https://knownblock.com/c",
                "https://newpass.com/d",
                "https://newdl.com/e",
                "https://newblock.com/f",
                "https://newspecial.com/g",
            ]
            routing = asyncio.run(
                route_urls_with_rules(
                    urls,
                    rule_store=store,
                    run_classification=True,
                    dl_enabled=True,
                    downloader=FakeDownloader(),  # type: ignore[arg-type]
                    classifier=FakeClassifier(),  # type: ignore[arg-type]
                )
            )
            self.assertEqual(routing.direct_urls, ["https://newpass.com/d", "https://knownpass.com/a"])
            self.assertEqual(routing.dl_urls, ["https://newdl.com/e", "https://knowndl.com/b"])
            self.assertIn("https://newpass.com/d", routing.prefetched_articles)
            self.assertIn("https://newdl.com/e", routing.prefetched_articles)
            self.assertIn("https://newpass.com/d", routing.newly_classified_pass)
            self.assertEqual(store.lookup("https://newpass.com/d")[1].state, "PASS")
            self.assertEqual(store.lookup("https://newdl.com/e")[1].state, "DL")
            self.assertEqual(store.lookup("https://newblock.com/f")[1].state, "BLOCK")
            self.assertEqual(store.lookup("https://newspecial.com/g")[1].state, "SPECIAL")
            self.assertIsNone(store.lookup("https://newspecial.com/g")[1].function)

            alert = format_special_source_alert(
                "newspecial.com",
                "https://newspecial.com/g",
                asyncio.run(FakeClassifier().classify(
                    DownloadedArticle(url="https://newspecial.com/g", final_url="https://newspecial.com/g", http_status=200, title="", pdf_path=fake_pdf)
                )),
            )
            self.assertIn("SPECIAL SOURCE DETECTED", alert)
            self.assertIn("https://target.com/1", alert)

    def test_transient_failures_auto_block_after_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rules_path = Path(tmp) / "domain_rules.json"
            store = DomainRuleStore.load(rules_path, seed_path=None)

            c1, b1 = store.record_transient_failure("washingtonpost.com", reason="timeout", threshold=3)
            self.assertEqual((c1, b1), (1, False))
            self.assertIsNone(store.lookup("https://www.washingtonpost.com/x"))
            store.save()

            store2 = DomainRuleStore.load(rules_path)
            c2, b2 = store2.record_transient_failure("washingtonpost.com", reason="timeout", threshold=3)
            self.assertEqual((c2, b2), (2, False))
            c3, b3 = store2.record_transient_failure("washingtonpost.com", reason="timeout", threshold=3)
            self.assertEqual((c3, b3), (3, True))
            store2.save()

            store3 = DomainRuleStore.load(rules_path)
            hit = store3.lookup("https://www.washingtonpost.com/x")
            self.assertIsNotNone(hit)
            self.assertEqual(hit[1].state, "BLOCK")
            self.assertNotIn("washingtonpost.com", store3.transient_failures)

    def test_article_downloader_and_classifier_enforce_hard_timeouts(self) -> None:
        import time

        class _HangingPage:
            url = "https://stalled.example.com/article"

            def set_default_timeout(self, ms: int) -> None:
                pass

            async def goto(self, url: str, **kwargs):
                return type("Resp", (), {"status": 200})()

            async def wait_for_load_state(self, *args, **kwargs):
                return None

            async def wait_for_timeout(self, ms: int):
                return None

            async def evaluate(self, script: str, *args):
                return {
                    "pathname": "/article",
                    "articleCount": 1,
                    "primaryTextLen": 500,
                    "viewportHeight": 900,
                    "scrollY": 100.0,
                    "primaryBottomInViewport": 500.0,
                    "title": "Stalled Page",
                    "wordCount": 120,
                    "textExcerpt": "Article text excerpt.",
                    "externalLinks": [],
                    "bodyHtml": "",
                    "textLen": 0,
                }

            async def pdf(self, **kwargs):
                await asyncio.sleep(5.0)

            async def close(self):
                return None

        class _FakeContext:
            async def new_page(self):
                return _HangingPage()

        with tempfile.TemporaryDirectory() as tmp:
            dl = ArticleDownloader(Path(tmp), total_timeout_s=0.35, pdf_timeout_s=0.15)
            dl._context = _FakeContext()
            article = asyncio.run(
                dl.download_article("https://stalled.example.com/article", capture_for_classification=True)
            )
            self.assertIsNotNone(article.error)
            self.assertIn("TimeoutError", article.error)
            self.assertIsNone(article.pdf_path)

            # GeminiDomainClassifier hard timeout returns TRANSIENT_ERROR instead of hanging.
            class _SlowModels:
                def generate_content(self, **kwargs):
                    time.sleep(1.5)
                    raise AssertionError("should have timed out")

            slow_client = type("SlowClient", (), {"models": _SlowModels()})()
            clf = GeminiDomainClassifier(client=slow_client, timeout_s=0.15)
            ready_art = DownloadedArticle(
                url="https://stalled.example.com/article",
                final_url="https://stalled.example.com/article",
                http_status=200,
                title="Test",
                pdf_path=None,
            )
            res = asyncio.run(clf.classify(ready_art))
            self.assertEqual(res.state, "TRANSIENT_ERROR")
            self.assertIn("timed out", res.reason.lower())


class TestGoogleNewsEnricher(unittest.TestCase):
    def test_find_sparse_topics_after_block_filtering(self) -> None:
        sample_text = SAMPLE_PATH.read_text(encoding="utf-8")
        parsed = parse_digest(sample_text, exclude_final_note=True)

        # Simulate washingtonpost.com and fortune.com being blocked (Economics goes 3 -> 1)
        # and cnet/tomshardware blocked (Tech goes 3 -> 1).
        url_map = {
            "https://www.washingtonpost.com/business/2026/12/03/sample-markets-rates/": None,
            "https://fortune.com/2026/12/03/sample-markets-mixed-rate-outlook/": None,
            "https://www.cnet.com/tech/sample-open-source-robotics-benchmark/": None,
            "https://www.tomshardware.com/tech-industry/sample-robotics-sim-suite": None,
        }
        remapped = remap_digest_urls(parsed, url_map)
        sparse = find_sparse_topics(remapped, min_articles=3, target_articles=4)

        self.assertEqual(len(sparse), 2)
        self.assertIn("Robotics", sparse[0].label)
        self.assertEqual(len(sparse[0].existing_urls), 1)
        self.assertEqual(sparse[0].needed, 3)
        self.assertIn("Global Markets", sparse[1].label)
        self.assertEqual(len(sparse[1].existing_urls), 1)
        self.assertEqual(sparse[1].needed, 3)

    def test_shortlist_filters_block_old_existing_and_includes_cluster_siblings(self) -> None:
        now = dt.datetime(2026, 12, 10, 12, 0, tzinfo=dt.timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            store = DomainRuleStore.load(Path(tmp) / "domain_rules.json", seed_path=None)
            store.set_rule("nytimes.com", "BLOCK", reason="anti-bot")

            topic = SparseTopicQuery(
                block_index=4,
                label="[Finances] Playtika to Lay Off Another 15% of Workforce",
                text=(
                    "Playtika to Lay Off Another 15% of Workforce as Israeli Gaming Giant Cuts Costs: "
                    "Israeli mobile gaming company Playtika announced Wednesday it will lay off another "
                    "15% of its employees under CEO Robert Antokol."
                ),
                existing_urls=("https://en.globes.co.il/playtika-existing",),
                needed=3,
            )

            articles = [
                DashboardArticle(
                    id=1,
                    title="Playtika announces 15% workforce layoffs amid mobile gaming slowdown",
                    url="https://www.calcalistech.com/playtika-layoffs",
                    published_at=now - dt.timedelta(hours=3),
                    cluster_id="C1",
                ),
                # Cluster sibling with shorter title that might have fewer overlapping words alone
                DashboardArticle(
                    id=2,
                    title="Gaming studio cuts staff after quarterly review",
                    url="https://www.reuters.com/playtika-cuts-staff",
                    published_at=now - dt.timedelta(hours=4),
                    cluster_id="C1",
                ),
                # Already present in digest -> excluded
                DashboardArticle(
                    id=3,
                    title="Playtika to lay off 15% of employees",
                    url="https://en.globes.co.il/playtika-existing",
                    published_at=now - dt.timedelta(hours=2),
                ),
                # Blocked domain -> excluded
                DashboardArticle(
                    id=4,
                    title="Playtika layoffs shake Israeli gaming industry",
                    url="https://www.nytimes.com/playtika-layoffs",
                    published_at=now - dt.timedelta(hours=2),
                ),
                # Stale article (> 48h old) -> excluded
                DashboardArticle(
                    id=5,
                    title="Playtika layoffs announced earlier this month",
                    url="https://www.timesofisrael.com/old-playtika",
                    published_at=now - dt.timedelta(hours=72),
                ),
                # Unrelated article -> excluded by lexical overlap
                DashboardArticle(
                    id=6,
                    title="NASA launches lunar orbiter from Kennedy Space Center",
                    url="https://apnews.com/nasa-lunar-orbiter",
                    published_at=now - dt.timedelta(hours=1),
                ),
            ]

            shortlist = shortlist_articles_for_topic(
                topic,
                articles,
                excluded_urls=set(topic.existing_urls),
                rule_store=store,
                max_age_hours=48.0,
                now_utc=now,
            )
            urls = [a.url for a in shortlist]
            self.assertEqual(
                urls,
                [
                    "https://www.calcalistech.com/playtika-layoffs",
                    "https://www.reuters.com/playtika-cuts-staff",
                ],
            )

    def test_match_articles_with_ollama_validates_indices_and_caps_results(self) -> None:
        topic = SparseTopicQuery(
            block_index=0,
            label="Playtika Layoffs",
            text="Playtika lays off 15% of its staff.",
            existing_urls=(),
            needed=2,
        )
        shortlist = [
            DashboardArticle(id=1, title="Playtika cuts 15%", url="https://a.com/1"),
            DashboardArticle(id=2, title="Playtika announces layoffs", url="https://b.com/2"),
            DashboardArticle(id=3, title="Playtika stock drops", url="https://c.com/3"),
        ]

        class FakeOllama:
            def chat(self, **kwargs):
                return {"message": {"content": json.dumps({"article_indices": [1, 99, -1, 1, 0, 2]})}}

        picked = match_articles_with_ollama(
            topic,
            shortlist,
            max_articles=2,
            ollama_client=FakeOllama(),
        )
        self.assertEqual([a.url for a in picked], ["https://b.com/2", "https://a.com/1"])

        class FailingOllama:
            def chat(self, **kwargs):
                raise RuntimeError("connection refused")

        self.assertEqual(
            match_articles_with_ollama(topic, shortlist, max_articles=2, ollama_client=FailingOllama()),
            [],
        )

    def test_enrich_sparse_topics_dedupes_across_topics_and_reuses_fresh_cache(self) -> None:
        now = dt.datetime(2026, 12, 10, 14, 0, tzinfo=dt.timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "gnews_cache.json"
            scrape_calls = 0

            async def fake_scrape() -> list[DashboardArticle]:
                nonlocal scrape_calls
                scrape_calls += 1
                return [
                    DashboardArticle(
                        id=1,
                        title="Ora raises $75M to redesign web for AI agents",
                        url="https://techcrunch.com/ora-75m",
                        published_at=now - dt.timedelta(hours=2),
                    ),
                    DashboardArticle(
                        id=2,
                        title="Israeli AI startup Ora lands $75 million funding",
                        url="https://reuters.com/ora-funding",
                        published_at=now - dt.timedelta(hours=3),
                    ),
                ]

            class FakeOllama:
                def chat(self, **kwargs):
                    # Always propose index 0 of whatever shortlist it receives.
                    return {"message": {"content": json.dumps({"article_indices": [0]})}}

            sparse_topics = [
                SparseTopicQuery(
                    block_index=2,
                    label="Ora Funding A",
                    text="Israeli AI startup Ora raises $75 million to redesign web for AI agents.",
                    existing_urls=(),
                    needed=1,
                ),
                SparseTopicQuery(
                    block_index=3,
                    label="Ora Funding B",
                    text="Israeli AI startup Ora raises $75 million funding round for AI agents.",
                    existing_urls=(),
                    needed=1,
                ),
            ]

            # 1st run: fresh scrape, populates cache, and dedupes URLs across both topics.
            res1 = asyncio.run(
                enrich_sparse_topics(
                    sparse_topics,
                    existing_digest_urls=set(),
                    local_cache_path=cache_path,
                    shared_cache_paths=[cache_path],
                    cache_minutes=60.0,
                    ollama_client=FakeOllama(),
                    scrape_fn=fake_scrape,
                    now_utc=now,
                )
            )
            self.assertEqual(scrape_calls, 1)
            self.assertIsNone(res1.used_cache_path)
            self.assertEqual(res1.total_added, 2)
            url_topic_a = res1.added_by_block[2][0].url
            url_topic_b = res1.added_by_block[3][0].url
            self.assertNotEqual(url_topic_a, url_topic_b)
            self.assertTrue(cache_path.exists())

            # 2nd run 20 min later: reuses fresh cache without scraping again.
            res2 = asyncio.run(
                enrich_sparse_topics(
                    sparse_topics,
                    existing_digest_urls=set(),
                    local_cache_path=cache_path,
                    shared_cache_paths=[cache_path],
                    cache_minutes=60.0,
                    ollama_client=FakeOllama(),
                    scrape_fn=fake_scrape,
                    now_utc=now + dt.timedelta(minutes=20),
                )
            )
            self.assertEqual(scrape_calls, 1)
            self.assertEqual(res2.used_cache_path, cache_path)
            self.assertEqual(res2.total_added, 2)

            # 3rd run 90 min later: cache expired, scrapes fresh again.
            res3 = asyncio.run(
                enrich_sparse_topics(
                    sparse_topics,
                    existing_digest_urls=set(),
                    local_cache_path=cache_path,
                    shared_cache_paths=[cache_path],
                    cache_minutes=60.0,
                    ollama_client=FakeOllama(),
                    scrape_fn=fake_scrape,
                    now_utc=now + dt.timedelta(minutes=90),
                )
            )
            self.assertEqual(scrape_calls, 2)
            self.assertIsNone(res3.used_cache_path)

            # Direct cache helper sanity check.
            save_dashboard_cache([DashboardArticle(id=9, title="Test", url="https://x.com/9")], cache_path, now_utc=now)
            loaded = load_fresh_dashboard_cache([cache_path], max_age_minutes=30.0, now_utc=now + dt.timedelta(minutes=10))
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded[0][0].url, "https://x.com/9")

    def test_attach_urls_to_topics_rescues_topic_during_pruning(self) -> None:
        raw = (
            "### Finances\n\n"
            "Playtika Layoffs: Playtika announces 15% workforce reduction.\n"
            "https://blocked.example.com/playtika\n"
        )
        parsed = parse_digest(raw)
        # Drop the original URL (as if BLOCKed in pre-routing), leaving 0 URLs on the topic.
        remapped = remap_digest_urls(parsed, {"https://blocked.example.com/playtika": None})
        sparse = find_sparse_topics(remapped, min_articles=3, target_articles=4)
        self.assertEqual(len(sparse), 1)
        idx = sparse[0].block_index

        gnews_url = "https://www.calcalistech.com/playtika-layoffs"
        enriched = attach_urls_to_topics(remapped, {idx: [gnews_url, gnews_url]})
        self.assertEqual(enriched.urls, [gnews_url])
        self.assertEqual(enriched.blocks[idx].urls, (gnews_url,))

        filtered_prompt, dropped = filter_digest_by_accepted_urls(enriched, [gnews_url])
        self.assertEqual(dropped, [])
        self.assertIn("Playtika Layoffs", filtered_prompt)


class TestRedditEnricher(unittest.TestCase):
    def test_infer_topic_categories_and_subreddit_selection(self) -> None:
        sample_text = SAMPLE_PATH.read_text(encoding="utf-8")
        parsed = parse_digest(sample_text, exclude_final_note=True)
        queries = build_reddit_topic_queries(parsed)

        self.assertEqual(len(queries), 4)
        self.assertEqual(queries[0].categories, ("US & Politics",))
        self.assertEqual(queries[1].categories, ("World News",))
        self.assertEqual(queries[2].categories, ("Technology",))
        self.assertIn("Economics", queries[3].categories)

        # Fallback to text keywords when section heading is generic or absent.
        self.assertEqual(
            infer_topic_categories("### Misc Updates", "Nvidia announced a new AI chip."),
            ("Technology",),
        )
        self.assertEqual(infer_topic_categories(None, "Local weather update."), ("Other",))

        subs = select_subreddits_for_queries(queries)
        self.assertIn("politics", subs)
        self.assertIn("worldnews", subs)
        self.assertIn("Economics", subs)

        overridden = select_subreddits_for_queries(
            queries, override_subreddits=["r/worldnews", "technology", "WORLDNEWS"]
        )
        self.assertEqual(overridden, ["worldnews", "technology"])

    def test_parse_shreddit_posts_and_comments_filters_bots_nsfw_stickied(self) -> None:
        raw_posts = [
            {
                "title": "Pinned megathread",
                "permalink": "/r/worldnews/comments/pin1/pinned_megathread/",
                "score": 100,
                "comments": 200,
                "stickied": True,
                "nsfw": False,
            },
            {
                "title": "NSFW post",
                "permalink": "/r/worldnews/comments/nsfw1/nsfw_post/",
                "score": 50,
                "comments": 40,
                "stickied": False,
                "nsfw": True,
            },
            {
                "title": "Senate passes second Epstein transparency bill unanimously",
                "permalink": "/r/politics/comments/abc123/senate_passes_epstein_bill/",
                "score": 4200,
                "comments": 350,
                "ts": "2026-12-10T18:00:00Z",
                "stickied": False,
                "nsfw": False,
            },
        ]
        threads = parse_shreddit_posts(raw_posts, fallback_subreddit="news")
        self.assertEqual(len(threads), 1)
        th = threads[0]
        self.assertEqual(th.thread_id, "abc123")
        self.assertEqual(th.subreddit, "politics")
        self.assertTrue(th.url.startswith("https://www.reddit.com/r/politics/comments/abc123"))

        raw_comments = [
            {"author": "AutoModerator", "score": 1, "body": "Reminder of rules.", "stickied": True},
            {"author": "gone_user", "score": 10, "body": "[deleted]", "stickied": False},
            {
                "author": "legal_eagle",
                "score": 512,
                "body": "Unanimous Senate passage puts immediate pressure on DOJ disclosures.",
                "stickied": False,
                "replies": [
                    {"author": "deleted_reply", "score": 3, "body": "[removed]", "stickied": False},
                    {"author": "policy_nerd", "score": 88, "body": "Agreed, especially state AG standing.", "stickied": False},
                ],
            },
        ]
        comments = parse_shreddit_comments(raw_comments)
        self.assertEqual(len(comments), 1)
        self.assertEqual(comments[0].author, "legal_eagle")
        self.assertEqual(len(comments[0].replies), 1)
        self.assertEqual(comments[0].replies[0].author, "policy_nerd")

        th.comments = comments
        th.topic_title = "[Global Politics] Congress Passes Second Epstein Bill"
        rendered = th.to_notebooklm_text()
        self.assertIn("# Reddit Discussion: Senate passes second Epstein transparency bill", rendered)
        self.assertIn("legal_eagle", rendered)
        self.assertIn("Reply by u/policy_nerd", rendered)

    def test_shortlist_and_ollama_matching_with_cross_topic_dedup_and_cache(self) -> None:
        now = dt.datetime(2026, 12, 11, 10, 0, tzinfo=dt.timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "reddit_feed_cache.json"
            scrape_calls = 0

            async def fake_scrape(subs: list[str]) -> dict[str, list[RedditThread]]:
                nonlocal scrape_calls
                scrape_calls += 1
                return {
                    "Economics": [
                        RedditThread(
                            thread_id="t1",
                            title="Playtika announces 15% layoffs across gaming studios",
                            subreddit="Economics",
                            url="https://www.reddit.com/r/Economics/comments/t1/playtika/",
                            score=310,
                            num_comments=45,
                            created_utc=now - dt.timedelta(hours=4),
                        ),
                        RedditThread(
                            thread_id="t2",
                            title="Israeli mobile gaming studio Playtika cuts 15% of workforce",
                            subreddit="business",
                            url="https://www.reddit.com/r/business/comments/t2/playtika/",
                            score=180,
                            num_comments=30,
                            created_utc=now - dt.timedelta(hours=5),
                        ),
                        RedditThread(
                            thread_id="t_low",
                            title="Playtika stock ticker discussion",
                            subreddit="Economics",
                            url="https://www.reddit.com/r/Economics/comments/t_low/playtika/",
                            score=2,
                            num_comments=1,
                            created_utc=now - dt.timedelta(hours=2),
                        ),
                    ]
                }

            async def fake_comments(th: RedditThread) -> tuple[str, list[RedditComment]]:
                return (
                    f"Summary selftext for {th.thread_id}",
                    [RedditComment(author="commenter1", score=42, body=f"Reaction on {th.thread_id}")],
                )

            class FakeOllama:
                def chat(self, **kwargs):
                    return {"message": {"content": json.dumps({"thread_indices": [0, 99, 0]})}}

            queries = [
                RedditTopicQuery(
                    block_index=0,
                    label="Playtika Layoffs A",
                    text="Playtika to lay off 15% of workforce as Israeli gaming giant cuts costs.",
                    section="### Finances",
                    categories=("Economics",),
                ),
                RedditTopicQuery(
                    block_index=1,
                    label="Playtika Layoffs B",
                    text="Playtika cuts 15% of staff amid mobile gaming slowdown.",
                    section="### Finances",
                    categories=("Economics",),
                ),
            ]

            res1 = asyncio.run(
                find_reddit_discussions(
                    queries,
                    max_threads_per_topic=1,
                    min_comments=15,
                    subreddits=["Economics"],
                    cache_minutes=60.0,
                    local_cache_path=cache_path,
                    shared_cache_paths=[cache_path],
                    ollama_client=FakeOllama(),
                    scrape_subreddits_fn=fake_scrape,
                    fetch_comments_fn=fake_comments,
                    now_utc=now,
                )
            )
            self.assertEqual(scrape_calls, 1)
            self.assertEqual(res1.total_threads, 2)
            self.assertEqual(len(res1.unique_threads), 2)
            self.assertNotEqual(res1.threads_by_block[0][0].thread_id, res1.threads_by_block[1][0].thread_id)
            self.assertEqual(res1.threads_by_block[0][0].comments[0].author, "commenter1")
            self.assertIn("Summary selftext", res1.threads_by_block[0][0].selftext)
            self.assertTrue(cache_path.exists())

            # Second run within TTL reuses cached feeds instead of sweeping Reddit again.
            res2 = asyncio.run(
                find_reddit_discussions(
                    queries,
                    max_threads_per_topic=1,
                    min_comments=15,
                    subreddits=["Economics"],
                    cache_minutes=60.0,
                    local_cache_path=cache_path,
                    shared_cache_paths=[cache_path],
                    ollama_client=FakeOllama(),
                    scrape_subreddits_fn=fake_scrape,
                    fetch_comments_fn=fake_comments,
                    now_utc=now + dt.timedelta(minutes=25),
                )
            )
            self.assertEqual(scrape_calls, 1)
            self.assertEqual(res2.cached_subreddits, ["Economics"])
            self.assertEqual(res2.total_threads, 2)

    def test_reddit_attachment_annotations_and_topic_rescue_during_pruning(self) -> None:
        raw = (
            "### Finances\n\n"
            "Playtika Layoffs: Playtika announces 15% workforce reduction.\n"
            "https://failed-news.example.com/playtika\n\n"
            "Nvidia Earnings: Nvidia posts steady quarter.\n"
            "https://ok-news.example.com/nvidia\n"
        )
        parsed = parse_digest(raw)
        queries = build_reddit_topic_queries(parsed)
        playtika_idx = queries[0].block_index

        reddit_thread = RedditThread(
            thread_id="rd1",
            title="Playtika cuts 15% of staff",
            subreddit="Economics",
            url="https://www.reddit.com/r/Economics/comments/rd1/playtika/",
            num_comments=64,
        )
        attached = attach_reddit_threads_to_topics(parsed, {playtika_idx: [reddit_thread]})
        remapped = remap_digest_urls(attached, {"https://failed-news.example.com/playtika": None})
        self.assertEqual([t.thread_id for t in collect_digest_reddit_threads(remapped)], ["rd1"])

        # Playtika has 0 accepted news URLs, yet survives pruning because rd1 was accepted.
        filtered_prompt, dropped = filter_digest_by_accepted_urls(
            remapped,
            ["https://ok-news.example.com/nvidia"],
            accepted_reddit_ids=["rd1"],
            drop_empty_topics=True,
        )
        self.assertEqual(dropped, [])
        self.assertIn("Playtika Layoffs", filtered_prompt)
        self.assertIn('Reddit discussions attached: r/Economics: "Playtika cuts 15% of staff" (64 comments)', filtered_prompt)
        # Topic without Reddit threads keeps its original clean text without Reddit annotation.
        self.assertTrue(filtered_prompt.endswith("Nvidia Earnings: Nvidia posts steady quarter."))

    def test_render_combined_reddit_source_unifies_threads_by_topic(self) -> None:
        t1 = RedditThread(
            thread_id="r1",
            title="Playtika announces 15% layoffs",
            subreddit="Economics",
            url="https://www.reddit.com/r/Economics/comments/r1/playtika/",
            score=210,
            num_comments=45,
            selftext="Company memo details.",
            comments=[
                RedditComment(
                    author="alice",
                    score=80,
                    body="Big impact on local gaming sector.",
                    replies=[RedditComment(author="bob", score=14, body="Indeed.")],
                )
            ],
            topic_title="[Finances] Playtika Layoffs",
        )
        t2 = RedditThread(
            thread_id="r2",
            title="Senate approves infrastructure oversight bill",
            subreddit="politics",
            url="https://www.reddit.com/r/politics/comments/r2/senate/",
            score=420,
            num_comments=95,
            comments=[],
            topic_title="[US & Politics] Senate Vote",
        )
        # Duplicate thread_id r1 should be deduplicated automatically.
        title, content = render_combined_reddit_source(
            [t1, t2, t1],
            digest_title="News Digest - Wednesday",
        )
        self.assertEqual(title, "Reddit Community Discussions (2 threads)")
        self.assertIn("# Reddit Community Discussions", content)
        self.assertIn("- **Digest:** News Digest - Wednesday", content)
        self.assertIn("- **Topics Covered:** 2 | **Threads Included:** 2", content)
        self.assertIn("## Topic: [Finances] Playtika Layoffs", content)
        self.assertIn("## Topic: [US & Politics] Senate Vote", content)
        self.assertIn("### r/Economics: Playtika announces 15% layoffs", content)
        self.assertIn("### r/politics: Senate approves infrastructure oversight bill", content)
        self.assertIn("Reply by u/bob (score: 14):", content)
        self.assertEqual(content.count("https://www.reddit.com/r/Economics/comments/r1/playtika/"), 1)


class TestSnapshotAndAutoLogin(unittest.TestCase):
    def test_save_and_load_run_snapshot_roundtrip(self) -> None:
        raw = (
            "Here's your curated news headlines digest for Friday, December 11, 2026:\n\n"
            "### Finances\n\n"
            "Moon Active Layoffs: Moon Active cuts 10% of workforce.\n"
            "https://en.globes.co.il/en/article-moon-active\n\n"
            "*(Note: Entertainment omitted.)*"
        )
        parsed = parse_digest(raw, exclude_final_note=True)
        thread = RedditThread(
            thread_id="t99",
            title="Moon Active lays off 10% of staff",
            subreddit="gaming",
            url="https://www.reddit.com/r/gaming/comments/t99/moon_active/",
            score=210,
            num_comments=48,
            created_utc=dt.datetime(2026, 12, 11, 8, 30, tzinfo=dt.timezone.utc),
            selftext="Discussion post body",
            comments=[
                RedditComment(
                    author="user_one",
                    score=75,
                    body="Top reaction comment.",
                    replies=[RedditComment(author="user_two", score=12, body="Follow-up reply.")],
                )
            ],
            topic_title="[Finances] Moon Active Layoffs",
        )
        topic_idx = next(i for i, b in enumerate(parsed.blocks) if b.kind == "topic")
        enriched = attach_reddit_threads_to_topics(parsed, {topic_idx: [thread]})

        with tempfile.TemporaryDirectory() as tmp:
            snap_path = Path(tmp) / "last_run.json"
            save_run_snapshot(
                enriched,
                path=snap_path,
                source_label="clipboard",
                notebook_title="Custom Title",
                pre_resolved=[("https://orig.com/1", "https://target.com/1")],
                pre_dropped=[("https://blocked.com/1", "rule BLOCK")],
            )
            loaded, meta = load_run_snapshot(snap_path)

            self.assertEqual(loaded, enriched)
            self.assertEqual(meta["source_label"], "clipboard")
            self.assertEqual(meta["notebook_title"], "Custom Title")
            self.assertEqual(meta["pre_resolved"], [("https://orig.com/1", "https://target.com/1")])
            self.assertEqual(meta["pre_dropped"], [("https://blocked.com/1", "rule BLOCK")])

    def test_stage_checkpoints_save_load_and_clear(self) -> None:
        now = dt.datetime(2026, 12, 17, 5, 0, tzinfo=dt.timezone.utc)
        parsed = parse_digest(
            "### US & Politics\n\nVote: Passed bill.\nhttps://apnews.com/vote\n",
            exclude_final_note=True,
        )
        topic = SelectableTopic(
            topic_id="1.1",
            category="US & Politics",
            title="Vote",
            summary="Passed bill.",
            articles=[
                DashboardArticle(
                    id=1,
                    title="Vote passes Senate",
                    url="https://apnews.com/vote",
                    published_at=now,
                )
            ],
            from_clipboard=True,
            clipboard_text="Vote: Passed bill.",
            last_updated=now,
        )

        with tempfile.TemporaryDirectory() as tmp:
            snap_path = Path(tmp) / "last_run.json"
            ckpt_dir = Path(tmp) / "checkpoints"

            # Legacy last_run.json without "stage" defaults to "reddit_enriched".
            save_run_snapshot(parsed, path=snap_path, source_label="legacy")
            raw_legacy = json.loads(snap_path.read_text(encoding="utf-8"))
            raw_legacy.pop("stage", None)
            snap_path.write_text(json.dumps(raw_legacy), encoding="utf-8")
            legacy_ckpt = load_stage_checkpoint(snapshot_path=snap_path, checkpoints_dir=ckpt_dir)
            self.assertEqual(legacy_ckpt["stage"], "reddit_enriched")

            # Stage 1: grouped
            save_stage_checkpoint(
                "grouped",
                snapshot_path=snap_path,
                checkpoints_dir=ckpt_dir,
                selectable_topics=[topic],
                source_label="clipboard",
                notebook_title="Digest Dec 17",
                pre_resolved=[("https://orig.com/a", "https://target.com/a")],
                gnews_note="fresh scrape",
                dashboard_count=12,
            )
            self.assertTrue((ckpt_dir / "stage_1_grouped.json").exists())
            c1 = load_stage_checkpoint(snapshot_path=snap_path, checkpoints_dir=ckpt_dir)
            self.assertEqual(c1["stage"], "grouped")
            self.assertEqual(len(c1["selectable_topics"]), 1)
            self.assertEqual(c1["selectable_topics"][0].title, "Vote")
            self.assertEqual(c1["dashboard_count"], 12)

            # Stage 2: translated
            topic.title_ru = "Голосование"
            topic.summary_ru = "Законопроект принят."
            save_stage_checkpoint(
                "translated",
                snapshot_path=snap_path,
                checkpoints_dir=ckpt_dir,
                selectable_topics=[topic],
                source_label="clipboard",
                notebook_title="Digest Dec 17",
            )
            self.assertTrue((ckpt_dir / "stage_2_translated.json").exists())
            c2 = load_stage_checkpoint(snapshot_path=snap_path, checkpoints_dir=ckpt_dir)
            self.assertEqual(c2["stage"], "translated")
            self.assertEqual(c2["selectable_topics"][0].title_ru, "Голосование")

            # Stage 3: selected -> Stage 4: reddit_enriched
            save_stage_checkpoint(
                "selected",
                snapshot_path=snap_path,
                checkpoints_dir=ckpt_dir,
                parsed=parsed,
                source_label="web selector (1/1 topics)",
                notebook_title="Digest Dec 17",
            )
            save_stage_checkpoint(
                "reddit_enriched",
                snapshot_path=snap_path,
                checkpoints_dir=ckpt_dir,
                parsed=parsed,
                source_label="web selector (1/1 topics)",
                notebook_title="Digest Dec 17",
            )
            latest = load_stage_checkpoint(snapshot_path=snap_path, checkpoints_dir=ckpt_dir)
            self.assertEqual(latest["stage"], "reddit_enriched")

            # Explicit stage override loads an earlier stage from checkpoints_dir.
            overridden = load_stage_checkpoint(
                snapshot_path=snap_path,
                checkpoints_dir=ckpt_dir,
                stage_override="translated",
            )
            self.assertEqual(overridden["stage"], "translated")
            self.assertEqual(overridden["selectable_topics"][0].title_ru, "Голосование")

            # clear_stage_checkpoints removes all stage_*.json files cleanly.
            clear_stage_checkpoints(ckpt_dir)
            self.assertEqual(list(ckpt_dir.glob("stage_*.json")), [])

    def test_run_notebooklm_auto_login_retries_after_auth_error(self) -> None:
        parsed = parse_digest("Story headline: Body text.\nhttps://example.com/a\n")
        routing = RoutingResult(direct_urls=["https://example.com/a"])

        class _RetrySucceeded(Exception):
            pass

        with tempfile.TemporaryDirectory() as tmp:
            store = DomainRuleStore.load(Path(tmp) / "domain_rules.json")

            # Case 1: auto_login=True triggers login_fn once and retries from_storage.
            storage_calls = 0
            login_profiles: list[str | None] = []

            def fake_from_storage(profile=None):
                nonlocal storage_calls
                storage_calls += 1
                if storage_calls == 1:
                    raise FileNotFoundError("no auth storage")
                raise _RetrySucceeded("entered 2nd attempt")

            async def fake_login(profile: str | None) -> bool:
                login_profiles.append(profile)
                return True

            with patch("notebooklm.NotebookLMClient.from_storage", side_effect=fake_from_storage):
                with self.assertRaises(_RetrySucceeded):
                    asyncio.run(
                        run_notebooklm(
                            parsed,
                            routing=routing,
                            rule_store=store,
                            reclassify_threshold=1,
                            downloader=None,
                            classifier=None,
                            run_classification=False,
                            dl_enabled=False,
                            title=None,
                            notebook_id=None,
                            profile="work",
                            audio_format_name="deep-dive",
                            audio_length_name="default",
                            language=None,
                            wait_for_audio=False,
                            download=False,
                            output_path=None,
                            source_timeout=30.0,
                            audio_timeout=60.0,
                            auto_login=True,
                            login_fn=fake_login,
                        )
                    )
            self.assertEqual(storage_calls, 2)
            self.assertEqual(login_profiles, ["work"])

            # Case 2: auto_login=False skips login_fn and exits cleanly with SystemExit(1).
            login_called_no_auto: list[str | None] = []

            async def fake_login_should_not_run(profile: str | None) -> bool:
                login_called_no_auto.append(profile)
                return True

            with patch(
                "notebooklm.NotebookLMClient.from_storage",
                side_effect=FileNotFoundError("no auth storage"),
            ):
                with self.assertRaises(SystemExit) as cm:
                    asyncio.run(
                        run_notebooklm(
                            parsed,
                            routing=routing,
                            rule_store=store,
                            reclassify_threshold=1,
                            downloader=None,
                            classifier=None,
                            run_classification=False,
                            dl_enabled=False,
                            title=None,
                            notebook_id=None,
                            profile=None,
                            audio_format_name="deep-dive",
                            audio_length_name="default",
                            language=None,
                            wait_for_audio=False,
                            download=False,
                            output_path=None,
                            source_timeout=30.0,
                            audio_timeout=60.0,
                            auto_login=False,
                            login_fn=fake_login_should_not_run,
                        )
                    )
            self.assertEqual(cm.exception.code, 1)
            self.assertEqual(login_called_no_auto, [])


class TestTopicGrouper(unittest.TestCase):
    def test_build_selectable_topics_merges_clipboard_and_gnews_and_filters_stale(self) -> None:
        now = dt.datetime(2026, 12, 14, 15, 0, tzinfo=dt.timezone.utc)
        raw = (
            "### US & Politics\n\n"
            "Senate Vote: Lawmakers pass key procedural bill in late session.\n"
            "https://apnews.com/senate-vote\n\n"
            "### Finances\n\n"
            "Ora Raises $75M: Startup builds agentic web stack.\n"
            "https://www.calcalistech.com/ora-75m\n"
        )
        parsed = parse_digest(raw)
        gnews_articles = [
            DashboardArticle(
                id=10,
                title="Lawmakers win procedural Senate vote ahead of deadline",
                url="https://www.npr.org/senate-vote",
                published_at=now - dt.timedelta(hours=1),
                cluster_id="C1",
            ),
            DashboardArticle(
                id=11,
                title="DeepSeek plans $250B Shanghai IPO listing",
                url="https://www.reuters.com/deepseek-ipo",
                published_at=now - dt.timedelta(hours=3),
            ),
            DashboardArticle(
                id=12,
                title="Old unrelated museum exhibit",
                url="https://example.com/old-museum",
                published_at=now - dt.timedelta(hours=90),
            ),
        ]

        class _FakeModels:
            def generate_content(self, **kwargs):
                resp_obj = TopicGroupingResponse(
                    topics=[
                        # Merges clipboard unit 0 with matching Google News unit 2
                        GroupedTopicSchema(
                            category="US & Politics",
                            topic_title="Senate Procedural Vote",
                            summary="Lawmakers advance bill.",
                            unit_ids=[0, 2],
                        ),
                        GroupedTopicSchema(
                            category="Economics",
                            topic_title="DeepSeek $250B IPO",
                            summary="DeepSeek considers Shanghai IPO.",
                            unit_ids=[3],
                        ),
                        GroupedTopicSchema(
                            category="Other",
                            topic_title="Old Museum Exhibit",
                            summary="Old exhibit.",
                            unit_ids=[4],
                        ),
                    ]
                )
                # Notice clipboard unit 1 (Ora) intentionally omitted to test recovery fallback!
                return type("Resp", (), {"parsed": resp_obj, "text": resp_obj.model_dump_json()})()

        class _FakeGemini:
            def __init__(self) -> None:
                self.models = _FakeModels()

        # Pass empty recovery by making 2nd call omit unit 1 too, verifying singleton fallback preserves from_clipboard.
        class _FakeModelsRecoverOnce:
            def __init__(self) -> None:
                self.calls = 0

            def generate_content(self, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return _FakeModels().generate_content(**kwargs)
                empty_obj = TopicGroupingResponse(topics=[])
                return type("Resp", (), {"parsed": empty_obj, "text": empty_obj.model_dump_json()})()

        fake_client = type("Client", (), {"models": _FakeModelsRecoverOnce()})()
        topics = build_selectable_topics(
            parsed,
            gnews_articles,
            max_age_hours=48.0,
            now_utc=now,
            gemini_client=fake_client,
        )

        # Old museum exhibit (>48h, not from clipboard) should be filtered out; 3 topics remain.
        self.assertEqual(len(topics), 3)
        by_title = {t.title: t for t in topics}
        self.assertIn("Senate Vote", by_title)
        self.assertTrue(by_title["Senate Vote"].from_clipboard)
        self.assertEqual(
            [a.url for a in by_title["Senate Vote"].articles],
            ["https://apnews.com/senate-vote", "https://www.npr.org/senate-vote"],
        )
        self.assertTrue(by_title["Ora Raises $75M"].from_clipboard)
        self.assertEqual(by_title["Ora Raises $75M"].category, "Economics")

        # Curated clipboard topic Ora should sort before unchecked Google News DeepSeek in Economics.
        econ_topics = [t for t in topics if t.category == "Economics"]
        self.assertEqual([t.title for t in econ_topics], ["Ora Raises $75M", "DeepSeek $250B IPO"])
        self.assertFalse(econ_topics[1].from_clipboard)

        # Convert selected topics back into ParsedDigest for downstream Reddit/NotebookLM steps.
        rebuilt = selectable_topics_to_parsed_digest(
            [by_title["Senate Vote"], econ_topics[1]],
            title="News Digest - Test",
            excluded_note="Note omitted.",
        )
        self.assertEqual(rebuilt.title, "News Digest - Test")
        self.assertEqual(rebuilt.excluded_note, "Note omitted.")
        self.assertIn("Senate Vote: Lawmakers pass key procedural bill", rebuilt.prompt)
        self.assertIn("DeepSeek $250B IPO: DeepSeek considers Shanghai IPO.", rebuilt.prompt)
        self.assertEqual(
            rebuilt.urls,
            [
                "https://apnews.com/senate-vote",
                "https://www.npr.org/senate-vote",
                "https://www.reuters.com/deepseek-ipo",
            ],
        )


class TestRussianTranslator(unittest.TestCase):
    def test_cyrillic_detection_and_relative_age_ru(self) -> None:
        self.assertTrue(is_predominantly_cyrillic("Новости Израиля сегодня"))
        self.assertFalse(is_predominantly_cyrillic("Israel Election Results"))
        now = dt.datetime(2026, 12, 14, 15, 0, tzinfo=dt.timezone.utc)
        self.assertEqual(format_relative_age_ru(now - dt.timedelta(minutes=15), now_utc=now), "15 мин назад")
        self.assertEqual(format_relative_age_ru(now - dt.timedelta(hours=3), now_utc=now), "3 ч назад")
        self.assertEqual(format_relative_age_ru(None, now_utc=now, from_clipboard=True), "Из дайджеста")

    def test_batched_translation_with_fallback_and_already_russian_skip(self) -> None:
        calls: list[tuple[str, list[str]]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            host = request.url.host
            if host == "clients5.google.com":
                qs = request.url.params.get_list("q")
                calls.append((host, qs))
                if any("RATE_LIMIT" in q for q in qs):
                    return httpx.Response(429, text="Too Many Requests")
                if any("FAIL" in q for q in qs):
                    return httpx.Response(500, json={"error": "server"})
                return httpx.Response(200, json=[[f"RU:{q}", "en"] for q in qs])
            if host == "api.mymemory.translated.net":
                q = request.url.params.get("q", "")
                langpair = request.url.params.get("langpair", "")
                calls.append((f"{host}:{langpair}", [q]))
                if "FAIL" in q:
                    return httpx.Response(500, json={"error": "server"})
                return httpx.Response(
                    200,
                    json={
                        "responseStatus": 200,
                        "responseData": {"translatedText": f"MM({langpair}):{q}"},
                    },
                )
            return httpx.Response(404)

        transport = httpx.MockTransport(handler)

        # 1. Deduplication + already-Russian/empty skipping + multi-q batching in 1 call.
        out = asyncio.run(
            translate_texts_to_russian(
                ["Уже по-русски", "English Headline", "English Headline", "Second Headline", ""],
                transport=transport,
            )
        )
        self.assertEqual(
            out,
            ["Уже по-русски", "RU:English Headline", "RU:English Headline", "RU:Second Headline", ""],
        )
        self.assertEqual(calls, [("clients5.google.com", ["English Headline", "Second Headline"])])

        # 2. Automatic fallback to MyMemory on clients5 HTTP 429 with en|ru vs he|ru detection.
        calls.clear()
        rl_out = asyncio.run(
            translate_texts_to_russian(
                ["RATE_LIMIT English", "RATE_LIMIT הפועל באר שבע מנצחת"],
                transport=transport,
            )
        )
        self.assertEqual(
            rl_out,
            ["MM(en|ru):RATE_LIMIT English", "MM(he|ru):RATE_LIMIT הפועל באר שבע מנצחת"],
        )
        self.assertEqual(calls[0][0], "clients5.google.com")
        mm_hosts = sorted(c[0] for c in calls[1:])
        self.assertEqual(
            mm_hosts,
            ["api.mymemory.translated.net:en|ru", "api.mymemory.translated.net:he|ru"],
        )

        # 3. Safe fallback to original text when both backends fail, plus topic helper population.
        t_obj = SelectableTopic(
            topic_id="1.1",
            category="World News",
            title="FAIL headline",
            summary="Normal summary",
            articles=[DashboardArticle(id=1, title="Article title", url="https://a.com/1")],
        )
        asyncio.run(translate_topics_to_russian([t_obj], transport=transport))
        self.assertEqual(t_obj.title_ru, "FAIL headline")
        self.assertEqual(t_obj.summary_ru, "RU:Normal summary")
        self.assertEqual(t_obj.article_titles_ru["https://a.com/1"], "RU:Article title")


class TestWebSelector(unittest.TestCase):
    def test_trycloudflare_regex(self) -> None:
        sample_log = "2026-12-14T17:00:00Z INF |  https://fast-apple-banana-42.trycloudflare.com  |"
        m = TRYCLOUDFLARE_URL_RE.search(sample_log)
        self.assertIsNotNone(m)
        self.assertEqual(m.group(0), "https://fast-apple-banana-42.trycloudflare.com")

    def test_ephemeral_server_get_and_one_shot_submit(self) -> None:
        topics = [
            SelectableTopic(
                topic_id="1.1",
                category="World News",
                title="Curated Story",
                title_ru="Главная мировая новость",
                summary_ru="Краткое описание",
                articles=[DashboardArticle(id=1, title="Art 1", url="https://a.com/1")],
                from_clipboard=True,
            ),
            SelectableTopic(
                topic_id="4.1",
                category="Technology",
                title="Extra Tech",
                title_ru="Новость технологий",
                articles=[DashboardArticle(id=2, title="Art 2", url="https://b.com/2")],
                from_clipboard=False,
            ),
        ]

        async def _run() -> None:
            server = TopicSelectionServer(topics, host="127.0.0.1", port=0, token="tok123")
            done = asyncio.Event()
            server.bind_async_event(asyncio.get_running_loop(), done)
            server.start()
            try:
                base = f"http://127.0.0.1:{server.port}"
                async with httpx.AsyncClient() as client:
                    bad = await client.get(f"{base}/pick/wrong")
                    self.assertEqual(bad.status_code, 404)

                    health = await client.get(f"{base}/health")
                    self.assertEqual(health.status_code, 200)

                    page = await client.get(f"{base}/pick/tok123")
                    self.assertEqual(page.status_code, 200)
                    self.assertIn("Выбор новостей для подкаста", page.text)
                    self.assertIn("Главная мировая новость", page.text)
                    self.assertIn("⭐ Из дайджеста", page.text)
                    self.assertIn('value="1.1"', page.text)

                    # Valid submit
                    sub = await client.post(
                        f"{base}/pick/tok123/submit",
                        json={"selected_ids": ["1.1", "4.1", "9.9"]},
                    )
                    self.assertEqual(sub.status_code, 200)
                    self.assertEqual(sub.json()["selected_count"], 2)
                    await asyncio.wait_for(done.wait(), timeout=2.0)
                    self.assertEqual(server.selected_ids, ["1.1", "4.1"])

                    # Duplicate submit rejected & reload shows confirmation
                    dup = await client.post(
                        f"{base}/pick/tok123/submit",
                        json={"selected_ids": ["1.1"]},
                    )
                    self.assertEqual(dup.status_code, 409)
                    reopened = await client.get(f"{base}/pick/tok123")
                    self.assertEqual(reopened.status_code, 200)
                    self.assertIn("Выбор уже отправлен", reopened.text)
            finally:
                server.stop()

        asyncio.run(_run())

    def test_run_web_topic_selection_waits_before_sending_public_link(self) -> None:
        topics = [
            SelectableTopic(
                topic_id="1.1",
                category="World News",
                title="Curated Story",
                title_ru="Главная мировая новость",
                articles=[DashboardArticle(id=1, title="Art 1", url="https://a.com/1")],
                from_clipboard=True,
            )
        ]
        cfg = NotificationConfig(
            provider="waha",
            base_url="http://127.0.0.1:3000",
            api_key="testkey",
            session="default",
            recipient="15551112233",
            test_recipient="15559998877",
            message="Generating news",
            select_message="Select today's news topics:\n{url}",
            enabled=True,
        )

        class _FakePublicTunnel:
            def __init__(self, *, local_port: int, mode: str = "auto", startup_timeout: float = 90.0) -> None:
                self.local_port = local_port

            async def __aenter__(self) -> str:
                return "https://demo-test.trycloudflare.com"

            async def __aexit__(self, exc_type, exc, tb) -> None:
                return None

        async def _submit_via_local(url: str) -> None:
            path_part = "/" + url.split("://", 1)[1].split("/", 1)[1]
            # Extract token from /pick/<token> and submit via localhost TopicSelectionServer
            token = path_part.rsplit("/", 1)[-1]
            async with httpx.AsyncClient() as client:
                # Find active server port by matching the patched CloudFlare tunnel's local_port
                resp = await client.post(
                    f"http://127.0.0.1:{active_ports[-1]}/pick/{token}/submit",
                    json={"selected_ids": ["1.1"]},
                )
                assert resp.status_code == 200

        active_ports: list[int] = []
        sent_delays: list[float] = []
        sent_urls: list[str] = []

        class _TrackingPublicTunnel(_FakePublicTunnel):
            async def __aenter__(self) -> str:
                active_ports.append(self.local_port)
                return await super().__aenter__()

        async def _case_public_delay() -> None:
            loop = asyncio.get_running_loop()
            start = loop.time()

            async def _fake_send(config, *, target_recipient=None, message_override=None, title="", url=""):
                sent_delays.append(loop.time() - start)
                sent_urls.append(url)
                asyncio.create_task(_submit_via_local(url))
                return True, f"mock -> {target_recipient}"

            with patch("web_selector.CloudflareTunnel", _TrackingPublicTunnel):
                with patch("web_selector.send_whatsapp_notification", side_effect=_fake_send):
                    chosen = await run_web_topic_selection(
                        topics,
                        notify_config=cfg,
                        target_recipient=cfg.recipient,
                        tunnel_mode="auto",
                        port=0,
                        timeout_minutes=1.0,
                        link_delay_seconds=0.15,
                    )
            self.assertIsNotNone(chosen)
            self.assertEqual([t.topic_id for t in chosen], ["1.1"])
            self.assertEqual(len(sent_delays), 1)
            self.assertGreaterEqual(sent_delays[0], 0.12)
            self.assertTrue(sent_urls[0].startswith("https://demo-test.trycloudflare.com/pick/"))

        asyncio.run(_case_public_delay())

        # Localhost (`tunnel_mode="none"`) skips the propagation delay immediately.
        sent_delays.clear()
        sent_urls.clear()

        async def _case_localhost_no_delay() -> None:
            loop = asyncio.get_running_loop()
            start = loop.time()

            async def _fake_send(config, *, target_recipient=None, message_override=None, title="", url=""):
                sent_delays.append(loop.time() - start)
                sent_urls.append(url)
                async with httpx.AsyncClient() as client:
                    await client.post(f"{url}/submit", json={"selected_ids": ["1.1"]})
                return True, f"mock -> {target_recipient}"

            with patch("web_selector.send_whatsapp_notification", side_effect=_fake_send):
                chosen = await run_web_topic_selection(
                    topics,
                    notify_config=cfg,
                    target_recipient=cfg.test_recipient,
                    tunnel_mode="none",
                    port=0,
                    timeout_minutes=1.0,
                    link_delay_seconds=60.0,
                )
            self.assertIsNotNone(chosen)
            self.assertEqual(len(sent_delays), 1)
            self.assertLess(sent_delays[0], 1.0)
            self.assertTrue(sent_urls[0].startswith("http://127.0.0.1:"))

        asyncio.run(_case_localhost_no_delay())


class TestAudioWaitAndCompletionNotify(unittest.TestCase):
    def test_default_notify_message_and_completion_gated_whatsapp(self) -> None:
        self.assertEqual(DEFAULT_NOTIFY_MESSAGE, "Your news podcast is ready!")

        parsed = parse_digest("Story headline: Body text.\nhttps://example.com/a\n")
        routing = RoutingResult(direct_urls=["https://example.com/a"])
        cfg = NotificationConfig(
            enabled=True,
            provider="waha",
            base_url="http://127.0.0.1:3000",
            recipient="15551112233",
            test_recipient="15559998877",
        )

        def _make_fake_client(events: list[str], *, fail_audio: bool):
            from notebooklm import Source

            ready_src = Source(id="src1", title="Story A", url="https://example.com/a", created_at=None, status=2)
            fake_nb = type("NB", (), {"id": "nb-123"})()
            start_status = type("GenStatus", (), {"task_id": "task-1", "status": "in_progress"})()
            end_status = type(
                "FinalStatus",
                (),
                {
                    "task_id": "task-1",
                    "status": "failed" if fail_audio else "completed",
                    "is_failed": fail_audio,
                    "error": "audio error" if fail_audio else None,
                },
            )()

            class _FakeNotebooks:
                async def create(self, title: str):
                    return fake_nb

            class _FakeSources:
                async def add_urls_async(self, nb_id: str, urls: list[str]):
                    return [ready_src]

                async def wait_all_until_ready(self, nb_id: str, ids: list[str], timeout: float = 180.0):
                    return [ready_src]

            class _FakeSettings:
                async def get_output_language(self):
                    return "ru"

            class _FakeArtifacts:
                async def generate_audio(self, nb_id: str, **kwargs):
                    events.append("generate_audio")
                    return start_status

                async def wait_for_completion(self, nb_id: str, task_id: str, timeout: float = 1200.0, on_status_change=None):
                    events.append("wait_for_completion")
                    if on_status_change is not None:
                        on_status_change(end_status)
                    return end_status

            class _FakeClient:
                notebooks = _FakeNotebooks()
                sources = _FakeSources()
                settings = _FakeSettings()
                artifacts = _FakeArtifacts()

                async def __aenter__(self):
                    return self

                async def __aexit__(self, exc_type, exc, tb):
                    return None

            return _FakeClient()

        with tempfile.TemporaryDirectory() as tmp:
            store = DomainRuleStore.load(Path(tmp) / "domain_rules.json")
            events: list[str] = []
            sent_texts: list[str] = []

            async def _fake_send(config, *, target_recipient=None, message_override=None, title="", url=""):
                events.append("send_whatsapp_notification")
                sent_texts.append(message_override if message_override is not None else config.message)
                return True, "Sent OK"

            # Case 1: Audio completes -> wait_for_completion precedes send_whatsapp_notification.
            with patch(
                "notebooklm.NotebookLMClient.from_storage",
                return_value=_make_fake_client(events, fail_audio=False),
            ):
                with patch("digest_to_podcast.send_whatsapp_notification", side_effect=_fake_send):
                    asyncio.run(
                        run_notebooklm(
                            parsed,
                            routing=routing,
                            rule_store=store,
                            reclassify_threshold=1,
                            downloader=None,
                            classifier=None,
                            run_classification=False,
                            dl_enabled=False,
                            title="Test NB",
                            notebook_id=None,
                            profile=None,
                            audio_format_name="deep-dive",
                            audio_length_name="default",
                            language=None,
                            wait_for_audio=True,
                            download=False,
                            output_path=None,
                            source_timeout=30.0,
                            audio_timeout=60.0,
                            notify_config=cfg,
                            notify_recipient=cfg.recipient,
                            notify_message=None,
                            auto_login=False,
                        )
                    )
            self.assertEqual(events, ["generate_audio", "wait_for_completion", "send_whatsapp_notification"])
            self.assertEqual(sent_texts, ["Your news podcast is ready!"])

            # Case 2: Audio fails -> send_whatsapp_notification is never called.
            events.clear()
            sent_texts.clear()
            with patch(
                "notebooklm.NotebookLMClient.from_storage",
                return_value=_make_fake_client(events, fail_audio=True),
            ):
                with patch("digest_to_podcast.send_whatsapp_notification", side_effect=_fake_send):
                    with self.assertRaises(SystemExit) as cm:
                        asyncio.run(
                            run_notebooklm(
                                parsed,
                                routing=routing,
                                rule_store=store,
                                reclassify_threshold=1,
                                downloader=None,
                                classifier=None,
                                run_classification=False,
                                dl_enabled=False,
                                title="Test NB",
                                notebook_id=None,
                                profile=None,
                                audio_format_name="deep-dive",
                                audio_length_name="default",
                                language=None,
                                wait_for_audio=True,
                                download=False,
                                output_path=None,
                                source_timeout=30.0,
                                audio_timeout=60.0,
                                notify_config=cfg,
                                notify_recipient=cfg.recipient,
                                notify_message=None,
                                auto_login=False,
                            )
                        )
            self.assertEqual(cm.exception.code, 1)
            self.assertEqual(events, ["generate_audio", "wait_for_completion"])
            self.assertEqual(sent_texts, [])


class TestLocalDashboardServer(unittest.TestCase):
    def test_dashboard_streams_logs_saves_file_and_auto_shuts_down(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp) / "logs"
            child_code = (
                "import json, pathlib, sys; "
                "p = pathlib.Path(sys.argv[1]); "
                "p.write_text(json.dumps({'stage': 'completed', 'stage_label': 'Completed', "
                "'notebook_title': 'Demo Digest', 'notebook_url': 'https://notebooklm.google.com/notebook/nb1', "
                "'topics': [{'topic_id': '1.1', 'category': 'World News', 'title': 'Demo Topic', "
                "'title_ru': 'Демо тема', 'from_clipboard': True, 'article_count': 2}], "
                "'chosen_topic_ids': ['1.1']}), encoding='utf-8'); "
                "print('Line 1: started'); print('Line 2: finished')"
            )
            shutdown_event = threading.Event()
            manager = RunManager(
                script_args=[],
                logs_dir=logs_dir,
                command_override=[sys.executable, "-u", "-c", child_code, "{status_file}"],
                shutdown_delay=0.25,
                error_shutdown_delay=0.25,
                auto_shutdown=True,
                on_shutdown_request=shutdown_event.set,
            )
            server = LocalDashboardServer(manager, host="127.0.0.1", port=0, on_shutdown=shutdown_event.set)
            server.start()
            try:
                manager.start()

                async def _probe() -> None:
                    async with httpx.AsyncClient() as client:
                        html_resp = await client.get(server.url)
                        self.assertEqual(html_resp.status_code, 200)
                        self.assertIn("Run &amp; Topics", html_resp.text)
                        self.assertIn("Console Logs", html_resp.text)

                        # Poll briefly until child process completes
                        st_data = {}
                        for _ in range(40):
                            st_resp = await client.get(f"{server.url}api/status")
                            self.assertEqual(st_resp.status_code, 200)
                            st_data = st_resp.json()
                            if st_data.get("lifecycle") == "completed":
                                break
                            await asyncio.sleep(0.05)

                        self.assertEqual(st_data["lifecycle"], "completed")
                        self.assertEqual(st_data["notebook_title"], "Demo Digest")
                        self.assertEqual(st_data["topics"][0]["title_ru"], "Демо тема")
                        self.assertEqual(st_data["chosen_topic_ids"], ["1.1"])

                        lg1 = (await client.get(f"{server.url}api/logs?since=0")).json()
                        lines = [e["line"] for e in lg1["entries"]]
                        self.assertIn("Line 1: started", lines)
                        self.assertIn("Line 2: finished", lines)

                        lg2 = (await client.get(f"{server.url}api/logs?since={lg1['next_seq']}")).json()
                        self.assertEqual(lg2["entries"], [])

                asyncio.run(_probe())
                self.assertTrue(shutdown_event.wait(timeout=3.0))

                saved_logs = list(logs_dir.glob("run_*.log"))
                self.assertEqual(len(saved_logs), 1)
                saved_text = saved_logs[0].read_text(encoding="utf-8")
                self.assertIn("Line 1: started", saved_text)
                self.assertIn("Line 2: finished", saved_text)
                self.assertIn("exit_code=0", saved_text)
            finally:
                server.stop()
                manager.cleanup()

    def test_keep_open_cancels_auto_shutdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp) / "logs"
            shutdown_event = threading.Event()
            manager = RunManager(
                script_args=[],
                logs_dir=logs_dir,
                command_override=[sys.executable, "-c", "print('quick ok')"],
                shutdown_delay=3.0,
                auto_shutdown=True,
                on_shutdown_request=shutdown_event.set,
            )
            server = LocalDashboardServer(manager, host="127.0.0.1", port=0, on_shutdown=shutdown_event.set)
            server.start()
            try:
                manager.start()

                async def _probe() -> None:
                    async with httpx.AsyncClient() as client:
                        # Wait until run completes and countdown banner is active, then click Keep Open.
                        for _ in range(80):
                            st = (await client.get(f"{server.url}api/status")).json()
                            if st.get("lifecycle") == "completed":
                                break
                            await asyncio.sleep(0.05)
                        self.assertEqual(st.get("lifecycle"), "completed")
                        ko = await client.post(f"{server.url}api/keep-open")
                        self.assertEqual(ko.status_code, 200)

                asyncio.run(_probe())
                self.assertFalse(shutdown_event.wait(timeout=3.3))
                self.assertTrue(manager.get_status()["auto_shutdown_cancelled"])
            finally:
                server.stop()
                manager.cleanup()


class TestUserProfilesAndWindowsNotifier(unittest.TestCase):
    def test_profile_presets_and_isolation(self) -> None:
        local = get_user_profile("local")
        remote = get_user_profile("remote")

        self.assertEqual(local.notebooklm_profile, "default")
        self.assertIsNotNone(local.gnews_profile_dir)
        self.assertFalse(local.translate)
        self.assertEqual(local.selector_lang, "en")
        self.assertEqual(local.tunnel_mode, "none")
        self.assertTrue(local.auto_open_selector)
        self.assertEqual(local.notify_mode, "windows")
        self.assertEqual(local.audio_length, "auto")
        self.assertEqual(local.audio_language, "english")

        self.assertEqual(remote.notebooklm_profile, "remote")
        self.assertIsNotNone(remote.gnews_profile_dir)
        self.assertNotEqual(remote.gnews_cache_file, local.gnews_cache_file)
        self.assertNotEqual(remote.snapshot_file, local.snapshot_file)
        self.assertNotEqual(remote.checkpoints_dir, local.checkpoints_dir)
        self.assertFalse(remote.translate)
        self.assertEqual(remote.selector_lang, "en")
        self.assertEqual(remote.tunnel_mode, "auto")
        self.assertFalse(remote.auto_open_selector)
        self.assertEqual(remote.notify_mode, "whatsapp")
        self.assertEqual(remote.audio_length, "default")
        self.assertIsNone(remote.audio_language)

        with self.assertRaises(ValueError):
            get_user_profile("unknown")

    def test_english_selector_rendering_and_windows_toast_runner(self) -> None:
        now = dt.datetime(2026, 12, 17, 13, 0, tzinfo=dt.timezone.utc)
        topic = SelectableTopic(
            topic_id="1.1",
            category="US & Politics",
            title="Senate Passes Budget",
            title_ru="Сенат принял бюджет",
            summary="Lawmakers approved the annual budget.",
            summary_ru="Законодатели утвердили бюджет.",
            articles=[
                DashboardArticle(
                    id=1,
                    title="Budget vote passes",
                    url="https://apnews.com/budget",
                    published_at=now - dt.timedelta(hours=2),
                )
            ],
            from_clipboard=True,
            last_updated=now - dt.timedelta(hours=2),
        )

        en_html = render_selector_html([topic], token="tok", now_utc=now, ui_lang="en")
        self.assertIn("Select News for Podcast", en_html)
        self.assertIn("Senate Passes Budget", en_html)
        self.assertIn("⭐ From Digest", en_html)
        self.assertIn("2 hr ago", en_html)
        self.assertIn("Create Podcast →", en_html)
        self.assertIn("Windows notification", en_html)
        self.assertNotIn("Сенат принял бюджет", en_html)

        done_en = render_already_submitted_html(selected_count=1, ui_lang="en", notify_via_whatsapp=False)
        self.assertIn("Selection already submitted", done_en)
        self.assertIn("Windows notification", done_en)

        captured_env: dict[str, str] = {}

        def _fake_runner(cmd, **kwargs):
            captured_env.update(kwargs["env"])
            return type("P", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        ok, msg = send_windows_notification_sync(
            "Podcast Ready",
            "Digest Dec 17 is ready.",
            runner=_fake_runner,
        )
        self.assertTrue(ok)
        self.assertIn("Podcast Ready", msg)
        self.assertEqual(captured_env["NLM_TOAST_TITLE"], "Podcast Ready")
        self.assertEqual(captured_env["NLM_TOAST_BODY"], "Digest Dec 17 is ready.")

        def _failing_runner(cmd, **kwargs):
            return type("P", (), {"returncode": 1, "stdout": "", "stderr": "WinRT unavailable"})()

        ok2, err2 = asyncio.run(send_windows_notification("T", "B", runner=_failing_runner))
        self.assertFalse(ok2)
        self.assertIn("WinRT unavailable", err2)


class TestGroupedTopicsCrossProfileReuse(unittest.TestCase):
    def test_profile_cache_settings_one_way(self) -> None:
        local = get_user_profile("local")
        remote = get_user_profile("remote")

        self.assertIsNotNone(local.grouped_cache_save_path)
        self.assertIsNone(local.grouped_cache_reuse_path)
        self.assertEqual(local.grouped_cache_max_age_hours, 0.0)

        self.assertIsNone(remote.grouped_cache_save_path)
        self.assertEqual(remote.grouped_cache_reuse_path, local.grouped_cache_save_path)
        self.assertEqual(remote.grouped_cache_max_age_hours, DEFAULT_GROUPED_REUSE_HOURS)
        self.assertEqual(remote.grouped_cache_max_age_hours, 20.0)

    def test_save_and_load_fresh_grouped_topics_cache_boundaries(self) -> None:
        now = dt.datetime(2026, 12, 17, 15, 0, tzinfo=dt.timezone.utc)
        topic = SelectableTopic(
            topic_id="1.1",
            category="World News",
            title="Energy Accord Signed",
            summary="nations signed a grid storage agreement",
            articles=[
                DashboardArticle(
                    id=1,
                    title="Energy Accord Signed",
                    url="https://bbc.com/energy-accord",
                    published_at=now - dt.timedelta(hours=1),
                )
            ],
            from_clipboard=True,
            clipboard_text="Energy Accord Signed: details\nhttps://bbc.com/energy-accord",
            last_updated=now - dt.timedelta(hours=1),
        )

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "grouped_topics_shared.json"

            missing_entry, missing_reason = load_fresh_grouped_topics_cache(
                cache_path, max_age_hours=20.0, now_utc=now
            )
            self.assertIsNone(missing_entry)
            self.assertEqual(missing_reason, "missing")

            with self.assertRaises(ValueError):
                save_grouped_topics_cache(cache_path, source_profile="local", selectable_topics=[])

            save_grouped_topics_cache(
                cache_path,
                source_profile="local",
                selectable_topics=[topic],
                source_label="clipboard",
                notebook_title="News Digest - Dec 17",
                pre_resolved=[("https://jewishrhody.com/x", "https://bbc.com/y")],
                pre_dropped=[("https://nytimes.com/z", "rule BLOCK")],
                gnews_note="fresh scrape",
                dashboard_count=12,
                saved_at=now - dt.timedelta(hours=5),
            )

            hit_5h, reason_5h = load_fresh_grouped_topics_cache(
                cache_path, max_age_hours=20.0, now_utc=now
            )
            self.assertIsNotNone(hit_5h)
            assert hit_5h is not None
            self.assertIn("5.0h old", reason_5h)
            self.assertAlmostEqual(hit_5h["age_hours"], 5.0, places=2)
            self.assertEqual(hit_5h["notebook_title"], "News Digest - Dec 17")
            self.assertEqual(hit_5h["pre_resolved"], [("https://jewishrhody.com/x", "https://bbc.com/y")])
            self.assertEqual(hit_5h["pre_dropped"], [("https://nytimes.com/z", "rule BLOCK")])
            self.assertEqual(len(hit_5h["selectable_topics"]), 1)
            self.assertEqual(hit_5h["selectable_topics"][0].title, "Energy Accord Signed")

            hit_boundary, _ = load_fresh_grouped_topics_cache(
                cache_path,
                max_age_hours=20.0,
                now_utc=(now - dt.timedelta(hours=5)) + dt.timedelta(hours=19, minutes=59),
            )
            self.assertIsNotNone(hit_boundary)

            miss_expired, expired_reason = load_fresh_grouped_topics_cache(
                cache_path,
                max_age_hours=20.0,
                now_utc=(now - dt.timedelta(hours=5)) + dt.timedelta(hours=20, minutes=1),
            )
            self.assertIsNone(miss_expired)
            self.assertIn("expired", expired_reason)

            miss_disabled, disabled_reason = load_fresh_grouped_topics_cache(
                cache_path, max_age_hours=0.0, now_utc=now
            )
            self.assertIsNone(miss_disabled)
            self.assertEqual(disabled_reason, "disabled")

            cache_path.write_text("{corrupt json", encoding="utf-8")
            miss_corrupt, corrupt_reason = load_fresh_grouped_topics_cache(
                cache_path, max_age_hours=20.0, now_utc=now
            )
            self.assertIsNone(miss_corrupt)
            self.assertIn("unreadable", corrupt_reason)

    def test_main_cross_profile_reuse_fresh_flag_and_one_way_guards(self) -> None:
        now = dt.datetime.now(dt.timezone.utc)
        sample_url = "https://apnews.com/budget-deal"
        sample_topic = SelectableTopic(
            topic_id="1.1",
            category="US & Politics",
            title="Shared Topic Title",
            summary="Shared Topic Summary",
            articles=[
                DashboardArticle(
                    id=1,
                    title="Budget deal headline",
                    url=sample_url,
                    published_at=now - dt.timedelta(hours=1),
                )
            ],
            from_clipboard=True,
            clipboard_text=f"Shared Topic Title: details\n{sample_url}",
            last_updated=now - dt.timedelta(hours=1),
        )
        clipboard_digest = (
            "Here's your curated news headlines digest for Thursday, December 17, 2026:\n\n"
            "### US & Politics\n\n"
            f"Shared Topic Title: details\n{sample_url}\n"
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            shared_cache = tmp_dir / "grouped_topics_shared.json"
            rules_path = tmp_dir / "domain_rules.json"
            rules_path.write_text(
                json.dumps({"domains": {"apnews.com": {"state": "PASS"}}}),
                encoding="utf-8",
            )
            primary_test = replace(
                USER_PROFILES["local"],
                translate=True,
                gnews_cache_file=tmp_dir / "gnews_primary.json",
                snapshot_file=tmp_dir / "last_run_primary.json",
                checkpoints_dir=tmp_dir / "checkpoints_primary",
                grouped_cache_save_path=shared_cache,
                grouped_cache_reuse_path=None,
                grouped_cache_max_age_hours=0.0,
            )
            consumer_test = replace(
                USER_PROFILES["remote"],
                gnews_cache_file=tmp_dir / "gnews_consumer.json",
                snapshot_file=tmp_dir / "last_run_consumer.json",
                checkpoints_dir=tmp_dir / "checkpoints_consumer",
                grouped_cache_save_path=None,
                grouped_cache_reuse_path=shared_cache,
                grouped_cache_max_age_hours=20.0,
            )

            def _fake_translate(topics, *args, **kwargs):
                for t in topics:
                    t.title_ru = "Переведённый заголовок"
                    t.summary_ru = "Описание"
                return topics

            # 1) Live primary run writes English topics to shared_cache before translation.
            with (
                patch.dict(USER_PROFILES, {"local": primary_test, "remote": consumer_test}),
                patch("digest_to_podcast.pyperclip.paste", return_value=clipboard_digest),
                patch(
                    "digest_to_podcast.scrape_google_news_dashboard",
                    new=AsyncMock(return_value=[sample_topic.articles[0]]),
                ) as mock_scrape,
                patch(
                    "digest_to_podcast.build_selectable_topics",
                    return_value=[sample_topic],
                ) as mock_group,
                patch(
                    "digest_to_podcast.translate_topics_to_russian",
                    new=AsyncMock(side_effect=_fake_translate),
                ),
                patch(
                    "digest_to_podcast.run_web_topic_selection",
                    new=AsyncMock(return_value=[]),
                ),
            ):
                rc = digest_to_podcast.main(
                    [
                        "--user-profile",
                        "local",
                        "--no-notify",
                        "--rules-file",
                        str(rules_path),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(shared_cache.exists())
            mock_scrape.assert_awaited_once()
            mock_group.assert_called_once()
            cached_payload = json.loads(shared_cache.read_text(encoding="utf-8"))
            self.assertEqual(cached_payload["selectable_topics"][0]["title"], "Shared Topic Title")
            self.assertEqual(cached_payload["selectable_topics"][0]["title_ru"], "")

            # 2) Consumer run within 20h reuses shared cache even with different clipboard text (0 Gemini tokens).
            consumer_seen_topics: list[SelectableTopic] = []

            async def _capture_consumer_select(topics, **kwargs):
                consumer_seen_topics.extend(topics)
                return [topics[0]]

            with (
                patch.dict(USER_PROFILES, {"local": primary_test, "remote": consumer_test}),
                patch("digest_to_podcast.pyperclip.paste", return_value="COMPLETELY DIFFERENT DIGEST") as mock_clip,
                patch("digest_to_podcast.scrape_google_news_dashboard", new=AsyncMock()) as mock_consumer_scrape,
                patch("digest_to_podcast.build_selectable_topics") as mock_consumer_group,
                patch(
                    "digest_to_podcast.run_web_topic_selection",
                    new=AsyncMock(side_effect=_capture_consumer_select),
                ),
            ):
                rc_consumer = digest_to_podcast.main(
                    [
                        "--user-profile",
                        "remote",
                        "--dry-run",
                        "--no-notify",
                        "--no-reddit",
                        "--rules-file",
                        str(rules_path),
                    ]
                )
            self.assertEqual(rc_consumer, 0)
            mock_clip.assert_not_called()
            mock_consumer_scrape.assert_not_awaited()
            mock_consumer_group.assert_not_called()
            self.assertEqual(len(consumer_seen_topics), 1)
            self.assertEqual(consumer_seen_topics[0].title, "Shared Topic Title")
            self.assertTrue((consumer_test.checkpoints_dir / "stage_1_grouped.json").exists())

            # 3) Consumer run with --fresh-topics bypasses shared cache and calls scrape + Gemini.
            fresh_topic = SelectableTopic(
                topic_id="1.1",
                category="Technology",
                title="Fresh Remote Topic",
                summary="Fresh summary",
                articles=[
                    DashboardArticle(
                        id=2,
                        title="Fresh Remote Topic",
                        url="https://apnews.com/fresh-remote",
                        published_at=now - dt.timedelta(minutes=20),
                    )
                ],
                from_clipboard=True,
                clipboard_text="Fresh Remote Topic: details\nhttps://apnews.com/fresh-remote",
                last_updated=now - dt.timedelta(minutes=20),
            )
            fresh_clip = (
                "Here's your curated news headlines digest for Thursday, December 17, 2026:\n\n"
                "### Technology\n\n"
                "Fresh Remote Topic: details\nhttps://apnews.com/fresh-remote\n"
            )
            with (
                patch.dict(USER_PROFILES, {"local": primary_test, "remote": consumer_test}),
                patch("digest_to_podcast.pyperclip.paste", return_value=fresh_clip),
                patch(
                    "digest_to_podcast.scrape_google_news_dashboard",
                    new=AsyncMock(return_value=[fresh_topic.articles[0]]),
                ) as mock_fresh_scrape,
                patch(
                    "digest_to_podcast.build_selectable_topics",
                    return_value=[fresh_topic],
                ) as mock_fresh_group,
                patch(
                    "digest_to_podcast.run_web_topic_selection",
                    new=AsyncMock(return_value=[fresh_topic]),
                ),
            ):
                rc_fresh = digest_to_podcast.main(
                    [
                        "--user-profile",
                        "remote",
                        "--fresh-topics",
                        "--dry-run",
                        "--no-notify",
                        "--no-reddit",
                        "--rules-file",
                        str(rules_path),
                    ]
                )
            self.assertEqual(rc_fresh, 0)
            mock_fresh_scrape.assert_awaited_once()
            mock_fresh_group.assert_called_once()

            # 4) Primary never reuses cached topics (one-way only) and --file bypasses cache even for consumer.
            digest_file = tmp_dir / "custom_digest.txt"
            digest_file.write_text(fresh_clip, encoding="utf-8")
            with (
                patch.dict(USER_PROFILES, {"local": primary_test, "remote": consumer_test}),
                patch(
                    "digest_to_podcast.scrape_google_news_dashboard",
                    new=AsyncMock(return_value=[fresh_topic.articles[0]]),
                ) as mock_file_scrape,
                patch(
                    "digest_to_podcast.build_selectable_topics",
                    return_value=[fresh_topic],
                ) as mock_file_group,
                patch(
                    "digest_to_podcast.run_web_topic_selection",
                    new=AsyncMock(return_value=[fresh_topic]),
                ),
            ):
                rc_file = digest_to_podcast.main(
                    [
                        "--user-profile",
                        "remote",
                        "--file",
                        str(digest_file),
                        "--gnews-cache-minutes",
                        "0",
                        "--dry-run",
                        "--no-notify",
                        "--no-reddit",
                        "--rules-file",
                        str(rules_path),
                    ]
                )
            self.assertEqual(rc_file, 0)
            mock_file_scrape.assert_awaited_once()
            mock_file_group.assert_called_once()

            with (
                patch.dict(USER_PROFILES, {"local": primary_test, "remote": consumer_test}),
                patch("digest_to_podcast.pyperclip.paste", return_value=clipboard_digest),
                patch(
                    "digest_to_podcast.scrape_google_news_dashboard",
                    new=AsyncMock(return_value=[sample_topic.articles[0]]),
                ) as mock_primary_scrape,
                patch(
                    "digest_to_podcast.build_selectable_topics",
                    return_value=[sample_topic],
                ) as mock_primary_group,
                patch(
                    "digest_to_podcast.translate_topics_to_russian",
                    new=AsyncMock(side_effect=_fake_translate),
                ),
                patch(
                    "digest_to_podcast.run_web_topic_selection",
                    new=AsyncMock(return_value=[]),
                ),
            ):
                rc_primary_again = digest_to_podcast.main(
                    [
                        "--user-profile",
                        "local",
                        "--gnews-cache-minutes",
                        "0",
                        "--dry-run",
                        "--no-notify",
                        "--no-reddit",
                        "--rules-file",
                        str(rules_path),
                    ]
                )
            self.assertEqual(rc_primary_again, 0)
            mock_primary_scrape.assert_awaited_once()
            mock_primary_group.assert_called_once()


class TestAudioPacingAndStrictReddit(unittest.TestCase):
    def test_adaptive_audio_length_boundaries_and_explicit_overrides(self) -> None:
        len_ok, label_ok = resolve_adaptive_audio_length("auto", topic_count=12, reddit_topic_count=6)
        self.assertEqual(len_ok, "long")
        self.assertIn("long (auto:", label_ok)

        len_hi_topics, label_hi_topics = resolve_adaptive_audio_length(
            "auto", topic_count=13, reddit_topic_count=2
        )
        self.assertEqual(len_hi_topics, "default")
        self.assertIn("default (auto:", label_hi_topics)

        len_hi_reddit, label_hi_reddit = resolve_adaptive_audio_length(
            "auto", topic_count=10, reddit_topic_count=7
        )
        self.assertEqual(len_hi_reddit, "default")
        self.assertIn("default (auto:", label_hi_reddit)

        self.assertEqual(
            resolve_adaptive_audio_length("long", topic_count=18, reddit_topic_count=14),
            ("long", "long"),
        )
        self.assertEqual(
            resolve_adaptive_audio_length("default", topic_count=5, reddit_topic_count=1),
            ("default", "default"),
        )
        self.assertEqual(
            resolve_adaptive_audio_length("short", topic_count=5, reddit_topic_count=1),
            ("short", "short"),
        )

    def test_global_prompt_header_removes_per_topic_reddit_multiplier(self) -> None:
        raw = (
            "### World News\n\n"
            "First Story: Summary one.\n"
            "https://example.com/1\n\n"
            "Second Story: Summary two.\n"
            "https://example.com/2\n"
        )
        parsed = parse_digest(raw)
        queries = build_reddit_topic_queries(parsed)
        attached = attach_reddit_threads_to_topics(
            parsed,
            {
                queries[0].block_index: [
                    RedditThread(
                        thread_id="r1",
                        title="First story discussion",
                        subreddit="worldnews",
                        url="https://www.reddit.com/r/worldnews/comments/r1/first/",
                        num_comments=42,
                    )
                ],
                queries[1].block_index: [
                    RedditThread(
                        thread_id="r2",
                        title="Second story discussion",
                        subreddit="worldnews",
                        url="https://www.reddit.com/r/worldnews/comments/r2/second/",
                        num_comments=25,
                    )
                ],
            },
        )
        accepted = ["https://example.com/1", "https://example.com/2"]
        reddit_ids = ["r1", "r2"]

        filtered_body, dropped = filter_digest_by_accepted_urls(
            attached, accepted, accepted_reddit_ids=reddit_ids
        )
        self.assertEqual(dropped, [])
        self.assertNotIn("Include a segment covering", filtered_body)
        self.assertIn('Reddit discussions attached: r/worldnews: "First story discussion" (42 comments).', filtered_body)

        t_cnt, r_cnt = count_kept_topics_and_reddit(
            attached, accepted, accepted_reddit_ids=reddit_ids
        )
        self.assertEqual((t_cnt, r_cnt), (2, 2))

        prompt_with_reddit = build_audio_overview_prompt(
            filtered_body,
            topic_count=t_cnt,
            reddit_topic_count=r_cnt,
            resolved_length="default",
        )
        self.assertIn("without skipping any", prompt_with_reddit)
        self.assertEqual(prompt_with_reddit.count("20-40 seconds"), 1)
        self.assertIn("Topics to cover:", prompt_with_reddit)

        prompt_no_reddit = build_audio_overview_prompt(
            filtered_body,
            topic_count=2,
            reddit_topic_count=0,
            resolved_length="long",
        )
        self.assertNotIn("20-40 seconds", prompt_no_reddit)
        self.assertNotIn("Reddit discussions", prompt_no_reddit.split("Topics to cover:")[0])

    def test_strict_reddit_shortlist_and_ollama_same_event_verification(self) -> None:
        now = dt.datetime(2026, 12, 18, 12, 0, tzinfo=dt.timezone.utc)
        pool = [
            # Real false positives from multi-topic daily runs:
            RedditThread(
                thread_id="fp_cuba",
                title="High-level military planning is underway for a potential US operation in Cuba, sources say",
                subreddit="worldnews",
                url="https://www.reddit.com/r/worldnews/comments/fp_cuba/cuba/",
                num_comments=2974,
                created_utc=now - dt.timedelta(hours=3),
            ),
            RedditThread(
                thread_id="fp_compounds",
                title="Anthropic employees using newfound wealth to build sprawling doomsday compounds",
                subreddit="technology",
                url="https://www.reddit.com/r/technology/comments/fp_compounds/anthropic/",
                num_comments=2221,
                created_utc=now - dt.timedelta(hours=4),
            ),
            RedditThread(
                thread_id="fp_china_5t",
                title="China spent as much as $5 trillion in recent years to give its companies a competitive edge amid a global industrial policy 'arms race,' study says",
                subreddit="Economics",
                url="https://www.reddit.com/r/Economics/comments/fp_china_5t/china/",
                num_comments=192,
                created_utc=now - dt.timedelta(hours=5),
            ),
            RedditThread(
                thread_id="fp_regional_commentary",
                title="What's really happening in the region, according to a commentator",
                subreddit="worldnews",
                url="https://www.reddit.com/r/worldnews/comments/fp_regional/story/",
                num_comments=18,
                created_utc=now - dt.timedelta(hours=5),
            ),
            RedditThread(
                thread_id="fp_nvidia_drop",
                title="Dow tumbles nearly 800 points and wipes out 2026 gains as Nvidia shares drop",
                subreddit="Economics",
                url="https://www.reddit.com/r/Economics/comments/fp_nvidia_drop/dow/",
                num_comments=274,
                created_utc=now - dt.timedelta(hours=10),
            ),
            # Real true positives:
            RedditThread(
                thread_id="tp_oversight",
                title="House of Representatives Passes Bipartisan Infrastructure Oversight Act | Live Megathread",
                subreddit="politics",
                url="https://www.reddit.com/r/politics/comments/tp_oversight/act/",
                num_comments=4984,
                created_utc=now - dt.timedelta(hours=2),
            ),
            RedditThread(
                thread_id="tp_battery_accord",
                title="Global energy ministers sign utility-scale battery storage accord in Geneva",
                subreddit="worldnews",
                url="https://www.reddit.com/r/worldnews/comments/tp_battery_accord/accord/",
                num_comments=87,
                created_utc=now - dt.timedelta(hours=2),
            ),
            RedditThread(
                thread_id="tp_robotics",
                title="Consortium releases open-source robotics manipulation benchmark suite",
                subreddit="technology",
                url="https://www.reddit.com/r/technology/comments/tp_robotics/bench/",
                num_comments=43,
                created_utc=now - dt.timedelta(hours=3),
            ),
            RedditThread(
                thread_id="tp_hearing",
                title="Commerce Nominee Faces Tough Questions During Senate Confirmation Hearing",
                subreddit="politics",
                url="https://www.reddit.com/r/politics/comments/tp_hearing/hearing/",
                num_comments=16,
                created_utc=now - dt.timedelta(hours=4),
            ),
        ]

        q_coalition = RedditTopicQuery(
            block_index=0,
            label="Parliament Coalition Maneuvers",
            text="Parliament Coalition Maneuvers and Budget Criticism: Party leaders trade criticism over budget negotiations.",
            categories=("World News",),
        )
        self.assertNotIn("fp_cuba", [t.thread_id for t in shortlist_threads_for_topic(q_coalition, pool)])

        q_jpmorgan = RedditTopicQuery(
            block_index=1,
            label="JPMorgan Deploys AI Agents for Wealth Management",
            text="JPMorgan Deploys AI Agents for Wealth Management: JPMorgan Chase is equipping its private banking advisors with dedicated artificial intelligence tools.",
            categories=("Technology",),
        )
        self.assertNotIn("fp_compounds", [t.thread_id for t in shortlist_threads_for_topic(q_jpmorgan, pool)])

        q_protest = RedditTopicQuery(
            block_index=2,
            label="Anti-Government Protests Block Downtown Highway",
            text="Anti-Government Protests Block Downtown Highway: Demonstrators gathered outside city hall after a journalist was reportedly pushed.",
            categories=("World News",),
        )
        self.assertNotIn("fp_regional_commentary", [t.thread_id for t in shortlist_threads_for_topic(q_protest, pool)])

        q_nvidia_rally = RedditTopicQuery(
            block_index=3,
            label="Wall Street Rallies as Nvidia Surges Nearly 12%",
            text="Wall Street Rallies as Nvidia Surges Nearly 12%: US equities jumped sharply on Thursday and Nvidia surged 11.87%.",
            categories=("Economics",),
        )
        nvidia_shortlist = shortlist_threads_for_topic(q_nvidia_rally, pool)
        self.assertNotIn("fp_china_5t", [t.thread_id for t in nvidia_shortlist])

        # Verify true positives ARE still shortlisted cleanly:
        q_oversight = RedditTopicQuery(
            block_index=4,
            label="Congress Passes Bipartisan Infrastructure Oversight Act",
            text="House and Senate passed the bipartisan Infrastructure Oversight Act to streamline transit permits.",
            categories=("US & Politics",),
        )
        self.assertEqual(shortlist_threads_for_topic(q_oversight, pool)[0].thread_id, "tp_oversight")

        q_battery = RedditTopicQuery(
            block_index=5,
            label="Global Energy Ministers Sign Utility-Scale Battery Storage Accord",
            text="Ministers signed a utility-scale battery storage accord in Geneva.",
            categories=("World News",),
        )
        self.assertIn("tp_battery_accord", [t.thread_id for t in shortlist_threads_for_topic(q_battery, pool)])

        q_robotics = RedditTopicQuery(
            block_index=6,
            label="Open-Source Robotics Benchmark Suite Released",
            text="Researchers launched a shared robotics manipulation benchmark suite.",
            categories=("Technology",),
        )
        self.assertIn("tp_robotics", [t.thread_id for t in shortlist_threads_for_topic(q_robotics, pool)])

        q_hearing = RedditTopicQuery(
            block_index=7,
            label="Commerce Nominee Testifies Before Senate Panel",
            text="The Commerce nominee faced tough questioning during the Senate confirmation hearing.",
            categories=("US & Politics",),
        )
        self.assertIn("tp_hearing", [t.thread_id for t in shortlist_threads_for_topic(q_hearing, pool)])

        # Verify new structured `matches` schema filters out `same_event=False`.
        class _FakeStrictOllama:
            def chat(self, **kwargs):
                return {
                    "message": {
                        "content": json.dumps(
                            {
                                "matches": [
                                    {
                                        "index": 0,
                                        "same_event": False,
                                        "reason": "Opposite market move (Dow tumble / Nvidia drop vs rally).",
                                    }
                                ]
                            }
                        )
                    }
                }

        picked = match_topic_threads_with_ollama(
            q_nvidia_rally,
            nvidia_shortlist,
            ollama_client=_FakeStrictOllama(),
        )
        self.assertEqual(picked, [])


class TestGoogleNewsSignInDetection(unittest.TestCase):
    def test_has_interactive_stdin_false_under_devnull_no_window(self) -> None:
        import subprocess

        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        app_dir = str(Path(__file__).resolve().parent)
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                f"import sys; sys.path.insert(0, {app_dir!r}); from google_news_enricher import has_interactive_stdin; print(has_interactive_stdin())",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            creationflags=flags,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "False")

    def test_wait_for_gnews_signin_eof_fallback_and_double_confirm(self) -> None:
        notified: list[tuple[str, str]] = []

        class _FakePage:
            def __init__(self) -> None:
                self.url = "https://accounts.google.com/signin"

            def is_closed(self) -> bool:
                return False

        class _FakeSignInBtn:
            def __init__(self, page: _FakePage) -> None:
                self._page = page
                self._calls = 0

            async def count(self) -> int:
                self._calls += 1
                if self._calls == 1:
                    return 1
                if self._calls == 2:
                    # First poll sees transition to news.google.com with button gone
                    self._page.url = "https://news.google.com/home?hl=en-US"
                    return 0
                # Confirm check still sees signed-in feed
                return 0

        async def _fake_notify(title: str, body: str) -> tuple[bool, str]:
            notified.append((title, body))
            return True, "ok"

        def _eof_input(_prompt: str) -> str:
            raise EOFError("EOF when reading a line")

        page = _FakePage()
        btn = _FakeSignInBtn(page)
        asyncio.run(
            _wait_for_gnews_signin(
                page,
                btn,
                poll_interval=0.01,
                max_polls=5,
                interactive_stdin=True,
                input_fn=_eof_input,
                notify_fn=_fake_notify,
            )
        )
        self.assertEqual(len(notified), 1)
        self.assertIn("Google News Sign-In Required", notified[0][0])
        self.assertEqual(page.url, "https://news.google.com/home?hl=en-US")

    def test_wait_for_gnews_signin_raises_when_browser_closed(self) -> None:
        class _ClosedPage:
            url = "https://accounts.google.com/signin"

            def is_closed(self) -> bool:
                return True

        class _FakeBtn:
            async def count(self) -> int:
                return 1

        async def _noop_notify(title: str, body: str) -> tuple[bool, str]:
            return True, "ok"

        with self.assertRaisesRegex(RuntimeError, "Browser window was closed"):
            asyncio.run(
                _wait_for_gnews_signin(
                    _ClosedPage(),
                    _FakeBtn(),
                    poll_interval=0.01,
                    max_polls=3,
                    interactive_stdin=False,
                    notify_fn=_noop_notify,
                )
            )


class TestPublicReleaseFeatures(unittest.TestCase):
    def test_domain_rules_seed_file_loads_cleanly(self) -> None:
        self.assertTrue(DEFAULT_SEED_FILE.exists())
        with tempfile.TemporaryDirectory() as tmp:
            rules_path = Path(tmp) / "domain_rules.json"
            store = DomainRuleStore.load(rules_path)
            self.assertGreaterEqual(len(store.domains), 35)
            self.assertEqual(store.lookup("https://www.bbc.com/news/1")[1].state, "PASS")
            self.assertEqual(store.lookup("https://edition.cnn.com/x")[1].state, "DL")
            self.assertEqual(store.lookup("https://www.nytimes.com/x")[1].state, "BLOCK")
            self.assertEqual(store.lookup("https://digg.com/story")[1].function, "resolve_digg")
            self.assertEqual(store.lookup("https://jewishrhody.com/s")[1].function, "resolve_jewishrhody")
            for dom, rule in store.domains.items():
                self.assertEqual(rule.sample_url, "", f"Seed domain {dom} should not carry sample_url")
                self.assertEqual(rule.total_successes, 0)
                self.assertEqual(rule.total_failures, 0)

    def test_load_profiles_from_json_custom_and_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "profiles.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "default_profile": "custom_reader",
                        "profiles": {
                            "custom_reader": {
                                "display_name": "Custom Reader",
                                "notebooklm_profile": "reader",
                                "gnews_url": "https://news.google.com/home?hl=en-GB&gl=GB&ceid=GB%3Aen",
                                "translate": True,
                                "selector_lang": "ru",
                                "tunnel_mode": "none",
                                "notify_mode": "none",
                                "audio_length": "short",
                                "audio_language": "english",
                                "extra_gnews_cache_paths": ["extra_gnews.json"],
                                "extra_reddit_cache_paths": ["extra_reddit.json"],
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            profs, default_name = load_profiles_from_json(cfg_path)
            self.assertEqual(default_name, "custom_reader")
            self.assertIn("custom_reader", profs)
            p = profs["custom_reader"]
            self.assertEqual(p.display_name, "Custom Reader")
            self.assertEqual(p.selector_lang, "ru")
            self.assertTrue(p.translate)
            self.assertEqual(p.notify_mode, "none")
            self.assertEqual(p.audio_length, "short")
            self.assertEqual(p.gnews_url, "https://news.google.com/home?hl=en-GB&gl=GB&ceid=GB%3Aen")
            self.assertEqual(len(p.extra_gnews_cache_paths), 1)
            self.assertEqual(p.extra_gnews_cache_paths[0].name, "extra_gnews.json")
            self.assertEqual(p.extra_reddit_cache_paths[0].name, "extra_reddit.json")

    def test_gemini_api_key_prefers_env_then_paid_then_dotenv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "# Comment\nGEMINI_API_KEY=from_dotenv_key_123\n",
                encoding="utf-8",
            )
            with patch.dict("os.environ", {}, clear=True):
                self.assertEqual(
                    get_paid_gemini_api_key(dotenv_paths=(env_file,)),
                    "from_dotenv_key_123",
                )
            with patch.dict("os.environ", {"GEMINI_API_KEY_PAID": "paid_env_456"}, clear=True):
                self.assertEqual(
                    get_paid_gemini_api_key(dotenv_paths=(env_file,)),
                    "paid_env_456",
                )
            with patch.dict(
                "os.environ",
                {"GEMINI_API_KEY": "std_env_789", "GEMINI_API_KEY_PAID": "paid_env_456"},
                clear=True,
            ):
                self.assertEqual(
                    get_paid_gemini_api_key(dotenv_paths=(env_file,)),
                    "std_env_789",
                )
            # Placeholder values are ignored cleanly
            env_placeholder = Path(tmp) / ".env.placeholder"
            env_placeholder.write_text("GEMINI_API_KEY=your_gemini_api_key_here\n", encoding="utf-8")
            with patch.dict("os.environ", {}, clear=True), patch("os.name", "posix"):
                with self.assertRaises(RuntimeError):
                    get_paid_gemini_api_key(dotenv_paths=(env_placeholder,))

    def test_custom_categories_json_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cat_path = Path(tmp) / "categories.json"
            cat_path.write_text(
                json.dumps(
                    {
                        "categories": [
                            {
                                "name": "Science",
                                "label_ru": "Наука",
                                "prompt_hint": "Space and physics news.",
                                "aliases": ["space"],
                                "subreddits": ["science", "space"],
                                "keywords": ["\\bspace\\b", "\\bnasa\\b"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            names, labels_ru, aliases, sys_prompt = load_category_definitions(cat_path)
            self.assertEqual(names, ("Science", "Other"))
            self.assertEqual(labels_ru["Science"], "Наука")
            self.assertEqual(aliases["space"], "Science")
            self.assertIn("Space and physics news.", sys_prompt)

            sub_map, patterns = load_category_subreddit_config(cat_path)
            self.assertEqual(sub_map["Science"], ("science", "space"))
            self.assertEqual(len(patterns), 1)
            self.assertTrue(patterns[0][1].search("NASA launches probe"))


if __name__ == "__main__":
    unittest.main()
