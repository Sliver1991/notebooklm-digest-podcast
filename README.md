# NotebookLM Digest to Audio Overview

Turn a curated news digest from your clipboard (and/or your **Google News** feed) into a **Google NotebookLM** notebook with an **Audio Overview (podcast)** automatically.

```mermaid
flowchart LR
    A[Clipboard Digest / File] --> C[Gemini Topic Grouping]
    B[Google News Feed] --> C
    C --> D[Interactive Web Selector]
    D --> E[Optional: Ollama Reddit Discussions]
    E --> F[4-State Domain Router & PDF Fallback]
    F --> G[NotebookLM Sources & Audio Overview]
    G --> H[Desktop Toast or WhatsApp Notification]
```

## Features

- **Works out of the box (no Docker required):** The default `local` profile opens an interactive topic selector right in your browser, sends native Windows Toast notifications when done, and uses zero external containers.
- **Unified Topic Grouping:** Combines your curated clipboard digest with scraped Google News headlines via Gemini (`gemini-3.5-flash`), merging matching articles into tightly-scoped topics.
- **Optional Bilingual Selector (English / Russian):** Zero-token translation (`clients5.google.com` + MyMemory fallback) when `--translate` / `--selector-lang ru` is enabled.
- **4-State Domain Routing & Clean PDF Fallback:** Pre-seeded with a starter list of major global outlets (`app/domain_rules.seed.json`):
  - `PASS` — Sent directly to NotebookLM as a URL.
  - `DL` — Rendered locally with Playwright Chromium using anti-infinite-scroll reader-mode guards, uploaded as a clean temporary PDF, and auto-deleted.
  - `SPECIAL` — Dispatched to a custom handler in `app/special_handlers.py` (e.g., syndication/aggregator resolution for `digg.com` and `jewishrhody.com`).
  - `BLOCK` — Dropped immediately (paywalls, CAPTCHA/bot walls).
  - Unknown domains are rendered and classified with Gemini (`GEMINI_API_KEY`) on first encounter, then saved to `app/domain_rules.json`.
- **Stage Checkpoints & Auto-Resume:** Every run persists checkpoints (`grouped`, `translated`, `selected`, `reddit_enriched`) so you can resume with `continue.bat` / `--continue`.
- **Multi-User Profiles & Shared Topic Cache:** Customize profiles, languages, Google News locales, tunnels, and cross-profile grouped-topic reuse via `app/profiles.json` without touching code.
- **Optional Ollama Reddit Enrichment:** Sweeps category subreddits in Playwright, matches exact-event discussions via local Ollama (`qwen2.5:7b`), and uploads top comments as **1 unified Markdown source**.
- **Optional Mobile WhatsApp Mode (Docker WAHA + Cloudflare Quick Tunnel):** Expose the one-shot topic selector over a temporary `trycloudflare.com` link and receive WhatsApp alerts when it's ready to pick topics and when the podcast completes.

---

## Quick Start (Out of the Box — Local Mode)

### Prerequisites
- Python **3.11+**
- A [Google Gemini API key](https://aistudio.google.com/apikey) (`GEMINI_API_KEY`)
- A Google account with access to [NotebookLM](https://notebooklm.google.com/)

### 1. Clone and install

**Windows (one-click):**
```powershell
git clone https://github.com/Sliver1991/notebooklm-digest-podcast.git
cd notebooklm-digest-podcast
.\setup.bat
```
`setup.bat` creates `app\.venv`, installs `app\requirements.txt`, installs Playwright Chromium, and creates `app\.env` and `app\notify_config.json` from their example templates.

**macOS / Linux:**
```bash
git clone https://github.com/Sliver1991/notebooklm-digest-podcast.git
cd notebooklm-digest-podcast
python3 -m venv app/.venv
./app/.venv/bin/pip install -r app/requirements.txt
./app/.venv/bin/playwright install chromium
cp app/.env.example app/.env
```

### 2. Add your Gemini API key
Edit `app/.env` and set:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
```
*(You can also set `GEMINI_API_KEY` as a standard environment variable; `GEMINI_API_KEY_PAID` is also supported as a fallback.)*

### 3. Sign in to NotebookLM (one-time)
```powershell
.\login.bat
```
*(On macOS/Linux: `./app/.venv/bin/notebooklm login`)*

A browser window will open. Sign into your Google account and wait for the NotebookLM home page to load — session cookies are saved automatically.

### 4. Run!
Copy a curated news digest to your clipboard (or test immediately with `app/sample_digest.txt`), then run:

**Windows:**
```powershell
.\main.bat                  # Interactive menu (Local, Remote, Fresh, Continue, Dry Run)
.\run_from_clipboard.bat    # Launch default profile silently with localhost dashboard
.\dry_run.bat               # Preview routing & prompt without touching NotebookLM
.\continue.bat              # Resume from the last completed checkpoint
```

**macOS / Linux (or CLI directly):**
```bash
./app/.venv/bin/python app/local_server.py
# Or test with the sample digest without calling NotebookLM:
./app/.venv/bin/python app/digest_to_podcast.py --file app/sample_digest.txt --no-web-select --no-gnews-enrich --no-reddit --no-notify --dry-run
```

The dashboard opens at `http://127.0.0.1:8765/` with **Run & Topics** and **Console Logs** tabs, saving timestamped logs to `logs/`.

---

## Multi-User Profiles (`app/profiles.json`)

Two generic built-in profiles are included out of the box:

| Profile | Selector | Tunnel | Notifications | Audio Length | Language |
| --- | --- | --- | --- | --- | --- |
| `local` *(default)* | English (local browser) | None | Windows Toast | `auto` | `english` |
| `remote` | English (mobile link) | Cloudflare (`auto`) | WhatsApp (WAHA) | `default` | account default |

To define custom profiles (separate NotebookLM accounts, custom Google News locales, Russian translation, or 20-hour cross-profile topic cache sharing), copy `app/profiles.example.json` to `app/profiles.json` (gitignored) and customize it. You can also set `"default_profile"` in `app/profiles.json`.

## Custom News Categories (`app/categories.json`)

By default, topics are organized into 6 neutral categories:
`US & Politics`, `World News`, `Technology`, `Economics`, `Science & Culture`, and `Other`.

To customize categories (names, Gemini grouping hints, aliases, Russian labels, and subreddit mappings), copy `app/categories.example.json` to `app/categories.json` (gitignored) and edit it.

---

## Optional Integrations

### Local Ollama (Reddit Discussions & Sparse-Topic Enrichment)
If you want automatic Reddit community reactions and sparse-topic Google News backfilling:
1. Install [Ollama](https://ollama.com/) and pull the default model:
   ```bash
   ollama pull qwen2.5:7b
   ```
2. Keep Ollama running locally on `http://127.0.0.1:11434`.

If Ollama is not running, the pipeline logs a warning and skips Reddit / sparse-topic enrichment cleanly without failing. Pass `--no-reddit` or `--no-gnews-enrich` to disable them explicitly.

### Remote WhatsApp Notifications (Docker WAHA + Cloudflare Quick Tunnel)
Only needed if you use `--user-profile remote` (or a custom profile with `"notify_mode": "whatsapp"`):

1. Copy `app/.env.example` → `app/.env` and set strong random values for `WAHA_API_KEY` and `WAHA_DASHBOARD_PASSWORD`.
2. Start the WAHA container (bound strictly to `127.0.0.1:3000`):
   ```bash
   docker compose -f app/docker-compose.yml up -d
   ```
3. Open `http://127.0.0.1:3000/dashboard`, sign in with your credentials from `app/.env`, start the `default` session, and link WhatsApp via QR code or phone number.
4. Copy `app/notify_config.example.json` → `app/notify_config.json` and fill in your `api_key`, `recipient`, and `test_recipient` (international digits without `+`, e.g. `15551234567`).
5. Test sending a ping to `test_recipient`:
   ```powershell
   .\app\.venv\Scripts\python.exe app\digest_to_podcast.py --test-notify
   ```
6. For public mobile links (`--tunnel auto`), install `cloudflared` or have Docker running (uses `cloudflare/cloudflared:latest` automatically).

---

## Common CLI Options

Pass any flag to `run_from_clipboard.bat` or `app/digest_to_podcast.py`:

| Option | Default | Description |
| --- | --- | --- |
| `--user-profile NAME` | `local` | Profile preset (`local`, `remote`, or any custom profile in `app/profiles.json`). |
| `--file PATH` | *(clipboard)* | Read digest text from a file instead of the clipboard. |
| `--continue` / `--resume` | Off | Resume from the last saved stage checkpoint for the active profile. |
| `--continue-from STAGE` | *(latest)* | Resume from `grouped`, `translated`, `selected`, or `reddit`. |
| `--dry-run` | Off | Preview routing, sources, and Audio Overview prompt without calling NotebookLM. |
| `--web-select` / `--no-web-select` | `--web-select` | Enable or bypass the interactive web topic selector. |
| `--selector-lang {en,ru}` | Profile default | Web selector UI language. |
| `--translate` / `--no-translate` | Profile default | Translate topic titles/summaries/headlines to Russian (0 LLM tokens). |
| `--tunnel {auto,docker,cloudflared,none}` | Profile default | Tunnel backend for exposing the topic selector publicly. |
| `--clipboard` / `--no-clipboard` | `--clipboard` | Include clipboard digest stories alongside Google News. |
| `--gnews-enrich` / `--no-gnews-enrich` | `--gnews-enrich` | Scrape Google News for unified topic grouping and sparse-topic enrichment. |
| `--gnews-url URL` | `en-US` Home | Override the Google News home URL (also derives `/foryou`). |
| `--gnews-cache-minutes M` | `60` | Reuse fresh Google News scrape cache newer than `M` minutes (`0` forces fresh scrape). |
| `--reddit` / `--no-reddit` | `--reddit` | Attach top Reddit community discussions as 1 unified NotebookLM source. |
| `--reddit-subreddits LIST` | Inferred | Comma-separated subreddit override (e.g. `worldnews,technology,Economics`). |
| `--format {deep-dive,brief,critique,debate}` | `deep-dive` | Audio Overview style. |
| `--length {auto,short,default,long}` | Profile default | Target Audio Overview length (`auto` switches from `long` to `default` above topic caps). |
| `--language LANG` | Profile default | Audio Overview language name (e.g. `english`, `russian`) or BCP-47 code. |
| `--wait` / `--no-wait` | `--wait` | Wait for Audio Overview generation to finish before exiting/notifying. |
| `--download` / `--output PATH` | Off | Download the generated `.m4a` audio file locally once finished. |
| `--classify` / `--no-classify` | `--classify` | Auto-classify unknown domains via Playwright + Gemini. |
| `--dl-fallback` / `--no-dl-fallback` | `--dl-fallback` | Render `DL` articles as clean PDFs via Playwright and upload to NotebookLM. |
| `--show-rules` | Off | Print all tracked domain rules (`PASS` / `DL` / `SPECIAL` / `BLOCK`) and exit. |
| `--set-rule DOMAIN STATE [FN]` | *(none)* | Manually set a domain rule (e.g. `--set-rule example.com DL`). |
| `--reclassify DOMAIN` | *(none)* | Remove a domain from `domain_rules.json` so it is freshly classified next run. |
| `--notify` / `--no-notify` | Profile default | Enable or disable notifications. |
| `--notify-mode {auto,whatsapp,windows,none}` | `auto` | Override notification channel. |
| `--fresh-topics` | Off | Ignore shared grouped-topics cache and scrape/group fresh. |
| `--test-notify` | Off | Send a test WhatsApp ping to `test_recipient` and exit. |

Run `python app/digest_to_podcast.py --help` for the full reference.

---

## Managing Multiple NotebookLM Accounts

```powershell
# Replace default login
.\login.bat --fresh

# Add a separate named profile (e.g. for "remote")
.\app\.venv\Scripts\notebooklm.exe profile create remote
.\app\.venv\Scripts\notebooklm.exe -p remote login
.\app\.venv\Scripts\notebooklm.exe profile list
```

---

## Project Structure

- `setup.bat` — One-click Windows installer (venv, dependencies, Chromium, config templates).
- `main.bat` — Interactive launcher menu (`Local`, `Remote`, `Fresh`, `Continue`, `Dry Run`).
- `run_from_clipboard.bat`, `dry_run.bat`, `continue.bat` — Silent Windows launchers for the default profile.
- `login.bat` — Sign into or refresh your NotebookLM browser session.
- `app/profiles.py` & `app/profiles.example.json` — Profile presets and optional JSON customization.
- `app/local_server.py` — Localhost run dashboard (`127.0.0.1:8765`) with live logs and auto-shutdown.
- `app/digest_to_podcast.py` — Main parser, URL router, checkpoint manager, and NotebookLM orchestrator.
- `app/topic_grouper.py` & `app/categories.example.json` — Gemini same-event topic grouping with optional custom categories.
- `app/translator.py` — Free zero-token Russian translator and relative-age labels.
- `app/web_selector.py` — One-shot mobile-friendly topic selector + Cloudflare Quick Tunnel manager.
- `app/google_news_enricher.py` & `app/url_resolver.py` — Google News dashboard scraper, URL decoder, and Ollama matcher.
- `app/reddit_enricher.py` — Playwright subreddit sweeper, comment extractor, and unified Markdown builder.
- `app/domain_db.py` & `app/domain_rules.seed.json` — 4-state domain routing database and sanitized starter seed.
- `app/article_downloader.py` — Playwright Chromium article downloader with anti-infinite-scroll clean PDF rendering.
- `app/domain_classifier.py` — Structured Gemini domain classifier (`GEMINI_API_KEY` / `.env` / Windows registry).
- `app/special_handlers.py` — Custom `SPECIAL` domain resolvers (`resolve_digg`, `resolve_jewishrhody`).
- `app/notifier.py` & `app/windows_notifier.py` — WAHA/GOWA WhatsApp client and native Windows Toast notifier.
- `app/docker-compose.yml`, `app/.env.example`, `app/notify_config.example.json` — Optional WAHA Docker setup.
- `app/sample_digest.txt` — Generic sample digest for testing and `--dry-run`.
- `app/test_parser.py` — Unit test suite.

---

## Development & Tests

```powershell
.\app\.venv\Scripts\python.exe -m unittest discover -s app -v
```

## License

MIT — see [LICENSE](LICENSE).
