"""Profile presets for local and remote runs, with optional overrides from `profiles.json`."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
DEFAULT_PROFILES_FILE = APP_DIR / "profiles.json"
DEFAULT_GROUPED_TOPICS_CACHE_FILE = DATA_DIR / "grouped_topics_shared.json"
DEFAULT_GROUPED_REUSE_HOURS = 20.0
DEFAULT_LONG_MAX_TOPICS = 12
DEFAULT_LONG_MAX_REDDIT_TOPICS = 6


@dataclass(frozen=True)
class UserProfile:
    """Configuration preset isolating accounts, Google News caches, checkpoints, and notifications."""

    name: str
    display_name: str
    notebooklm_profile: str
    gnews_profile_dir: Path | None
    gnews_cache_file: Path
    snapshot_file: Path
    checkpoints_dir: Path
    translate: bool
    selector_lang: Literal["ru", "en"]
    tunnel_mode: Literal["auto", "docker", "cloudflared", "none"]
    auto_open_selector: bool
    notify_mode: Literal["whatsapp", "windows", "none"]
    audio_length: Literal["short", "default", "long", "auto"]
    audio_language: str | None
    grouped_cache_save_path: Path | None = None
    grouped_cache_reuse_path: Path | None = None
    grouped_cache_max_age_hours: float = 0.0
    gnews_url: str | None = None
    extra_gnews_cache_paths: tuple[Path, ...] = ()
    extra_reddit_cache_paths: tuple[Path, ...] = ()


def _builtin_profiles() -> dict[str, UserProfile]:
    return {
        "local": UserProfile(
            name="local",
            display_name="Local",
            notebooklm_profile="default",
            gnews_profile_dir=DATA_DIR / "browser_profile" / "google_news",
            gnews_cache_file=DATA_DIR / "gnews_cache.json",
            snapshot_file=DATA_DIR / "last_run.json",
            checkpoints_dir=DATA_DIR / "checkpoints",
            translate=False,
            selector_lang="en",
            tunnel_mode="none",
            auto_open_selector=True,
            notify_mode="windows",
            audio_length="auto",
            audio_language="english",
            grouped_cache_save_path=DEFAULT_GROUPED_TOPICS_CACHE_FILE,
            grouped_cache_reuse_path=None,
            grouped_cache_max_age_hours=0.0,
        ),
        "remote": UserProfile(
            name="remote",
            display_name="Remote",
            notebooklm_profile="remote",
            gnews_profile_dir=DATA_DIR / "browser_profile" / "google_news_remote",
            gnews_cache_file=DATA_DIR / "gnews_cache_remote.json",
            snapshot_file=DATA_DIR / "last_run_remote.json",
            checkpoints_dir=DATA_DIR / "checkpoints_remote",
            translate=False,
            selector_lang="en",
            tunnel_mode="auto",
            auto_open_selector=False,
            notify_mode="whatsapp",
            audio_length="default",
            audio_language=None,
            grouped_cache_save_path=None,
            grouped_cache_reuse_path=DEFAULT_GROUPED_TOPICS_CACHE_FILE,
            grouped_cache_max_age_hours=DEFAULT_GROUPED_REUSE_HOURS,
        ),
    }


def _resolve_profile_path(raw: str | None, *, base_dir: Path = APP_DIR) -> Path | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    path = Path(text)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


def _resolve_path_tuple(raw: object, *, base_dir: Path = APP_DIR) -> tuple[Path, ...]:
    if not isinstance(raw, list):
        return ()
    out: list[Path] = []
    for item in raw:
        resolved = _resolve_profile_path(str(item) if item is not None else None, base_dir=base_dir)
        if resolved is not None:
            out.append(resolved)
    return tuple(out)


def load_profiles_from_json(
    path: Path = DEFAULT_PROFILES_FILE,
    *,
    base_profiles: dict[str, UserProfile] | None = None,
) -> tuple[dict[str, UserProfile], str]:
    """Load optional custom profiles and `default_profile` from a JSON file.

    Returns `(profiles_dict, default_profile_name)`. Missing or empty files safely
    fall back to the built-in `local` and `remote` presets.
    """
    profiles: dict[str, UserProfile] = dict(base_profiles or _builtin_profiles())
    default_name = "local" if "local" in profiles else next(iter(profiles))

    if not path.exists():
        return profiles, default_name

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid profiles config format in {path}: expected a JSON object.")

    base_dir = path.parent
    raw_profiles = raw.get("profiles")
    if isinstance(raw_profiles, dict):
        for raw_key, entry in raw_profiles.items():
            key = str(raw_key).strip().lower()
            if not key or not isinstance(entry, dict):
                continue
            fallback = profiles.get(key)
            display_name = str(entry.get("display_name") or (fallback.display_name if fallback else key.title()))
            notebooklm_profile = str(
                entry.get("notebooklm_profile") or (fallback.notebooklm_profile if fallback else key)
            )

            if "gnews_profile_dir" in entry:
                gnews_profile_dir = _resolve_profile_path(entry.get("gnews_profile_dir"), base_dir=base_dir)
            elif fallback is not None:
                gnews_profile_dir = fallback.gnews_profile_dir
            else:
                gnews_profile_dir = DATA_DIR / "browser_profile" / f"google_news_{key}"

            gnews_cache_file = (
                _resolve_profile_path(entry.get("gnews_cache_file"), base_dir=base_dir)
                if entry.get("gnews_cache_file")
                else (fallback.gnews_cache_file if fallback else DATA_DIR / f"gnews_cache_{key}.json")
            )
            snapshot_file = (
                _resolve_profile_path(entry.get("snapshot_file"), base_dir=base_dir)
                if entry.get("snapshot_file")
                else (fallback.snapshot_file if fallback else DATA_DIR / f"last_run_{key}.json")
            )
            checkpoints_dir = (
                _resolve_profile_path(entry.get("checkpoints_dir"), base_dir=base_dir)
                if entry.get("checkpoints_dir")
                else (fallback.checkpoints_dir if fallback else DATA_DIR / f"checkpoints_{key}")
            )

            translate = bool(entry.get("translate", fallback.translate if fallback else False))
            selector_lang = str(
                entry.get("selector_lang", fallback.selector_lang if fallback else "en")
            ).strip().lower()
            if selector_lang not in ("en", "ru"):
                raise ValueError(f"Profile {key!r}: invalid selector_lang {selector_lang!r} (expected 'en' or 'ru').")

            tunnel_mode = str(
                entry.get("tunnel_mode", fallback.tunnel_mode if fallback else "none")
            ).strip().lower()
            if tunnel_mode not in ("auto", "docker", "cloudflared", "none"):
                raise ValueError(
                    f"Profile {key!r}: invalid tunnel_mode {tunnel_mode!r} "
                    "(expected 'auto', 'docker', 'cloudflared', or 'none')."
                )

            auto_open_selector = bool(
                entry.get("auto_open_selector", fallback.auto_open_selector if fallback else True)
            )
            notify_mode = str(
                entry.get("notify_mode", fallback.notify_mode if fallback else "windows")
            ).strip().lower()
            if notify_mode not in ("whatsapp", "windows", "none"):
                raise ValueError(
                    f"Profile {key!r}: invalid notify_mode {notify_mode!r} "
                    "(expected 'whatsapp', 'windows', or 'none')."
                )

            audio_length = str(
                entry.get("audio_length", fallback.audio_length if fallback else "auto")
            ).strip().lower()
            if audio_length not in ("short", "default", "long", "auto"):
                raise ValueError(
                    f"Profile {key!r}: invalid audio_length {audio_length!r} "
                    "(expected 'short', 'default', 'long', or 'auto')."
                )

            if "audio_language" in entry:
                raw_lang = entry.get("audio_language")
                audio_language = str(raw_lang).strip() if raw_lang is not None and str(raw_lang).strip() else None
            elif fallback is not None:
                audio_language = fallback.audio_language
            else:
                audio_language = "english"

            if "grouped_cache_save_path" in entry:
                grouped_cache_save_path = _resolve_profile_path(entry.get("grouped_cache_save_path"), base_dir=base_dir)
            elif fallback is not None:
                grouped_cache_save_path = fallback.grouped_cache_save_path
            else:
                grouped_cache_save_path = None

            if "grouped_cache_reuse_path" in entry:
                grouped_cache_reuse_path = _resolve_profile_path(entry.get("grouped_cache_reuse_path"), base_dir=base_dir)
            elif fallback is not None:
                grouped_cache_reuse_path = fallback.grouped_cache_reuse_path
            else:
                grouped_cache_reuse_path = None

            grouped_cache_max_age_hours = float(
                entry.get(
                    "grouped_cache_max_age_hours",
                    fallback.grouped_cache_max_age_hours if fallback else 0.0,
                )
                or 0.0
            )

            if "gnews_url" in entry:
                raw_gurl = entry.get("gnews_url")
                gnews_url = str(raw_gurl).strip() if raw_gurl is not None and str(raw_gurl).strip() else None
            elif fallback is not None:
                gnews_url = fallback.gnews_url
            else:
                gnews_url = None

            extra_gnews_cache_paths = (
                _resolve_path_tuple(entry.get("extra_gnews_cache_paths"), base_dir=base_dir)
                if "extra_gnews_cache_paths" in entry
                else (fallback.extra_gnews_cache_paths if fallback else ())
            )
            extra_reddit_cache_paths = (
                _resolve_path_tuple(entry.get("extra_reddit_cache_paths"), base_dir=base_dir)
                if "extra_reddit_cache_paths" in entry
                else (fallback.extra_reddit_cache_paths if fallback else ())
            )

            assert gnews_cache_file is not None
            assert snapshot_file is not None
            assert checkpoints_dir is not None

            profiles[key] = UserProfile(
                name=key,
                display_name=display_name,
                notebooklm_profile=notebooklm_profile,
                gnews_profile_dir=gnews_profile_dir,
                gnews_cache_file=gnews_cache_file,
                snapshot_file=snapshot_file,
                checkpoints_dir=checkpoints_dir,
                translate=translate,
                selector_lang=selector_lang,  # type: ignore[arg-type]
                tunnel_mode=tunnel_mode,  # type: ignore[arg-type]
                auto_open_selector=auto_open_selector,
                notify_mode=notify_mode,  # type: ignore[arg-type]
                audio_length=audio_length,  # type: ignore[arg-type]
                audio_language=audio_language,
                grouped_cache_save_path=grouped_cache_save_path,
                grouped_cache_reuse_path=grouped_cache_reuse_path,
                grouped_cache_max_age_hours=grouped_cache_max_age_hours,
                gnews_url=gnews_url,
                extra_gnews_cache_paths=extra_gnews_cache_paths,
                extra_reddit_cache_paths=extra_reddit_cache_paths,
            )

    raw_default = raw.get("default_profile")
    if isinstance(raw_default, str) and raw_default.strip().lower() in profiles:
        default_name = raw_default.strip().lower()

    return profiles, default_name


USER_PROFILES, DEFAULT_USER_PROFILE = load_profiles_from_json(DEFAULT_PROFILES_FILE)


def get_user_profile(name: str | None) -> UserProfile:
    """Resolve a profile preset name (from built-ins or `profiles.json`), raising ValueError if unknown."""
    key = (name or DEFAULT_USER_PROFILE).strip().lower()
    if key not in USER_PROFILES:
        valid = ", ".join(sorted(USER_PROFILES.keys()))
        raise ValueError(f"Unknown user profile {name!r}; expected one of: {valid}.")
    return USER_PROFILES[key]
