"""Persistent failure tracking and automatic domain blacklisting for NotebookLM sources."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse


DEFAULT_FAIL_THRESHOLD = 5


def normalize_domain(url_or_domain: str) -> str:
    """Normalize a URL or bare domain to a lowercase domain name without leading 'www.'."""
    raw = url_or_domain.strip()
    if not raw:
        return ""
    if "://" in raw:
        host = urlparse(raw).hostname or ""
    else:
        host = raw.split("/")[0].split(":")[0]
    host = host.strip().lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    return host


@dataclass
class DomainHealth:
    """Persisted health stats for a single source domain."""

    consecutive_failures: int = 0
    blacklisted: bool = False
    total_failures: int = 0
    total_successes: int = 0
    last_status: str = ""
    last_error: str = ""
    last_updated: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "consecutive_failures": self.consecutive_failures,
            "blacklisted": self.blacklisted,
            "total_failures": self.total_failures,
            "total_successes": self.total_successes,
            "last_status": self.last_status,
            "last_error": self.last_error,
            "last_updated": self.last_updated,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "DomainHealth":
        return cls(
            consecutive_failures=int(data.get("consecutive_failures", 0) or 0),
            blacklisted=bool(data.get("blacklisted", False)),
            total_failures=int(data.get("total_failures", 0) or 0),
            total_successes=int(data.get("total_successes", 0) or 0),
            last_status=str(data.get("last_status", "") or ""),
            last_error=str(data.get("last_error", "") or ""),
            last_updated=str(data.get("last_updated", "") or ""),
        )


@dataclass
class JobHealthSummary:
    """Changes applied to the smart blacklist after a single job."""

    newly_blacklisted: list[tuple[str, int]] = field(default_factory=list)
    incremented: list[tuple[str, int]] = field(default_factory=list)
    reset_domains: list[str] = field(default_factory=list)


class SmartBlacklistStore:
    """Tracks consecutive domain failures across jobs and auto-blacklists repeat offenders."""

    def __init__(self, path: Path, domains: dict[str, DomainHealth] | None = None) -> None:
        self.path = path
        self.domains: dict[str, DomainHealth] = domains if domains is not None else {}

    @classmethod
    def load(cls, path: Path) -> "SmartBlacklistStore":
        if not path.exists():
            return cls(path=path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw_domains = raw.get("domains", {}) if isinstance(raw, dict) else {}
        domains: dict[str, DomainHealth] = {}
        if isinstance(raw_domains, dict):
            for key, value in raw_domains.items():
                norm = normalize_domain(str(key))
                if norm and isinstance(value, dict):
                    domains[norm] = DomainHealth.from_dict(value)
        return cls(path=path, domains=domains)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "domains": {
                domain: self.domains[domain].to_dict()
                for domain in sorted(self.domains.keys())
            }
        }
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp_path.replace(self.path)

    def blacklisted_domains(self, *, threshold: int = DEFAULT_FAIL_THRESHOLD) -> list[str]:
        return sorted(
            domain
            for domain, stats in self.domains.items()
            if stats.blacklisted or stats.consecutive_failures >= threshold
        )

    def unblock(self, url_or_domain: str) -> bool:
        domain = normalize_domain(url_or_domain)
        if not domain or domain not in self.domains:
            return False
        stats = self.domains[domain]
        stats.consecutive_failures = 0
        stats.blacklisted = False
        stats.last_updated = dt.datetime.now(dt.timezone.utc).isoformat()
        return True

    def record_job_outcomes(
        self,
        passed_urls: Iterable[str],
        failed_urls: Iterable[tuple[str, str]],
        *,
        threshold: int = DEFAULT_FAIL_THRESHOLD,
    ) -> JobHealthSummary:
        """Update consecutive failure counts from one job's passed and failed URLs.

        Rule:
        - If a domain has at least one pass in the job, reset its consecutive failure
          counter to 0 and clear blacklisted status (even if other URLs from the same
          domain failed in the same job and would otherwise have reached the threshold).
        - If a domain has zero passes and one or more failures in the job, add the
          failure count to its consecutive counter; once it reaches `threshold`,
          automatically mark the domain as blacklisted.
        """
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        passes_by_domain: dict[str, int] = {}
        fails_by_domain: dict[str, list[str]] = {}

        for url in passed_urls:
            domain = normalize_domain(url)
            if domain:
                passes_by_domain[domain] = passes_by_domain.get(domain, 0) + 1

        for url, err in failed_urls:
            domain = normalize_domain(url)
            if domain:
                fails_by_domain.setdefault(domain, []).append(err)

        summary = JobHealthSummary()
        all_domains = sorted(set(passes_by_domain.keys()) | set(fails_by_domain.keys()))

        for domain in all_domains:
            stats = self.domains.setdefault(domain, DomainHealth())
            pass_count = passes_by_domain.get(domain, 0)
            fail_errors = fails_by_domain.get(domain, [])
            fail_count = len(fail_errors)

            had_prior_failures = stats.consecutive_failures > 0 or stats.blacklisted
            was_blacklisted = stats.blacklisted

            stats.total_successes += pass_count
            stats.total_failures += fail_count
            stats.last_updated = now_iso

            if pass_count > 0:
                stats.consecutive_failures = 0
                stats.blacklisted = False
                stats.last_status = "passed"
                stats.last_error = ""
                if had_prior_failures or fail_count > 0:
                    summary.reset_domains.append(domain)
            elif fail_count > 0:
                stats.consecutive_failures += fail_count
                stats.last_status = "failed"
                stats.last_error = fail_errors[-1]
                if stats.consecutive_failures >= threshold:
                    stats.blacklisted = True
                    if not was_blacklisted:
                        summary.newly_blacklisted.append((domain, stats.consecutive_failures))
                else:
                    summary.incremented.append((domain, stats.consecutive_failures))

        return summary
