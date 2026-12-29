"""Persistent 4-state domain routing database (PASS, BLOCK, DL, SPECIAL)."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from smart_blacklist import normalize_domain


VALID_STATES: frozenset[str] = frozenset({"PASS", "BLOCK", "DL", "SPECIAL"})
DEFAULT_RECLASSIFY_THRESHOLD = 1
DEFAULT_TRANSIENT_BLOCK_THRESHOLD = 3
DEFAULT_RULES_FILE = Path(__file__).with_name("domain_rules.json")
DEFAULT_SEED_FILE = Path(__file__).with_name("domain_rules.seed.json")

# Common multi-part public suffixes that must never be matched as a parent domain rule.
MULTI_PART_TLDS: frozenset[str] = frozenset(
    {
        "ac.il",
        "ac.uk",
        "co.il",
        "co.jp",
        "co.kr",
        "co.nz",
        "co.uk",
        "co.za",
        "com.au",
        "com.br",
        "com.cn",
        "com.hk",
        "com.il",
        "com.mx",
        "com.sg",
        "com.tr",
        "com.tw",
        "edu.au",
        "edu.il",
        "gov.au",
        "gov.il",
        "gov.uk",
        "muni.il",
        "net.au",
        "net.il",
        "org.au",
        "org.il",
        "org.uk",
    }
)


def candidate_domains(url_or_domain: str) -> list[str]:
    """Return domain lookup candidates from most-specific to registrable parent.

    Example:
        'edition.cnn.com' -> ['edition.cnn.com', 'cnn.com']
        'en.globes.co.il' -> ['en.globes.co.il', 'globes.co.il']
    """
    host = normalize_domain(url_or_domain)
    if not host:
        return []
    parts = host.split(".")
    if len(parts) < 2:
        return [host]

    candidates: list[str] = []
    for i in range(len(parts) - 1):
        suffix = ".".join(parts[i:])
        if suffix in MULTI_PART_TLDS:
            break
        candidates.append(suffix)
        # Stop once we reach a 2-label domain (e.g. cnn.com) or a 3-label domain under a multi-part TLD (globes.co.il)
        remaining = parts[i:]
        if len(remaining) == 2:
            break
        if len(remaining) == 3 and ".".join(remaining[1:]) in MULTI_PART_TLDS:
            break
    return candidates


def canonical_rule_domain(url_or_domain: str) -> str:
    """Return the normalized domain key to store in domain_rules.json."""
    return normalize_domain(url_or_domain)


@dataclass
class DomainRule:
    """Routing rule and health stats for a single domain."""

    state: str  # "PASS" | "BLOCK" | "DL" | "SPECIAL"
    function: str | None = None
    reason: str = ""
    consecutive_failures: int = 0
    total_successes: int = 0
    total_failures: int = 0
    sample_url: str = ""
    special_info: dict[str, Any] | None = None
    last_updated: str = ""

    def __post_init__(self) -> None:
        self.state = self.state.strip().upper()
        if self.state not in VALID_STATES:
            raise ValueError(f"Invalid domain state {self.state!r}; expected one of {sorted(VALID_STATES)}")
        if self.state != "SPECIAL":
            self.function = None
        elif self.function is not None:
            cleaned = self.function.strip()
            self.function = cleaned or None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "state": self.state,
            "reason": self.reason,
            "consecutive_failures": self.consecutive_failures,
            "total_successes": self.total_successes,
            "total_failures": self.total_failures,
            "last_updated": self.last_updated,
        }
        if self.state == "SPECIAL":
            out["function"] = self.function
        if self.sample_url:
            out["sample_url"] = self.sample_url
        if self.special_info:
            out["special_info"] = self.special_info
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DomainRule":
        state = str(data.get("state", "PASS")).strip().upper()
        raw_fn = data.get("function")
        fn = str(raw_fn).strip() if raw_fn is not None and str(raw_fn).strip() else None
        raw_special = data.get("special_info")
        special_info = raw_special if isinstance(raw_special, dict) else None
        return cls(
            state=state,
            function=fn,
            reason=str(data.get("reason", "") or ""),
            consecutive_failures=int(data.get("consecutive_failures", 0) or 0),
            total_successes=int(data.get("total_successes", 0) or 0),
            total_failures=int(data.get("total_failures", 0) or 0),
            sample_url=str(data.get("sample_url", "") or ""),
            special_info=special_info,
            last_updated=str(data.get("last_updated", "") or ""),
        )


@dataclass
class DomainJobSummary:
    """Changes applied to domain health stats during a run."""

    needs_reclassify: list[tuple[str, int]] = field(default_factory=list)
    incremented: list[tuple[str, int]] = field(default_factory=list)
    reset_domains: list[str] = field(default_factory=list)


class DomainRuleStore:
    """Loads, queries, updates, and persists `domain_rules.json`."""

    def __init__(
        self,
        path: Path,
        domains: dict[str, DomainRule] | None = None,
        transient_failures: dict[str, int] | None = None,
    ) -> None:
        self.path = path
        self.domains: dict[str, DomainRule] = domains if domains is not None else {}
        self.transient_failures: dict[str, int] = (
            transient_failures if transient_failures is not None else {}
        )

    @classmethod
    def load(
        cls,
        path: Path = DEFAULT_RULES_FILE,
        *,
        legacy_health_path: Path | None = None,
        seed_path: Path | None = DEFAULT_SEED_FILE,
    ) -> "DomainRuleStore":
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw_domains = raw.get("domains", {}) if isinstance(raw, dict) else {}
            domains: dict[str, DomainRule] = {}
            if isinstance(raw_domains, dict):
                for key, val in raw_domains.items():
                    norm = normalize_domain(str(key))
                    if norm and isinstance(val, dict):
                        domains[norm] = DomainRule.from_dict(val)
            raw_transient = raw.get("transient_failures", {}) if isinstance(raw, dict) else {}
            transient_failures: dict[str, int] = {}
            if isinstance(raw_transient, dict):
                for key, val in raw_transient.items():
                    norm = normalize_domain(str(key))
                    if norm:
                        transient_failures[norm] = int(val or 0)
            return cls(path=path, domains=domains, transient_failures=transient_failures)

        store = cls(path=path)
        store._seed_defaults(legacy_health_path=legacy_health_path, seed_path=seed_path)
        return store

    def _seed_defaults(
        self,
        *,
        legacy_health_path: Path | None = None,
        seed_path: Path | None = DEFAULT_SEED_FILE,
    ) -> None:
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        if seed_path is not None and seed_path.exists():
            try:
                raw_seed = json.loads(seed_path.read_text(encoding="utf-8"))
                seed_domains = raw_seed.get("domains", {}) if isinstance(raw_seed, dict) else {}
                if isinstance(seed_domains, dict):
                    for key, val in seed_domains.items():
                        norm = normalize_domain(str(key))
                        if norm and isinstance(val, dict):
                            self.domains[norm] = DomainRule.from_dict(val)
            except Exception:
                pass

        if "digg.com" not in self.domains:
            self.domains["digg.com"] = DomainRule(
                state="SPECIAL",
                function="resolve_digg",
                reason="Aggregator story page resolved to original publisher URL via resolve_digg",
                last_updated=now_iso,
            )
        if "jewishrhody.com" not in self.domains:
            self.domains["jewishrhody.com"] = DomainRule(
                state="SPECIAL",
                function="resolve_jewishrhody",
                reason="Syndication stub linking to external publisher via a.continuation-link",
                last_updated=now_iso,
            )

        if legacy_health_path and legacy_health_path.exists():
            try:
                raw = json.loads(legacy_health_path.read_text(encoding="utf-8"))
                legacy_domains = raw.get("domains", {}) if isinstance(raw, dict) else {}
                if isinstance(legacy_domains, dict):
                    for key, stats in legacy_domains.items():
                        norm = normalize_domain(str(key))
                        if not norm or norm in self.domains or not isinstance(stats, dict):
                            continue
                        ok_count = int(stats.get("total_successes", 0) or 0)
                        fail_count = int(stats.get("total_failures", 0) or 0)
                        consec = int(stats.get("consecutive_failures", 0) or 0)
                        is_blacklisted = bool(stats.get("blacklisted", False))
                        updated = str(stats.get("last_updated", "") or now_iso)
                        if is_blacklisted:
                            self.domains[norm] = DomainRule(
                                state="BLOCK",
                                reason="Migrated from legacy smart blacklist",
                                consecutive_failures=consec,
                                total_successes=ok_count,
                                total_failures=fail_count,
                                last_updated=updated,
                            )
                        elif ok_count > 0 and consec == 0:
                            self.domains[norm] = DomainRule(
                                state="PASS",
                                reason="Migrated from verified passing history in source_health.json",
                                consecutive_failures=0,
                                total_successes=ok_count,
                                total_failures=fail_count,
                                last_updated=updated,
                            )
            except Exception:
                pass

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "version": 1,
            "domains": {
                domain: self.domains[domain].to_dict()
                for domain in sorted(self.domains.keys())
            },
        }
        if self.transient_failures:
            payload["transient_failures"] = {
                domain: self.transient_failures[domain]
                for domain in sorted(self.transient_failures.keys())
            }
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        tmp_path.replace(self.path)

    def lookup(self, url_or_domain: str) -> tuple[str, DomainRule] | None:
        """Look up the most-specific matching domain rule (exact host, then parent domain)."""
        for cand in candidate_domains(url_or_domain):
            if cand in self.domains:
                return (cand, self.domains[cand])
        return None

    def set_rule(
        self,
        url_or_domain: str,
        state: str,
        *,
        function: str | None = None,
        reason: str = "",
        sample_url: str = "",
        special_info: dict[str, Any] | None = None,
        reset_failures: bool = True,
    ) -> tuple[str, DomainRule]:
        domain = canonical_rule_domain(url_or_domain)
        if not domain:
            raise ValueError(f"Invalid domain: {url_or_domain!r}")
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        existing = self.domains.get(domain)
        rule = DomainRule(
            state=state,
            function=function,
            reason=reason or (existing.reason if existing else ""),
            consecutive_failures=0 if reset_failures else (existing.consecutive_failures if existing else 0),
            total_successes=existing.total_successes if existing else 0,
            total_failures=existing.total_failures if existing else 0,
            sample_url=sample_url or (existing.sample_url if existing else ""),
            special_info=special_info if special_info is not None else (existing.special_info if existing and state.upper() == "SPECIAL" else None),
            last_updated=now_iso,
        )
        self.domains[domain] = rule
        self.transient_failures.pop(domain, None)
        return domain, rule

    def remove_rule(self, url_or_domain: str) -> bool:
        domain = canonical_rule_domain(url_or_domain)
        removed_t = self.transient_failures.pop(domain, None) is not None
        if domain in self.domains:
            del self.domains[domain]
            return True
        return removed_t

    def record_transient_failure(
        self,
        url_or_domain: str,
        *,
        reason: str = "",
        sample_url: str = "",
        threshold: int = DEFAULT_TRANSIENT_BLOCK_THRESHOLD,
    ) -> tuple[int, bool]:
        """Increment an unknown domain's transient failure counter; auto-BLOCK at `threshold`.

        Returns `(new_count, became_blocked)`.
        """
        domain = canonical_rule_domain(url_or_domain)
        if not domain:
            return (0, False)
        count = self.transient_failures.get(domain, 0) + 1
        if count >= threshold:
            self.transient_failures.pop(domain, None)
            self.set_rule(
                domain,
                "BLOCK",
                reason=f"Auto-blocked after {count} consecutive download/transient failures ({reason})",
                sample_url=sample_url,
            )
            return (count, True)
        self.transient_failures[domain] = count
        return (count, False)

    def record_outcomes(
        self,
        passed_urls: Iterable[str],
        failed_urls: Iterable[tuple[str, str]],
        *,
        reclassify_threshold: int = DEFAULT_RECLASSIFY_THRESHOLD,
    ) -> DomainJobSummary:
        """Record pass/fail stats for known domains and flag degraded PASS domains for re-classification.

        Same-job pass rule: if a domain has at least one pass in the job, reset its
        consecutive failure streak to 0 even if other URLs from the same domain failed.
        """
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        passes_by_key: dict[str, int] = {}
        fails_by_key: dict[str, list[str]] = {}

        def _resolve_key(url: str) -> str:
            hit = self.lookup(url)
            return hit[0] if hit is not None else canonical_rule_domain(url)

        for url in passed_urls:
            key = _resolve_key(url)
            if key:
                passes_by_key[key] = passes_by_key.get(key, 0) + 1

        for url, err in failed_urls:
            key = _resolve_key(url)
            if key:
                fails_by_key.setdefault(key, []).append(err)

        summary = DomainJobSummary()
        for key in sorted(set(passes_by_key.keys()) | set(fails_by_key.keys())):
            rule = self.domains.get(key)
            if rule is None:
                continue
            pass_count = passes_by_key.get(key, 0)
            fail_errors = fails_by_key.get(key, [])
            fail_count = len(fail_errors)

            had_failures = rule.consecutive_failures > 0
            rule.total_successes += pass_count
            rule.total_failures += fail_count
            rule.last_updated = now_iso

            if pass_count > 0:
                rule.consecutive_failures = 0
                if had_failures or fail_count > 0:
                    summary.reset_domains.append(key)
            elif fail_count > 0:
                rule.consecutive_failures += fail_count
                if rule.state == "PASS" and rule.consecutive_failures >= reclassify_threshold:
                    summary.needs_reclassify.append((key, rule.consecutive_failures))
                else:
                    summary.incremented.append((key, rule.consecutive_failures))

        return summary
