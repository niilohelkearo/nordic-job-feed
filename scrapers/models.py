"""Canonical job listing schema and polite HTTP client for nordic-job-feed.

The polite client adds, on top of ``httpx.Client``:

* exponential backoff on HTTP 429 / 5xx and transport errors (max 3 attempts,
  honouring ``Retry-After`` up to a cap),
* a per-host concurrency limit shared across threads,
* optional ``robots.txt`` checking (RFC 9309 semantics, evaluated for the
  generic ``*`` user agent, with ``*`` / ``$`` wildcard support).

Scrapers must never bypass CAPTCHAs, login walls or ``robots.txt`` rules. If a
page is disallowed, :class:`RobotsDisallowed` is raised and the source is
reported as skipped by ``scrape_feed.py``.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime
from typing import Any, Callable
from urllib.parse import urlsplit

import httpx

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

FINLAND_LOCATION_RE = re.compile(
    r"\b(finland|suomi|helsinki|espoo|tampere|vantaa|turku|oulu|jyväskylä|"
    r"kuopio|lahti|vaasa|porvoo|pori|rauma|kotka|lappeenranta|joensuu|"
    r"hämeenlinna|seinäjoki|rovaniemi|kokkola|kerava|hyvinkää|järvenpää|"
    r"salo|kajaani|mikkeli|savonlinna|raisio|naantali|tornio|kemi|imatra|"
    r"loviisa|kirkkonummi|pirkanmaa|uusimaa|remote|hybrid|nordic|emea|europe)\b"
    r"|,\s*FI\b",
    re.IGNORECASE,
)

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
MAX_ATTEMPTS = 3
BACKOFF_BASE_S = 1.0
MAX_RETRY_AFTER_S = 30.0
DEFAULT_PER_HOST_CONCURRENCY = 2


# ---------------------------------------------------------------------------
# Schema (CONTRACT.md §1)
# ---------------------------------------------------------------------------


@dataclass
class JobListing:
    title: str
    company: str | None
    url: str
    location: str | None
    posted_date: str | None
    deadline: str | None
    employment_type: str | None
    portal: str
    source: str = "cli"
    description_snippet: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["title"] = clean_ws(self.title)
        d["company"] = clean_ws(self.company) or None
        d["url"] = self.url.strip()
        d["location"] = clean_ws(self.location) or None
        d["employment_type"] = clean_ws(self.employment_type) or None
        d["description_snippet"] = clean_ws(self.description_snippet)[:600] or None
        return d


def clean_ws(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def today_iso() -> str:
    return date.today().isoformat()


_MONTHS = {
    m: i
    for i, names in enumerate(
        [
            ("jan", "january", "tammikuu"),
            ("feb", "february", "helmikuu"),
            ("mar", "march", "maaliskuu"),
            ("apr", "april", "huhtikuu"),
            ("may", "toukokuu"),
            ("jun", "june", "kesäkuu"),
            ("jul", "july", "heinäkuu"),
            ("aug", "august", "elokuu"),
            ("sep", "sept", "september", "syyskuu"),
            ("oct", "october", "lokakuu"),
            ("nov", "november", "marraskuu"),
            ("dec", "december", "joulukuu"),
        ],
        start=1,
    )
    for m in names
}


def to_iso_date(value: Any) -> str | None:
    """Best-effort conversion of common date shapes to ``YYYY-MM-DD``.

    Handles ISO strings/timestamps, epoch milliseconds, RFC 822 dates,
    Finnish ``DD.MM.YYYY`` and ``1 Dec 2026`` / ``Dec 1, 2026`` styles.
    Returns ``None`` when nothing parseable is found.
    """
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        ts = value / 1000 if value > 10_000_000_000 else value
        return datetime.fromtimestamp(ts).date().isoformat()
    s = str(value).strip()
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        return _valid(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = re.search(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b", s)
    if m:
        return _valid(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    m = re.search(r"\b(\d{1,2})\s+([A-Za-zäö]+)\.?,?\s+(\d{4})\b", s)
    if m and m.group(2).lower() in _MONTHS:
        return _valid(int(m.group(3)), _MONTHS[m.group(2).lower()], int(m.group(1)))
    m = re.search(r"\b([A-Za-z]+)\.?\s+(\d{1,2}),?\s+(\d{4})\b", s)
    if m and m.group(1).lower() in _MONTHS:
        return _valid(int(m.group(3)), _MONTHS[m.group(1).lower()], int(m.group(2)))
    return None


def _valid(y: int, mo: int, d: int) -> str | None:
    try:
        return date(y, mo, d).isoformat()
    except ValueError:
        return None


def looks_finland_or_remote(location: str | None) -> bool:
    if not location:
        return True
    return bool(FINLAND_LOCATION_RE.search(location))


# ---------------------------------------------------------------------------
# robots.txt (RFC 9309, generic "*" agent)
# ---------------------------------------------------------------------------


class RobotsDisallowed(Exception):
    """Raised when robots.txt forbids fetching a URL. Never work around this."""


def _rule_to_regex(path: str) -> re.Pattern[str]:
    anchored = path.endswith("$")
    if anchored:
        path = path[:-1]
    pattern = "".join(".*" if ch == "*" else re.escape(ch) for ch in path)
    return re.compile(pattern + ("$" if anchored else ""))


class RobotsRules:
    """Parsed robots.txt rules for the ``*`` group."""

    def __init__(self, rules: list[tuple[bool, str]] | None = None, disallow_all: bool = False):
        self.rules = [(allow, p, _rule_to_regex(p)) for allow, p in (rules or [])]
        self.disallow_all = disallow_all

    @classmethod
    def parse(cls, text: str) -> "RobotsRules":
        groups: list[tuple[list[str], list[tuple[bool, str]]]] = []
        agents: list[str] = []
        rules: list[tuple[bool, str]] = []
        last_was_agent = False
        for raw in text.splitlines():
            line = raw.split("#", 1)[0].strip()
            if ":" not in line:
                continue
            key, val = (p.strip() for p in line.split(":", 1))
            key = key.lower()
            if key == "user-agent":
                if not last_was_agent and (agents or rules):
                    groups.append((agents, rules))
                    agents, rules = [], []
                agents.append(val.lower())
                last_was_agent = True
            elif key in ("allow", "disallow"):
                last_was_agent = False
                if val:  # empty Disallow == allow everything
                    rules.append((key == "allow", val))
            else:
                last_was_agent = False
        if agents or rules:
            groups.append((agents, rules))
        star_rules: list[tuple[bool, str]] = []
        for group_agents, group_rules in groups:
            if "*" in group_agents:
                star_rules.extend(group_rules)
        return cls(star_rules)

    def allowed(self, url: str) -> bool:
        if self.disallow_all:
            return False
        parts = urlsplit(url)
        path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        best: tuple[int, bool] | None = None  # (match length, allow)
        for allow, raw, rx in self.rules:
            if rx.match(path):
                length = len(raw)
                # Longest match wins; on ties Allow wins (RFC 9309 §2.2.2).
                if best is None or length > best[0] or (length == best[0] and allow):
                    best = (length, allow)
        return True if best is None else best[1]


_robots_cache: dict[str, RobotsRules] = {}
_robots_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Per-host throttle
# ---------------------------------------------------------------------------

_host_semaphores: dict[str, threading.BoundedSemaphore] = {}
_host_lock = threading.Lock()


def _host_semaphore(host: str, limit: int) -> threading.BoundedSemaphore:
    with _host_lock:
        sem = _host_semaphores.get(host)
        if sem is None:
            sem = threading.BoundedSemaphore(limit)
            _host_semaphores[host] = sem
        return sem


# ---------------------------------------------------------------------------
# Polite client
# ---------------------------------------------------------------------------


class PoliteClient:
    """Thin wrapper over ``httpx.Client`` with retry/backoff, host throttle and robots checks.

    ``get``/``post`` return a normal ``httpx.Response`` (call ``raise_for_status``
    yourself). Set ``respect_robots=True`` for HTML pages; public JSON/RSS ATS
    APIs may leave it off.
    """

    def __init__(
        self,
        timeout: float = 15.0,
        respect_robots: bool = False,
        per_host_concurrency: int = DEFAULT_PER_HOST_CONCURRENCY,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._client = httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            transport=transport,
            headers={
                "User-Agent": USER_AGENT,
                "Accept-Language": "fi-FI,fi;q=0.9,en-US;q=0.8,en;q=0.7",
            },
        )
        self.respect_robots = respect_robots
        self.per_host_concurrency = per_host_concurrency
        self._sleep = sleep

    def __enter__(self) -> "PoliteClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    # -- robots ---------------------------------------------------------------
    def robots_for(self, url: str) -> RobotsRules:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        with _robots_lock:
            cached = _robots_cache.get(origin)
        if cached is not None:
            return cached
        try:
            resp = self._send("GET", f"{origin}/robots.txt", check_robots=False)
            if resp.status_code >= 500:
                rules = RobotsRules(disallow_all=True)  # RFC 9309: unreachable => disallow
            elif resp.status_code >= 400:
                rules = RobotsRules()  # no robots.txt => everything allowed
            else:
                rules = RobotsRules.parse(resp.text)
        except httpx.TransportError:
            rules = RobotsRules(disallow_all=True)
        with _robots_lock:
            _robots_cache[origin] = rules
        return rules

    def check_robots(self, url: str) -> None:
        if not self.robots_for(url).allowed(url):
            raise RobotsDisallowed(f"robots.txt disallows {url}")

    # -- requests -------------------------------------------------------------
    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return self._send("GET", url, check_robots=self.respect_robots, **kwargs)

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        return self._send("POST", url, check_robots=self.respect_robots, **kwargs)

    def _send(self, method: str, url: str, check_robots: bool, **kwargs: Any) -> httpx.Response:
        if check_robots:
            self.check_robots(url)
        host = urlsplit(url).netloc
        sem = _host_semaphore(host, self.per_host_concurrency)
        last_exc: Exception | None = None
        for attempt in range(MAX_ATTEMPTS):
            try:
                with sem:
                    resp = self._client.request(method, url, **kwargs)
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt == MAX_ATTEMPTS - 1:
                    raise
                self._sleep(BACKOFF_BASE_S * 2**attempt)
                continue
            if resp.status_code in RETRY_STATUSES and attempt < MAX_ATTEMPTS - 1:
                self._sleep(_retry_delay(resp, attempt))
                continue
            return resp
        raise last_exc or RuntimeError("unreachable")  # pragma: no cover


def _retry_delay(resp: httpx.Response, attempt: int) -> float:
    retry_after = resp.headers.get("Retry-After")
    if retry_after and retry_after.strip().isdigit():
        return min(float(retry_after.strip()), MAX_RETRY_AFTER_S)
    return BACKOFF_BASE_S * 2**attempt


def make_client(timeout: float = 15.0, respect_robots: bool = False, **kwargs: Any) -> PoliteClient:
    return PoliteClient(timeout=timeout, respect_robots=respect_robots, **kwargs)
