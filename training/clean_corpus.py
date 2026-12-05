"""HTML -> clean text, language detection, deadline extraction and corpus rows.

Importable helpers used by ``training/collect_corpus.py`` plus a small CLI::

    python training/clean_corpus.py merge shard_*.jsonl --out corpus_merged.jsonl
    python training/clean_corpus.py stats corpus_merged.jsonl

Rows follow CONTRACT.md section 2 exactly (key set and order):
doc_id, title, company, location, language, portal, url, posted_date, deadline,
body_clean.  Only stdlib + beautifulsoup4/lxml are used; everything is
deterministic (no network, no randomness, no Python ``hash()``).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
import statistics
import sys
import unicodedata
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Iterable

from bs4 import BeautifulSoup, Comment, NavigableString

MAX_BODY_CHARS = 4000
CORPUS_KEYS = (
    "doc_id",
    "title",
    "company",
    "location",
    "language",
    "portal",
    "url",
    "posted_date",
    "deadline",
    "body_clean",
)
LANGUAGES = ("fi", "en", "sv", "other")

# --------------------------------------------------------------------------- HTML -> text

_ZERO_WIDTH_RE = re.compile("[​‌‍⁠﻿]")
_STRIP_TAGS = ("script", "style", "nav", "footer", "header", "noscript", "svg", "form", "template", "iframe")
_BLOCK_TAGS = frozenset(
    "p div section article main aside ul ol li h1 h2 h3 h4 h5 h6 tr table blockquote pre hr dl dt dd address".split()
)
_LINE_TAGS = frozenset({"li", "tr", "dt", "dd"})  # single line break, no blank line between siblings
_HIDDEN_STYLE_RE = re.compile(
    r"display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0(?:\.0*)?\s*(?:;|$|!)", re.I
)
_BANNER_RE = re.compile(r"cookie|consent|gdpr", re.I)
_PROTECTED_TAGS = frozenset({"html", "body", "main", "article"})


def _is_hidden(tag: Any) -> bool:
    attrs = tag.attrs or {}
    if "hidden" in attrs:
        return True
    if str(attrs.get("aria-hidden", "")).strip().lower() == "true":
        return True
    return bool(_HIDDEN_STYLE_RE.search(str(attrs.get("style", ""))))


def _is_banner(tag: Any) -> bool:
    if tag.name in _PROTECTED_TAGS:
        return False
    attrs = tag.attrs or {}
    cls = attrs.get("class") or []
    if isinstance(cls, str):
        cls = [cls]
    haystack = " ".join([*cls, str(attrs.get("id", ""))])
    return bool(_BANNER_RE.search(haystack))


def _prune(soup: BeautifulSoup) -> None:
    """Remove comments, boilerplate tags, hidden elements and cookie banners in place."""
    for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
        c.extract()
    for tag in soup.find_all(_STRIP_TAGS):
        tag.decompose()
    for tag in soup.find_all(True):
        if tag.attrs is None:  # already removed together with a decomposed ancestor
            continue
        if _is_hidden(tag) or _is_banner(tag):
            tag.decompose()


def _soup_text(root: Any) -> str:
    for br in root.find_all("br"):
        br.replace_with(NavigableString("\n"))
    for tag in root.find_all(True):
        if tag.name in _BLOCK_TAGS:
            if tag.name == "li":
                tag.insert(0, NavigableString("- "))
            if tag.name not in _LINE_TAGS:
                tag.insert_before(NavigableString("\n"))
            tag.insert_after(NavigableString("\n"))
    return root.get_text()


# Short UI-chrome lines that survive tag stripping on ATS pages (matched case-insensitively, whole line).
_CHROME_LINES = frozenset(
    "create alert|apply now|apply now »|apply|apply here|apply for this job|back to jobs|back to job board|"
    "hakutulos|hae nyt|hae paikkaa|hae tehtävää|jaa|share|share this job|new|print|tulosta|skip to content|"
    "ansök nu|ansök|tillbaka|sign in|log in|kirjaudu sisään|powered by greenhouse|read more|lue lisää|"
    "back|takaisin|menu|valikko|close|sulje|search|hae|loading...|loading".split("|")
)


def normalize_text(text: str) -> str:
    """Strip zero-width chars, collapse whitespace but keep paragraph / list line breaks."""
    text = _ZERO_WIDTH_RE.sub("", text).replace("\xa0", " ")
    lines = [re.sub(r"[ \t\r\f\v]+", " ", ln).strip() for ln in text.split("\n")]
    out: list[str] = []
    blank = False
    for ln in lines:
        if ln in ("", "-") or ln.casefold() in _CHROME_LINES:
            blank = bool(out)
            continue
        if blank:
            out.append("")
            blank = False
        out.append(ln)
    return "\n".join(out).strip()


def html_to_clean_text(html: str, main_only: bool = False) -> str:
    """Plain text of an HTML fragment/page without scripts, nav, banners or hidden text.

    With ``main_only`` the text is limited to ``<main>`` / ``<article>`` /
    ``[role=main]`` when such a container exists.
    """
    if not html:
        return ""
    soup = BeautifulSoup(html, "lxml")
    _prune(soup)
    root: Any = soup.body or soup
    if main_only:
        root = soup.find("main") or soup.find("article") or soup.find(attrs={"role": "main"}) or root
    return normalize_text(_soup_text(root))


# --------------------------------------------------------------------------- language

_STOPWORDS = {
    "fi": set(
        "ja on ei että tai kun sekä myös oli ovat olet olemme voit sinä sinun sinulla meillä meidän me "
        "kanssa mukaan työ työtä työn työssä tehtävä tehtävässä haemme etsimme hakea haku "
        "jotka joka joita jonka tämä tässä näissä yli sen niin kuin vain sinulle meille osaamista "
        "kokemus kokemusta tarjoamme tarjoaa hakijalta olla ollut mutta jos vaan uusi uuden "
        "yrityksen yritys tiimi tiimissä sinut".split()
    ),
    "en": set(
        "the and of to in for with you we are will our is be as or your have this that from at by an "
        "on it their can who about experience skills team work working role join us would should "
        "ability strong including across more looking responsibilities requirements".split()
    ),
    "sv": set(
        "och att det som är för med vi du på av till om har ett inte vill dig oss vår vårt våra "
        "eller kan ska också hos från den de en samt arbete arbeta erfarenhet söker tjänsten "
        "ansökan dina mycket vara blir bli varje".split()
    ),
}
_STOPWORDS["en"] -= {"on", "an", "it", "at", "team"}  # ambiguous with fi/sv/de
# Other languages commonly seen on Nordic boards (German, French, Spanish, Estonian, Polish): only used to
# decide "other" rather than forcing a wrong fi/en/sv label.
_OTHER_STOPWORDS = set(
    "und der die das wir für mit ein eine einen sie ist von zu den nicht auf unser unsere suchen bei "
    "les des et pour avec nous vous est une dans que qui el los las y para con una por "
    "ning oleme meie ka kes oma się jest oraz dla".split()
) - _STOPWORDS["fi"]
_FI_SUFFIX_RE = re.compile(
    r"\w{3,}(?:ssa|ssä|sta|stä|lla|llä|lta|ltä|lle|ksi|nen|ista|iin|ien|aan|ään|tta|ttä|uus|yys|isia|iset|ista)$"
)
_SV_SUFFIX_RE = re.compile(r"\w{3,}(?:het|ning|ningen|erna|arna|orna|ande|ande|nde|skap)$")
_EN_SUFFIX_RE = re.compile(r"\w{3,}(?:tion|ment|ing|ness|able|ally|ity|ship)$")
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def detect_language(text: str) -> str:
    """Return ``fi`` | ``en`` | ``sv`` | ``other`` using stopwords, suffixes and diacritics.

    Deterministic and dependency-free; mixed texts resolve to the dominant
    language by accumulated score.
    """
    words = [w.lower() for w in _WORD_RE.findall(text or "")]
    n = len(words)
    if n < 3:
        return "other"
    counts = Counter(words)
    sw = {lang: sum(c for w, c in counts.items() if w in vocab) for lang, vocab in _STOPWORDS.items()}
    suf = {
        "fi": sum(c for w, c in counts.items() if _FI_SUFFIX_RE.match(w)),
        "sv": sum(c for w, c in counts.items() if _SV_SUFFIX_RE.match(w)),
        "en": sum(c for w, c in counts.items() if _EN_SUFFIX_RE.match(w)),
    }
    low = (text or "").lower()
    n_a_umlaut = low.count("ä") + low.count("ö")
    n_ring = low.count("å")
    letters = max(1, sum(1 for ch in low if ch.isalpha()))
    # Diacritics: ä/ö are shared by fi and sv; å is Swedish (and rare Finnish: Åland / old names).
    dia = {"fi": 0.0, "sv": 0.0, "en": 0.0}
    dia["fi"] += 6.0 * n_a_umlaut / letters * 100 / 3
    dia["sv"] += 6.0 * n_ring / letters * 100 / 1.0
    if n_a_umlaut and n_ring == 0:
        dia["fi"] += 1.0
    score = {
        lang: (3.0 * sw[lang] + 0.6 * suf.get(lang, 0)) / n * 10 + dia[lang]
        for lang in ("fi", "en", "sv")
    }
    # Swedish also uses ä/ö: if Swedish stopwords clearly beat Finnish ones, cancel the fi umlaut bonus.
    if sw["sv"] > sw["fi"]:
        score["fi"] -= dia["fi"] * 0.8
    best = max(("en", "fi", "sv"), key=lambda k: (score[k], k == "en"))
    other_hits = sum(c for w, c in counts.items() if w in _OTHER_STOPWORDS)
    if other_hits > sw[best] and other_hits >= 2:
        return "other"
    total_hits = sw["fi"] + sw["en"] + sw["sv"]
    if total_hits < 2 and score[best] < 1.5:
        return "other"
    if sw[best] == 0 and suf.get(best, 0) < 3:
        return "other"
    return best


# --------------------------------------------------------------------------- deadlines

_MONTH_EXACT = {
    1: ("jan", "january", "januari"),
    2: ("feb", "february", "februari"),
    3: ("mar", "march", "mars"),
    4: ("apr", "april"),
    5: ("may", "maj"),
    6: ("jun", "june", "juni"),
    7: ("jul", "july", "juli"),
    8: ("aug", "august", "augusti"),
    9: ("sep", "sept", "september"),
    10: ("oct", "october", "okt", "oktober"),
    11: ("nov", "november"),
    12: ("dec", "december"),
}
_MONTH_LOOKUP = {name: num for num, names in _MONTH_EXACT.items() for name in names}
# Finnish month names are inflected (helmikuuta, helmikuun, ...): match the stem.
_FI_MONTH_STEMS = {
    "tammikuu": 1, "helmikuu": 2, "maaliskuu": 3, "huhtikuu": 4, "toukokuu": 5, "kesäkuu": 6,
    "heinäkuu": 7, "elokuu": 8, "syyskuu": 9, "lokakuu": 10, "marraskuu": 11, "joulukuu": 12,
}
_MONTH_WORD = r"[A-Za-zäöåÄÖÅ]{3,12}"


def _month_from_word(word: str) -> int | None:
    w = word.lower().rstrip(".")
    if w in _MONTH_LOOKUP:
        return _MONTH_LOOKUP[w]
    for stem, num in _FI_MONTH_STEMS.items():
        if w.startswith(stem):
            return num
    return None


_NUM_DATE_RE = re.compile(
    r"(?<![\d.])(?:(?P<y0>\d{4})-(?P<m0>\d{1,2})-(?P<d0>\d{1,2})"
    r"|(?P<d1>\d{1,2})[./](?P<m1>\d{1,2})[./](?P<y1>\d{4})"
    r"|(?P<d2>\d{1,2})\.\s?(?P<m2>\d{1,2})\.(?!\d))"
)
_DMY_WORD_RE = re.compile(
    rf"(?<!\d)(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\.?\s*(?:of\s+)?(?P<mon>{_MONTH_WORD})\.?(?:,?\s*(?P<y>\d{{4}}))?(?!\d)"
)
_MDY_WORD_RE = re.compile(
    rf"\b(?P<mon>{_MONTH_WORD})\.?\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s*(?P<y>\d{{4}}))?(?!\d)"
)


def _resolve(day: int, month: int, year: int | None, today: date) -> date | None:
    if year is not None:
        try:
            return date(year, month, day)
        except ValueError:
            return None
    for y in (today.year, today.year + 1):
        try:
            d = date(y, month, day)
        except ValueError:
            continue
        if d >= today:
            return d
    return None


def _find_dates(segment: str, today: date) -> list[tuple[int, date]]:
    """All (start offset, date) found in ``segment`` in order of position."""
    found: list[tuple[int, date]] = []
    for m in _NUM_DATE_RE.finditer(segment):
        if m.group("y0"):
            d = _resolve(int(m.group("d0")), int(m.group("m0")), int(m.group("y0")), today)
        elif m.group("y1"):
            d = _resolve(int(m.group("d1")), int(m.group("m1")), int(m.group("y1")), today)
        else:
            d = _resolve(int(m.group("d2")), int(m.group("m2")), None, today)
        if d:
            found.append((m.start(), d))
    for rx, order in ((_DMY_WORD_RE, "dmy"), (_MDY_WORD_RE, "mdy")):
        for m in rx.finditer(segment):
            month = _month_from_word(m.group("mon"))
            if not month:
                continue
            y = int(m.group("y")) if m.group("y") else None
            d = _resolve(int(m.group("d")), month, y, today)
            if d and not any(abs(s - m.start()) < 3 for s, _ in found):
                found.append((m.start(), d))
    found.sort(key=lambda t: t[0])
    return found


_DEADLINE_CUES = [
    # (regex, max filler chars between cue and date)
    (r"haku\s+päättyy", 40),
    (r"hakuaika\s+(?:päättyy|loppuu|umpeutuu)", 40),
    (r"hakuaika(?:\s+on)?\s*:?", 40),
    (r"hae\s+viimeistään", 25),
    (r"viimeistään", 25),
    (r"hakemukset?\s+(?:viimeistään|on\s+jätettävä)", 40),
    (r"apply\s+(?:by|before|until)", 25),
    (r"applications?\s+(?:close|must\s+be\s+(?:received|submitted)(?:\s+by)?|are\s+accepted\s+until)", 40),
    (r"(?:application\s+)?deadline(?:\s+(?:is|for\s+applications?\s+is))?", 40),
    (r"closing\s+date", 40),
    (r"last\s+(?:application\s+)?date", 40),
    (r"(?:no\s+later\s+than|submit\s+your\s+application\s+by)", 25),
    (r"sista\s+ansökningsdag(?:en)?", 40),
    (r"ansökningstiden\s+(?:går\s+ut|löper\s+ut)", 40),
    (r"ansök\s+senast", 25),
    (r"senast", 25),
    (r"\bby", 8),
]
_CUE_RES = [(re.compile(c, re.I), w) for c, w in _DEADLINE_CUES]


def extract_deadline(text: str, today: date | None = None) -> str | None:
    """First explicit application deadline in fi/en/sv text as ``YYYY-MM-DD`` (else ``None``).

    Year-less dates ("viimeistään 14.2.") resolve to the next occurrence on or
    after ``today``.
    """
    if not text:
        return None
    today = today or date.today()
    flat = re.sub(r"\s+", " ", text)
    best: tuple[int, date] | None = None
    for rx, filler in _CUE_RES:
        for m in rx.finditer(flat):
            window = flat[m.end() : m.end() + filler + 40]
            dates = _find_dates(window, today)
            if not dates:
                continue
            offset, d = dates[0]
            if offset > filler:
                continue
            # "Hakuaika 1.2.-14.2.2027": take the end of the range.
            if re.match(r"hakuaika", m.group(0), re.I) and len(dates) > 1:
                between = window[offset : dates[1][0]]
                if re.search(r"[-–—]|\bklo\b|\basti\b|\bsaakka\b", between) and dates[1][0] - offset < 20:
                    d = dates[1][1]
            if best is None or m.start() < best[0]:
                best = (m.start(), d)
            break
    return best[1].isoformat() if best else None


# --------------------------------------------------------------------------- rows


def normalize_key(text: str | None) -> str:
    """casefold, drop punctuation (replaced by a space), collapse whitespace."""
    s = unicodedata.normalize("NFKC", text or "").casefold()
    s = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in s)
    return re.sub(r"\s+", " ", s).strip()


def make_doc_id(title: str | None, company: str | None, body: str | None) -> str:
    raw = normalize_key(title) + normalize_key(company) + (body or "")[:500]
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def cap_body(text: str, limit: int = MAX_BODY_CHARS) -> str:
    """Cut to ``limit`` chars on a word boundary."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if not text[limit].isspace():
        sp = max(cut.rfind(" "), cut.rfind("\n"))
        if sp > limit * 0.6:
            cut = cut[:sp]
    return cut.rstrip()


def _opt(value: Any) -> str | None:
    s = re.sub(r"\s+", " ", str(value)).strip() if value is not None else ""
    return s or None


def build_corpus_row(
    *,
    title: str,
    company: str | None,
    location: str | None,
    portal: str,
    url: str,
    posted_date: str | None,
    deadline: str | None,
    body: str,
    language: str | None = None,
) -> dict[str, Any]:
    """CONTRACT.md section 2 row (exact key order). ``body`` is plain text or HTML-free text."""
    body_clean = cap_body(normalize_text(body))
    title_s = _opt(title) or ""
    company_s = _opt(company)
    return {
        "doc_id": make_doc_id(title_s, company_s, body_clean),
        "title": title_s,
        "company": company_s,
        "location": _opt(location),
        "language": language or detect_language(body_clean),
        "portal": portal,
        "url": url,
        "posted_date": posted_date,
        "deadline": deadline,
        "body_clean": body_clean,
    }


def _iso_ok(value: Any) -> bool:
    if value is None:
        return True
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def validate_corpus_row(row: Any) -> list[str]:
    """Return a list of schema errors for ``row`` (empty list == valid)."""
    if not isinstance(row, dict):
        return ["row is not an object"]
    errors: list[str] = []
    if tuple(row.keys()) != CORPUS_KEYS:
        errors.append(f"keys must be exactly {list(CORPUS_KEYS)} in order, got {list(row.keys())}")
    doc_id = row.get("doc_id")
    if not (isinstance(doc_id, str) and re.fullmatch(r"[0-9a-f]{16}", doc_id)):
        errors.append("doc_id must be 16 lowercase hex chars")
    for key in ("title", "portal", "url"):
        if not (isinstance(row.get(key), str) and row[key].strip()):
            errors.append(f"{key} must be a non-empty string")
    for key in ("company", "location"):
        v = row.get(key)
        if v is not None and not isinstance(v, str):
            errors.append(f"{key} must be a string or null")
    if row.get("language") not in LANGUAGES:
        errors.append(f"language must be one of {list(LANGUAGES)}")
    for key in ("posted_date", "deadline"):
        if not _iso_ok(row.get(key)):
            errors.append(f"{key} must be YYYY-MM-DD or null")
    body = row.get("body_clean")
    if not isinstance(body, str) or not body.strip():
        errors.append("body_clean must be a non-empty string")
    elif len(body) > MAX_BODY_CHARS:
        errors.append(f"body_clean longer than {MAX_BODY_CHARS} chars")
    return errors


# --------------------------------------------------------------------------- CLI


def iter_jsonl(paths: Iterable[str]) -> Iterable[dict[str, Any]]:
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except ValueError:
                    yield {}  # counted as invalid by the caller


def merge_shards(paths: list[str], out: str) -> dict[str, int]:
    """Merge JSONL shards: drop invalid rows, de-dupe by doc_id (first wins)."""
    seen: set[str] = set()
    stats = Counter()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for row in iter_jsonl(paths):
            stats["read"] += 1
            if validate_corpus_row(row):
                stats["invalid"] += 1
                continue
            if row["doc_id"] in seen:
                stats["duplicate"] += 1
                continue
            seen.add(row["doc_id"])
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats["written"] += 1
    return dict(stats)


def corpus_stats(paths: list[str]) -> dict[str, Any]:
    rows = [r for r in iter_jsonl(paths) if r]
    lengths = [len(r.get("body_clean") or "") for r in rows]
    langs = Counter(r.get("language") for r in rows)
    return {
        "total_docs": len(rows),
        "language": {k: langs.get(k, 0) for k in LANGUAGES},
        "portal": dict(Counter(r.get("portal") for r in rows).most_common()),
        "median_body_chars": int(statistics.median(lengths)) if lengths else 0,
        "with_deadline": sum(1 for r in rows if r.get("deadline")),
    }


def _expand(patterns: list[str]) -> list[str]:
    out: list[str] = []
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        out.extend(hits or [pat])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Merge corpus shards and print corpus statistics.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge", help="merge shard JSONL files, validate and de-duplicate by doc_id")
    m.add_argument("inputs", nargs="+", help="shard files or globs, e.g. shard_*.jsonl")
    m.add_argument("--out", required=True, help="merged output JSONL")
    s = sub.add_parser("stats", help="print total docs, language split, portal split, median length")
    s.add_argument("inputs", nargs="+", help="corpus JSONL file(s)")
    args = ap.parse_args(argv)
    paths = _expand(args.inputs)
    if args.cmd == "merge":
        st = merge_shards(paths, args.out)
        print(f"merged {len(paths)} files -> {args.out}: {st}")
        return 0
    print(json.dumps(corpus_stats(paths), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
