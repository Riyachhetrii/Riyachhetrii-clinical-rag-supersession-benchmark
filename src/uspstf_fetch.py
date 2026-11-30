"""
uspstf_fetch.py
Downloads the current and the archived (superseded or reaffirmed) USPSTF
Final Recommendation Statement pages for every revision event in
data/events_spec.jsonl and extracts the "Recommendation Summary" table
verbatim. This replaces the secondary-source summaries (AAFP, HCPLive)
used in the Milestone 3 pilot, which was the main data-provenance
limitation reported there.

Text is never paraphrased: each summary-table row is written as
"<Population>: <Recommendation text> (Grade <X>)", where Population,
Recommendation and Grade are the page's own cell contents.

Run on a machine with normal internet access (Google Colab works):
    python main.py fetch
Raw HTML is cached in data/raw_html/ so a re-run does not hit the site
again and every extracted sentence can be traced back to its page.
If a page cannot be fetched or parsed, the text can be pasted by hand
into data/manual_overrides.jsonl (see README, "Manual fallback").
"""
import datetime as dt
import hashlib
import json
import re
import time
from pathlib import Path
from typing import List, Optional, Tuple
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

from .textnorm import missing_phrases, norm

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/124.0 Safari/537.36 (DTSC5525 student research; contact riyachhetri@my.unt.edu)"),
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-US,en;q=0.9",
}
_MONTHS = ("January|February|March|April|May|June|July|August|September|"
           "October|November|December")


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def get_html(url: str, cache_path: Path, retries: int = 3, pause: float = 1.5) -> str:
    """Fetch a page (or read it from the cache)."""
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8")
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=40)
            if r.status_code == 200 and len(r.text) > 2000:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(r.text, encoding="utf-8")
                time.sleep(pause)  # be polite to the site
                return r.text
            last = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            last = str(e)
        time.sleep(pause * (attempt + 1))
    raise RuntimeError(f"could not fetch {url}: {last}")


def _table_headers(table) -> List[str]:
    first = table.find("tr")
    if not first:
        return []
    return [_clean(c.get_text(" ")).lower() for c in first.find_all(["th", "td"])]


def extract_summary(html: str) -> Tuple[str, str]:
    """Return (summary_text, method). Looks for the table whose header row
    contains Population, Recommendation and Grade."""
    soup = BeautifulSoup(html, "html.parser")
    for table in soup.find_all("table"):
        heads = _table_headers(table)
        joined = " ".join(heads)
        if not ("population" in joined and "grade" in joined and "recommendation" in joined):
            continue
        idx_pop = next(i for i, h in enumerate(heads) if "population" in h)
        idx_grade = next(i for i, h in enumerate(heads) if "grade" in h)
        idx_rec = next(i for i, h in enumerate(heads) if "recommendation" in h)
        rows = []
        for tr in table.find_all("tr")[1:]:
            cells = [_clean(c.get_text(" ")) for c in tr.find_all(["th", "td"])]
            if len(cells) <= max(idx_pop, idx_grade, idx_rec):
                continue
            pop, rec, grade = cells[idx_pop], cells[idx_rec], cells[idx_grade]
            if not rec:
                continue
            grade = re.sub(r"(?i)^grade\s*", "", grade).strip()
            rows.append(f"{pop}: {rec} (Grade {grade})" if grade else f"{pop}: {rec}")
        if rows:
            return " ".join(rows), "summary_table"
    # Fallback: text between a "Recommendation Summary" heading and the next heading.
    head = soup.find(lambda t: t.name in ("h2", "h3", "h4") and "recommendation summary" in t.get_text().lower())
    if head:
        parts = []
        for sib in head.find_all_next():
            if sib.name in ("h2", "h3") and sib is not head:
                break
            if sib.name in ("p", "td", "li"):
                parts.append(_clean(sib.get_text(" ")))
        text = _clean(" ".join(parts))
        if text:
            return text[:3000], "heading_fallback"
    return "", "not_found"


def page_title(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    h1 = soup.find("h1")
    return _clean(h1.get_text(" ")) if h1 else _clean(soup.title.get_text() if soup.title else "")


def is_archived(html: str) -> bool:
    """Archived pages carry an "Archived:" title and an out-of-date notice."""
    soup = BeautifulSoup(html, "html.parser")
    title = (soup.title.get_text() if soup.title else "").strip().lower()
    return title.startswith("archived") or "this recommendation is out of date" in html.lower()


def first_date(html: str) -> Optional[str]:
    text = BeautifulSoup(html, "html.parser").get_text(" ")
    m = re.search(rf"({_MONTHS})\s+\d{{1,2}},\s+(\d{{4}})", text)
    return m.group(0) if m else None


def find_archived_url(html: str, base_url: str, year: int) -> Optional[str]:
    """Pick the archived-version link for `year` from the current page."""
    soup = BeautifulSoup(html, "html.parser")
    base_slug = base_url.rstrip("/").split("/")[-1]
    best, best_score = None, 0
    for a in soup.find_all("a", href=True):
        href = urljoin(base_url, a["href"])
        if "/uspstf/recommendation/" not in href or href.rstrip("/").endswith(base_slug):
            continue
        text = _clean(a.get_text(" "))
        score = 0
        if str(year) in href:
            score += 2
        if str(year) in text:
            score += 1
        if score > best_score:
            best, best_score = href.split("#")[0], score
    return best


def load_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def fetch_all(spec_path: Path, out_path: Path, cache_dir: Path,
              overrides_path: Optional[Path] = None) -> list:
    """Fetch every event in the spec and write data/revision_events.jsonl."""
    overrides = {(o["event_id"], o["version"]): o for o in load_jsonl(overrides_path)} if overrides_path else {}
    events = []
    for spec in load_jsonl(spec_path):
        eid = spec["event_id"]
        rec = {k: spec[k] for k in ("event_id", "topic", "issuing_body", "content_changed")}
        rec.update(newer_url=spec["current_url"], older_url=None, newer_text="", older_text="",
                   older_year=spec["older_year"], newer_year=spec["expected_newer_year"],
                   errors=[], retrieved_at=dt.datetime.utcnow().strftime("%Y-%m-%d"))
        try:
            cur_html = get_html(spec["current_url"], cache_dir / f"{eid}__newer.html")
            rec["newer_text"], rec["newer_method"] = extract_summary(cur_html)
            rec["newer_title"] = page_title(cur_html)
            rec["newer_is_archived"] = is_archived(cur_html)
            rec["newer_first_date"] = first_date(cur_html)
            rec["newer_html_sha256"] = hashlib.sha256(cur_html.encode()).hexdigest()[:16]
            old_url = spec.get("older_url_override") or find_archived_url(
                cur_html, spec["current_url"], spec["older_year"])
            rec["older_url"] = old_url
            if old_url:
                old_html = get_html(old_url, cache_dir / f"{eid}__older.html")
                rec["older_text"], rec["older_method"] = extract_summary(old_html)
                rec["older_title"] = page_title(old_html)
                rec["older_is_archived"] = is_archived(old_html)
                rec["older_html_sha256"] = hashlib.sha256(old_html.encode()).hexdigest()[:16]
            else:
                rec["errors"].append(f"no archived link found for {spec['older_year']}")
        except Exception as e:  # keep going; the event will fail validation
            rec["errors"].append(str(e))
        for version in ("older", "newer"):
            o = overrides.get((eid, version))
            if o:
                rec[f"{version}_text"] = o["text"]
                rec[f"{version}_url"] = o.get("url", rec.get(f"{version}_url"))
                rec[f"{version}_method"] = "manual_override"
        rec["source_status"] = "PRIMARY_VERBATIM"
        rec.update(validate_event(rec, spec))
        events.append(rec)
        print(f"  {eid:24s} newer={len(rec['newer_text'].split()):4d}w older={len(rec['older_text'].split()):4d}w "
              f"{'OK' if rec['validation_passed'] else 'FAIL: ' + '; '.join(rec['validation_problems'])}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")
    return events


def validate_event(rec: dict, spec: dict) -> dict:
    """Check that the downloaded text really is the expected pair of
    versions: required phrases present, the newer-only phrase absent from
    the older text, and the archived/current status as expected."""
    problems = list(rec.get("errors", []))
    if not rec.get("newer_text"):
        problems.append("newer text empty")
    if not rec.get("older_text"):
        problems.append("older text empty")
    if rec.get("newer_text"):
        miss = missing_phrases(rec["newer_text"], spec.get("newer_must_contain", []))
        if miss:
            problems.append(f"newer missing {miss}")
        if rec.get("newer_is_archived") and rec.get("newer_method") != "manual_override":
            problems.append("current page is marked archived")
    if rec.get("older_text"):
        miss = missing_phrases(rec["older_text"], spec.get("older_must_contain", []))
        if miss:
            problems.append(f"older missing {miss}")
        bad = [p for p in spec.get("older_must_not_contain", []) if norm(p) in norm(rec["older_text"])]
        if bad:
            problems.append(f"older unexpectedly contains {bad}")
        if rec.get("older_url") and rec.get("older_url") == rec.get("newer_url"):
            problems.append("older and newer URL identical")
        if spec.get("content_changed") and norm(rec["older_text"]) == norm(rec.get("newer_text", "")):
            problems.append("changed event but older and newer text identical (wrong archived page?)")
        if rec.get("older_is_archived") is False and rec.get("older_method") != "manual_override":
            problems.append("older page is not marked archived")
    return {"validation_passed": not problems, "validation_problems": problems}
