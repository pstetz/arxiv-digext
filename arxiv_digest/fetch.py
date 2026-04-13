"""Fetch papers from the arXiv API and store them in the database."""

import json
import time
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

from .db import upsert_paper

ARXIV_API = "https://export.arxiv.org/api/query"
NS = {
    "atom":       "http://www.w3.org/2005/Atom",
    "arxiv":      "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}

# arXiv's published guideline is ≥3 s between requests.
# We use 10 s to stay well clear and avoid any 429s during large fetches.
_PAGE_DELAY = 10.0

# On a 429 we wait progressively longer before retrying.
_RETRY_WAITS = [60, 120, 300]  # seconds: 1 min, 2 min, 5 min


def fetch_category(
    category: str,
    days: int = 1,
    max_results: int = 2000,
) -> list[dict]:
    """
    Fetch papers for a single arXiv category published within the last `days`.

    Pages through results (100 per page) and stops as soon as all papers in
    a page pre-date the cutoff — no wasted requests beyond the window.
    Returns a list of paper dicts (also persisted to the DB).
    """
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    papers: list[dict] = []
    start = 0
    page_size = 100  # arXiv API maximum per request

    while len(papers) < max_results:
        if start > 0:
            time.sleep(_PAGE_DELAY)

        batch = _query_arxiv(category, start=start, max_results=page_size)
        if not batch:
            break

        # Papers are sorted newest-first; stop paging once we pass the cutoff.
        within_window = [p for p in batch if _parse_date(p["published"]) >= cutoff]
        papers.extend(within_window)

        if len(within_window) < len(batch):
            break  # hit the date boundary — remaining pages are all older
        if len(batch) < page_size:
            break  # last page of results

        start += page_size

    for paper in papers:
        upsert_paper(paper)

    return papers


def fetch_all_categories(
    categories: list[str],
    days: int = 1,
    max_per_category: int = 2000,
) -> list[dict]:
    """Fetch papers across all configured categories, deduplicating by arxiv_id."""
    seen: set[str] = set()
    all_papers: list[dict] = []

    for i, cat in enumerate(categories):
        if i > 0:
            time.sleep(_PAGE_DELAY)
        batch = fetch_category(cat, days=days, max_results=max_per_category)
        for paper in batch:
            if paper["arxiv_id"] not in seen:
                seen.add(paper["arxiv_id"])
                all_papers.append(paper)

    return all_papers


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _query_arxiv(category: str, start: int = 0, max_results: int = 100) -> list[dict]:
    params = urllib.parse.urlencode({
        "search_query": f"cat:{category}",
        "start":        start,
        "max_results":  max_results,
        "sortBy":       "submittedDate",
        "sortOrder":    "descending",
    })
    url = f"{ARXIV_API}?{params}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "arxiv-digest/1.0 (github.com/pstetz/arxiv-digest)"},
    )

    for wait in _RETRY_WAITS + [None]:
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return [
                    _parse_entry(e)
                    for e in ET.fromstring(resp.read()).findall("atom:entry", NS)
                ]
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and wait is not None:
                time.sleep(wait)
            else:
                raise

    raise RuntimeError("arXiv API returned 429 after all retries")


def _parse_entry(entry: ET.Element) -> dict:
    def text(tag: str) -> str:
        el = entry.find(tag, NS)
        return el.text.strip() if el is not None and el.text else ""

    arxiv_id = text("atom:id").split("/abs/")[-1].split("v")[0]

    authors = [
        a.findtext("atom:name", default="", namespaces=NS).strip()
        for a in entry.findall("atom:author", NS)
    ]
    categories = [
        c.get("term", "") for c in entry.findall("atom:category", NS)
    ]
    primary = entry.find("arxiv:primary_category", NS)
    primary_category = (
        primary.get("term", categories[0] if categories else "")
        if primary is not None
        else (categories[0] if categories else "")
    )

    return {
        "arxiv_id":         arxiv_id,
        "title":            " ".join(text("atom:title").split()),
        "abstract":         " ".join(text("atom:summary").split()),
        "authors":          json.dumps(authors),
        "categories":       json.dumps(categories),
        "primary_category": primary_category,
        "published":        text("atom:published"),
        "updated":          text("atom:updated"),
        "url":              f"https://arxiv.org/abs/{arxiv_id}",
    }


def _parse_date(date_str: str) -> datetime:
    """Parse ISO 8601 date string to timezone-aware datetime."""
    try:
        dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)
