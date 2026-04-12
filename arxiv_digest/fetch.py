"""Fetch papers from the arXiv API and store them in the database."""

import json
import time
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Iterator

from .db import upsert_paper

ARXIV_API = "http://export.arxiv.org/api/query"
NS = {
    "atom":   "http://www.w3.org/2005/Atom",
    "arxiv":  "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}
# Polite delay between paginated requests
_PAGE_DELAY = 3.0


def fetch_category(
    category: str,
    days: int = 1,
    max_results: int = 100,
) -> list[dict]:
    """
    Fetch recent papers for a single arXiv category.

    Returns a list of paper dicts (also persisted to the DB).
    """
    papers = []
    start = 0
    page_size = min(max_results, 100)

    while len(papers) < max_results:
        batch = _query_arxiv(category, start=start, max_results=page_size)
        if not batch:
            break
        papers.extend(batch)
        if len(batch) < page_size:
            break  # no more pages
        start += page_size
        if len(papers) < max_results:
            time.sleep(_PAGE_DELAY)

    # Filter to papers published within `days` window
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    recent = [p for p in papers if _parse_date(p["published"]) >= cutoff]

    for paper in recent:
        upsert_paper(paper)

    return recent


def fetch_all_categories(
    categories: list[str],
    days: int = 1,
    max_per_category: int = 100,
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
        "start": start,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    })
    url = f"{ARXIV_API}?{params}"

    with urllib.request.urlopen(url, timeout=30) as resp:
        xml_bytes = resp.read()

    root = ET.fromstring(xml_bytes)
    return [_parse_entry(entry) for entry in root.findall("atom:entry", NS)]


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
        c.get("term", "")
        for c in entry.findall("atom:category", NS)
    ]
    primary = entry.find("arxiv:primary_category", NS)
    primary_category = primary.get("term", categories[0] if categories else "") if primary is not None else (categories[0] if categories else "")

    return {
        "arxiv_id":        arxiv_id,
        "title":           " ".join(text("atom:title").split()),
        "abstract":        " ".join(text("atom:summary").split()),
        "authors":         json.dumps(authors),
        "categories":      json.dumps(categories),
        "primary_category": primary_category,
        "published":       text("atom:published"),
        "updated":         text("atom:updated"),
        "url":             f"https://arxiv.org/abs/{arxiv_id}",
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
