"""Fetch citation counts from the Semantic Scholar API."""

import time
import urllib.request
import urllib.error
import json
from typing import Optional

SS_API = "https://api.semanticscholar.org/graph/v1/paper"
_FIELDS = "citationCount,year"


def fetch_citation_count(arxiv_id: str, rate_limit_delay: float = 1.1) -> Optional[int]:
    """
    Return the citation count for a paper, or None on failure.

    Uses the public Semantic Scholar API (no key required, ~1 req/sec).
    """
    url = f"{SS_API}/arXiv:{arxiv_id}?fields={_FIELDS}"
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "arxiv-digest/0.1 (personal research tool)"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
            return data.get("citationCount")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None  # paper not indexed in S2
        if e.code == 429:
            # Rate limited — back off and return None for now
            time.sleep(10)
            return None
        return None
    except Exception:
        return None


def fetch_citations_batch(
    arxiv_ids: list[str],
    rate_limit_delay: float = 1.1,
    progress_callback=None,
) -> dict[str, Optional[int]]:
    """
    Fetch citation counts for a list of arxiv IDs.

    Returns a dict mapping arxiv_id -> citation_count (or None if unavailable).
    Respects the rate limit with a delay between each request.
    """
    results: dict[str, Optional[int]] = {}
    for i, arxiv_id in enumerate(arxiv_ids):
        if progress_callback:
            progress_callback(i, len(arxiv_ids), arxiv_id)
        results[arxiv_id] = fetch_citation_count(arxiv_id, rate_limit_delay)
        if i < len(arxiv_ids) - 1:
            time.sleep(rate_limit_delay)
    return results
