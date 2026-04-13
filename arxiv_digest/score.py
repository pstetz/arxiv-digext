"""
Score and rank papers using a weighted combination of:
  1. Category boost (configurable per-category multiplier)
  2. Citation score (log-scaled, from Semantic Scholar)
  3. Semantic score (TF-IDF or sentence-transformers cosine similarity)
"""

import math
from datetime import datetime, timezone
from typing import Optional

from .db import (
    get_papers_since,
    get_liked_paper_ids,
    get_disliked_paper_ids,
    get_all_papers_for_embedding,
    upsert_score,
    get_paper,
)
from .embed import get_embedder
from .preferences import load_preferences


def score_papers(cfg: dict, fetch_days: Optional[int] = None) -> list[dict]:
    """
    Score all papers fetched within the configured window and persist scores.

    Returns the papers sorted by total_score descending.
    ``fetch_days`` overrides the value in cfg when provided.
    """
    effective_days = fetch_days if fetch_days is not None else cfg.get("fetch_days", 1)
    scoring_cfg = cfg.get("scoring", {})
    weights = scoring_cfg.get("weights", {})
    w_cat  = float(weights.get("category", 0.15))
    w_cite = float(weights.get("citation", 0.35))
    w_sem  = float(weights.get("semantic", 0.50))
    features = cfg.get("features", {})

    papers = get_papers_since(effective_days)
    if not papers:
        return []

    arxiv_ids = [p["arxiv_id"] for p in papers]

    # ------------------------------------------------------------------
    # 1. Category scores
    # ------------------------------------------------------------------
    category_scores = _compute_category_scores(papers, scoring_cfg)

    # ------------------------------------------------------------------
    # 2. Citation scores
    # ------------------------------------------------------------------
    citation_scores = _compute_citation_scores(papers, scoring_cfg)

    # ------------------------------------------------------------------
    # 3. Semantic scores (TF-IDF or LLM)
    # ------------------------------------------------------------------
    semantic_scores = _compute_semantic_scores(arxiv_ids, cfg, features, papers)

    # ------------------------------------------------------------------
    # 4. Combine and persist
    # ------------------------------------------------------------------
    for paper in papers:
        aid = paper["arxiv_id"]
        c_score  = category_scores.get(aid, 0.0)
        ci_score = citation_scores.get(aid, 0.0)
        s_score  = semantic_scores.get(aid, 0.0)

        total = w_cat * c_score + w_cite * ci_score + w_sem * s_score
        paper["category_score"]  = round(c_score, 4)
        paper["citation_score"]  = round(ci_score, 4)
        paper["semantic_score"]  = round(s_score, 4)
        paper["total_score"]     = round(total, 4)

        upsert_score(aid, c_score, ci_score, s_score, total)

    papers.sort(key=lambda p: p["total_score"], reverse=True)
    return papers


# ---------------------------------------------------------------------------
# Category scoring
# ---------------------------------------------------------------------------

def _compute_category_scores(papers: list[dict], scoring_cfg: dict) -> dict[str, float]:
    boosts: dict[str, float] = scoring_cfg.get("category_boost", {})
    scores = {}
    for p in papers:
        cat = p.get("primary_category", "")
        scores[p["arxiv_id"]] = boosts.get(cat, 0.0)
    return scores


# ---------------------------------------------------------------------------
# Citation scoring
# ---------------------------------------------------------------------------

def _compute_citation_scores(papers: list[dict], scoring_cfg: dict) -> dict[str, float]:
    log_cap = float(scoring_cfg.get("citation_log_cap", 10.0))
    new_days = int(scoring_cfg.get("citation_new_paper_days", 180))

    scores = {}
    for p in papers:
        aid = p["arxiv_id"]
        citation_count = p.get("citation_count") or 0

        # Papers newer than `new_days` get a neutral mid-range score
        # instead of being penalized for zero citations.
        if _is_new_paper(p.get("published", ""), new_days):
            scores[aid] = 0.5
            continue

        if citation_count <= 0:
            scores[aid] = 0.0
            continue

        # log(1 + citations) normalized to [0, 1] against the cap
        raw = math.log1p(citation_count)
        scores[aid] = min(raw / log_cap, 1.0)

    return scores


def _is_new_paper(published: str, new_days: int) -> bool:
    if not published:
        return False
    try:
        dt = datetime.fromisoformat(published.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - dt).days
        return age < new_days
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Semantic scoring
# ---------------------------------------------------------------------------

def _compute_semantic_scores(
    arxiv_ids: list[str],
    cfg: dict,
    features: dict,
    papers: Optional[list] = None,
) -> dict[str, float]:
    # LLM scoring path — replaces TF-IDF when enabled
    if features.get("llm_scoring", False) and papers:
        from .llm import score_paper_llm
        prefs = load_preferences()
        papers_by_id = {p["arxiv_id"]: p for p in papers}
        scores = {}
        for aid in arxiv_ids:
            p = papers_by_id.get(aid, {})
            scores[aid] = score_paper_llm(
                p.get("title", ""), p.get("abstract", ""), prefs
            )
        return scores

    use_st = features.get("sentence_transformers", False)
    embedder = get_embedder(use_sentence_transformers=use_st)

    # Try to load cached model; refit if stale or missing
    loaded = embedder.load()
    all_papers = get_all_papers_for_embedding()

    if not loaded or len(all_papers) > _cached_count(embedder):
        if all_papers:
            embedder.fit(all_papers)
        else:
            return {aid: 0.0 for aid in arxiv_ids}

    # Build preference vector from feedback + preferences.md topics
    prefs = load_preferences()
    liked_ids    = list(set(get_liked_paper_ids() + prefs["liked_ids"]))
    disliked_ids = list(set(get_disliked_paper_ids() + prefs["disliked_ids"]))
    liked_texts  = prefs["liked_texts"]

    pref_vec = embedder.build_preference_vector(
        liked_ids=liked_ids,
        disliked_ids=disliked_ids,
        liked_texts=liked_texts,
    )

    return embedder.score_papers(arxiv_ids, pref_vec)


def _cached_count(embedder) -> int:
    """Return number of papers in the embedder's current index."""
    if hasattr(embedder, "_ids"):
        return len(embedder._ids)
    return 0
