"""SQLite persistence layer for arXiv Digest."""

import sqlite3
import json
from pathlib import Path
from datetime import datetime
from typing import Optional

DB_PATH = Path(__file__).parent.parent / "data" / "papers.db"


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS papers (
                arxiv_id        TEXT PRIMARY KEY,
                title           TEXT NOT NULL,
                abstract        TEXT NOT NULL,
                authors         TEXT NOT NULL,   -- JSON list
                categories      TEXT NOT NULL,   -- JSON list
                primary_category TEXT NOT NULL,
                published       TEXT NOT NULL,   -- ISO date string
                updated         TEXT NOT NULL,
                url             TEXT NOT NULL,
                fetched_at      TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS citations (
                arxiv_id        TEXT PRIMARY KEY REFERENCES papers(arxiv_id),
                citation_count  INTEGER NOT NULL DEFAULT 0,
                fetched_at      TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS scores (
                arxiv_id        TEXT PRIMARY KEY REFERENCES papers(arxiv_id),
                category_score  REAL NOT NULL DEFAULT 0.0,
                citation_score  REAL NOT NULL DEFAULT 0.0,
                semantic_score  REAL NOT NULL DEFAULT 0.0,
                total_score     REAL NOT NULL DEFAULT 0.0,
                scored_at       TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS feedback (
                arxiv_id        TEXT PRIMARY KEY REFERENCES papers(arxiv_id),
                liked           INTEGER NOT NULL,  -- 1=liked, 0=disliked
                note            TEXT,
                created_at      TEXT NOT NULL
            );

            -- LLM synthesis (populated only when features.llm_synthesis = true)
            CREATE TABLE IF NOT EXISTS synthesis (
                arxiv_id        TEXT PRIMARY KEY REFERENCES papers(arxiv_id),
                summary         TEXT NOT NULL,
                model           TEXT NOT NULL,
                created_at      TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_papers_published
                ON papers(published);
            CREATE INDEX IF NOT EXISTS idx_papers_category
                ON papers(primary_category);
            CREATE INDEX IF NOT EXISTS idx_scores_total
                ON scores(total_score DESC);
        """)


# ---------------------------------------------------------------------------
# Papers
# ---------------------------------------------------------------------------

def upsert_paper(paper: dict) -> None:
    now = datetime.utcnow().isoformat()
    with get_conn() as conn:
        conn.execute("""
            INSERT INTO papers
                (arxiv_id, title, abstract, authors, categories,
                 primary_category, published, updated, url, fetched_at)
            VALUES
                (:arxiv_id, :title, :abstract, :authors, :categories,
                 :primary_category, :published, :updated, :url, :fetched_at)
            ON CONFLICT(arxiv_id) DO UPDATE SET
                title            = excluded.title,
                abstract         = excluded.abstract,
                authors          = excluded.authors,
                categories       = excluded.categories,
                primary_category = excluded.primary_category,
                updated          = excluded.updated,
                fetched_at       = excluded.fetched_at
        """, {**paper, "fetched_at": paper.get("fetched_at", now)})


def get_paper(arxiv_id: str) -> Optional[dict]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM papers WHERE arxiv_id = ?", (arxiv_id,)
        ).fetchone()
        return _row_to_dict(row) if row else None


def get_papers_since(days: int) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute("""
            SELECT p.*, c.citation_count, s.total_score,
                   s.category_score, s.citation_score, s.semantic_score,
                   f.liked
            FROM papers p
            LEFT JOIN citations c ON p.arxiv_id = c.arxiv_id
            LEFT JOIN scores    s ON p.arxiv_id = s.arxiv_id
            LEFT JOIN feedback  f ON p.arxiv_id = f.arxiv_id
            WHERE p.published >= date('now', ? || ' days')
            ORDER BY COALESCE(s.total_score, 0) DESC
        """, (f"-{days}",)).fetchall()
        return [_row_to_dict(r) for r in rows]


def get_all_papers_for_embedding() -> list[dict]:
    """Return id + abstract for all papers (used to fit TF-IDF)."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT arxiv_id, abstract FROM papers"
        ).fetchall()
        return [dict(r) for r in rows]


def get_liked_paper_ids() -> list[str]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT arxiv_id FROM feedback WHERE liked = 1"
        ).fetchall()
        return [r["arxiv_id"] for r in rows]


def get_disliked_paper_ids() -> list[str]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT arxiv_id FROM feedback WHERE liked = 0"
        ).fetchall()
        return [r["arxiv_id"] for r in rows]


# ---------------------------------------------------------------------------
# Citations
# ---------------------------------------------------------------------------

def upsert_citation(arxiv_id: str, citation_count: int) -> None:
    now = datetime.utcnow().isoformat()
    with get_conn() as conn:
        conn.execute("""
            INSERT INTO citations (arxiv_id, citation_count, fetched_at)
            VALUES (?, ?, ?)
            ON CONFLICT(arxiv_id) DO UPDATE SET
                citation_count = excluded.citation_count,
                fetched_at     = excluded.fetched_at
        """, (arxiv_id, citation_count, now))


def get_papers_needing_citations(min_age_days: int) -> list[str]:
    """Return arxiv_ids that are old enough but have no citation data yet."""
    with get_conn() as conn:
        rows = conn.execute("""
            SELECT p.arxiv_id FROM papers p
            LEFT JOIN citations c ON p.arxiv_id = c.arxiv_id
            WHERE c.arxiv_id IS NULL
              AND p.published <= date('now', ? || ' days')
        """, (f"-{min_age_days}",)).fetchall()
        return [r["arxiv_id"] for r in rows]


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------

def upsert_score(arxiv_id: str, category: float, citation: float,
                 semantic: float, total: float) -> None:
    now = datetime.utcnow().isoformat()
    with get_conn() as conn:
        conn.execute("""
            INSERT INTO scores
                (arxiv_id, category_score, citation_score,
                 semantic_score, total_score, scored_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(arxiv_id) DO UPDATE SET
                category_score = excluded.category_score,
                citation_score = excluded.citation_score,
                semantic_score = excluded.semantic_score,
                total_score    = excluded.total_score,
                scored_at      = excluded.scored_at
        """, (arxiv_id, category, citation, semantic, total, now))


# ---------------------------------------------------------------------------
# Feedback
# ---------------------------------------------------------------------------

def upsert_feedback(arxiv_id: str, liked: bool, note: str = "") -> None:
    now = datetime.utcnow().isoformat()
    with get_conn() as conn:
        conn.execute("""
            INSERT INTO feedback (arxiv_id, liked, note, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(arxiv_id) DO UPDATE SET
                liked      = excluded.liked,
                note       = excluded.note,
                created_at = excluded.created_at
        """, (arxiv_id, int(liked), note, now))


def get_unfeedback_papers(days: int = 7) -> list[dict]:
    """Recent papers that haven't been given feedback yet."""
    with get_conn() as conn:
        rows = conn.execute("""
            SELECT p.arxiv_id, p.title, p.abstract, p.primary_category,
                   p.published, COALESCE(s.total_score, 0) AS total_score
            FROM papers p
            LEFT JOIN feedback f ON p.arxiv_id = f.arxiv_id
            LEFT JOIN scores   s ON p.arxiv_id = s.arxiv_id
            WHERE f.arxiv_id IS NULL
              AND p.published >= date('now', ? || ' days')
            ORDER BY COALESCE(s.total_score, 0) DESC
        """, (f"-{days}",)).fetchall()
        return [_row_to_dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Synthesis (LLM)
# ---------------------------------------------------------------------------

def upsert_synthesis(arxiv_id: str, summary: str, model: str) -> None:
    now = datetime.utcnow().isoformat()
    with get_conn() as conn:
        conn.execute("""
            INSERT INTO synthesis (arxiv_id, summary, model, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(arxiv_id) DO UPDATE SET
                summary    = excluded.summary,
                model      = excluded.model,
                created_at = excluded.created_at
        """, (arxiv_id, summary, model, now))


def get_synthesis(arxiv_id: str) -> Optional[str]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT summary FROM synthesis WHERE arxiv_id = ?", (arxiv_id,)
        ).fetchone()
        return row["summary"] if row else None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    for key in ("authors", "categories"):
        if key in d and isinstance(d[key], str):
            try:
                d[key] = json.loads(d[key])
            except (json.JSONDecodeError, TypeError):
                pass
    return d
