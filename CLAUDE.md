# CLAUDE.md

## Project Overview

arXiv Digest is a CLI tool for personalized physics paper discovery. It fetches papers from arXiv, scores them using a weighted combination of category boosts, citation counts, and semantic similarity to the user's preference profile, then renders a ranked markdown digest.

## Project Structure

```
main.py              # CLI entry point (click commands: run, fetch, citations, score, digest, feedback, show)
config.yaml          # User configuration (categories, scoring weights, feature flags)
preferences.md       # User preference profile (topics, liked/disliked paper IDs)
arxiv_digest/        # Main Python package
  __init__.py
  db.py              # SQLite persistence (papers, citations, scores, feedback, synthesis tables)
  fetch.py           # arXiv API fetching
  citations.py       # Semantic Scholar citation count fetching
  score.py           # Paper scoring logic
  embed.py           # TF-IDF and sentence-transformer embedders
  digest.py          # Markdown digest rendering
  preferences.py     # preferences.md read/write helpers
data/                # SQLite DB and TF-IDF model cache (gitignored)
```

## Key Conventions

- All user-facing "Scout" references have been renamed to "Digest"
- The HTML comment markers in `preferences.md` use the prefix `arxiv_digest:` — these are machine-managed and must stay in sync with the constants in `arxiv_digest/preferences.py`
- LLM features are all off by default; they require `ANTHROPIC_API_KEY` and are gated by `features.*` flags in `config.yaml`
- SQLite DB lives at `data/papers.db`; do not commit it

## Running the Tool

```bash
python main.py run       # full pipeline
python main.py feedback  # interactive review
```
