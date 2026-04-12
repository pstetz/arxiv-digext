# arXiv Digest

Personalized physics paper discovery. Fetches recent papers from arXiv, scores them against your preferences, and produces a ranked markdown digest.

## Features

- Fetches papers from configurable arXiv categories
- Scores papers using a weighted combination of:
  - **Category boost** — priority multipliers for preferred categories
  - **Citation count** — log-scaled signal from Semantic Scholar
  - **Semantic similarity** — TF-IDF cosine similarity to your preference profile (or sentence-transformers for denser embeddings)
- Interactive feedback loop to like/dislike papers and improve future rankings
- Outputs a ranked `digest.md` grouped by category

## Setup

```bash
pip install -r requirements.txt
```

Edit `config.yaml` to set your arXiv categories and scoring weights. Edit `preferences.md` to describe topics you enjoy and topics to avoid.

## Usage

```bash
# Full pipeline: fetch → citations → score → digest
python main.py run

# Individual steps
python main.py fetch        # fetch new papers from arXiv
python main.py citations    # pull citation counts (Semantic Scholar)
python main.py score        # score and rank stored papers
python main.py digest       # render digest.md from scored papers

# Review papers and record feedback
python main.py feedback

# Show details for a specific paper
python main.py show <arxiv_id>
```

## Configuration

`config.yaml` controls categories, fetch window, scoring weights, and optional features:

| Feature | Config key | Notes |
|---|---|---|
| Sentence-transformers embeddings | `features.sentence_transformers` | ~90 MB model download |
| LLM paper synthesis | `features.llm_synthesis` | Requires `ANTHROPIC_API_KEY` |
| LLM scoring | `features.llm_scoring` | Requires `ANTHROPIC_API_KEY` |
| LLM preference update | `features.llm_preference_update` | Requires `ANTHROPIC_API_KEY` |

## Data

Papers and scores are stored in `data/papers.db` (SQLite). Liked/disliked paper IDs are tracked in `preferences.md`.
