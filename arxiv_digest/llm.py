"""LLM integration via the Claude Code CLI (claude -p).

All LLM features in arXiv Digest route through this module.
No ANTHROPIC_API_KEY is required — calls go through the local `claude` CLI,
using whichever Claude Code subscription is already active.
"""

import re
import subprocess
from pathlib import Path

PREFS_PATH = Path(__file__).parent.parent / "preferences.md"
_MODEL_LABEL = "claude-code-cli"


# ---------------------------------------------------------------------------
# Core subprocess wrapper
# ---------------------------------------------------------------------------

def call_claude(prompt: str, timeout: int = 120) -> str:
    """
    Run ``claude -p <prompt>`` and return trimmed stdout.
    Raises RuntimeError if the subprocess exits non-zero.
    """
    result = subprocess.run(
        ["claude", "-p", prompt],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"claude CLI exited {result.returncode}: {result.stderr.strip()}"
        )
    return result.stdout.strip()


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------

def synthesize_paper(title: str, abstract: str, authors: list[str]) -> str:
    """Return a 2-3 sentence expert synthesis of a physics paper."""
    author_str = ", ".join(authors[:3])
    if len(authors) > 3:
        author_str += " et al."
    prompt = (
        "Write a 2-3 sentence synthesis of the following physics paper for an expert audience. "
        "Highlight the key result and its significance. Be concise and precise. "
        "Do not start with 'This paper'.\n\n"
        f"Title: {title}\n"
        f"Authors: {author_str}\n"
        f"Abstract: {abstract}"
    )
    return call_claude(prompt)


# ---------------------------------------------------------------------------
# LLM scoring
# ---------------------------------------------------------------------------

def score_paper_llm(title: str, abstract: str, preferences: dict) -> float:
    """
    Ask Claude to score relevance of a paper against the user's preferences.
    Returns a float in [0.0, 1.0].
    """
    liked_texts = "\n".join(
        f"  - {t}" for t in preferences.get("liked_texts", [])
    )
    disliked_texts = "\n".join(
        f"  - {t}" for t in preferences.get("disliked_texts", [])
    )
    prompt = (
        "Rate how relevant this physics paper is to the user's interests on a scale "
        "from 0.0 to 1.0.\n\n"
        f"User's interests:\n{liked_texts or '  (none listed)'}\n\n"
        f"User wants to avoid:\n{disliked_texts or '  (none listed)'}\n\n"
        f"Paper title: {title}\n"
        f"Abstract: {abstract}\n\n"
        "Reply with ONLY a single decimal number between 0.0 and 1.0. No explanation."
    )
    response = call_claude(prompt)
    try:
        return max(0.0, min(1.0, float(response.strip())))
    except ValueError:
        return 0.5


# ---------------------------------------------------------------------------
# Preference update
# ---------------------------------------------------------------------------

def update_preferences_topics(liked_titles: list[str], disliked_titles: list[str]) -> bool:
    """
    Use Claude to rewrite the Topics I Enjoy / Topics to Avoid sections in
    preferences.md based on recently liked and disliked paper titles.

    The file is split on ``\\n---\\n`` separators:
      part 0 — header/intro
      part 1 — topics sections  ← we rewrite this
      part 2+ — liked/disliked paper lists (machine-managed, untouched)

    Returns True if the file was updated.
    """
    if not PREFS_PATH.exists():
        return False

    text = PREFS_PATH.read_text(encoding="utf-8")
    parts = text.split("\n---\n")
    if len(parts) < 3:
        return False  # unexpected format — leave untouched

    topics_block = parts[1]
    liked = "\n".join(f"  - {t}" for t in liked_titles[:30])
    disliked = "\n".join(f"  - {t}" for t in disliked_titles[:15])

    prompt = (
        "Below is the topics section of a physics paper preference profile. "
        "Based on the recently liked and disliked paper titles provided, rewrite "
        "ONLY the '## Topics I Enjoy' and '## Topics to Avoid' bullet lists to "
        "better reflect the user's demonstrated interests. "
        "Keep the descriptive paragraph under each header. "
        "Keep bullet points starting with '- '. "
        "Output the entire block (both sections, with headers) and nothing else.\n\n"
        f"Current topics block:\n{topics_block}\n\n"
        f"Recently liked paper titles:\n{liked or '  (none)'}\n\n"
        f"Recently disliked paper titles:\n{disliked or '  (none)'}"
    )

    new_topics_block = call_claude(prompt)
    if not new_topics_block.strip():
        return False

    parts[1] = "\n" + new_topics_block.strip() + "\n"
    PREFS_PATH.write_text("\n---\n".join(parts), encoding="utf-8")
    return True
