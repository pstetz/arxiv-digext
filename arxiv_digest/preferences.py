"""
Read and write preferences.md.

The file uses HTML comment markers to delimit machine-managed sections
(liked/disliked paper lists) while leaving everything else human-editable.
"""

import re
from pathlib import Path

PREFS_PATH = Path(__file__).parent.parent / "preferences.md"

_LIKED_START    = "<!-- arxiv_digest: liked_papers_start -->"
_LIKED_END      = "<!-- arxiv_digest: liked_papers_end -->"
_DISLIKED_START = "<!-- arxiv_digest: disliked_papers_start -->"
_DISLIKED_END   = "<!-- arxiv_digest: disliked_papers_end -->"


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def load_preferences() -> dict:
    """
    Parse preferences.md and return a dict with:
        liked_ids       list[str]  — arxiv IDs from liked section
        disliked_ids    list[str]  — arxiv IDs from disliked section
        liked_texts     list[str]  — free-text topic lines from "Topics I Enjoy"
        disliked_texts  list[str]  — free-text lines from "Topics to Avoid"
    """
    if not PREFS_PATH.exists():
        return _empty_prefs()

    text = PREFS_PATH.read_text(encoding="utf-8")

    return {
        "liked_ids":      _extract_ids_from_section(text, _LIKED_START, _LIKED_END),
        "disliked_ids":   _extract_ids_from_section(text, _DISLIKED_START, _DISLIKED_END),
        "liked_texts":    _extract_topic_lines(text, "## Topics I Enjoy"),
        "disliked_texts": _extract_topic_lines(text, "## Topics to Avoid"),
    }


def _empty_prefs() -> dict:
    return {
        "liked_ids": [],
        "disliked_ids": [],
        "liked_texts": [],
        "disliked_texts": [],
    }


def _extract_ids_from_section(text: str, start_marker: str, end_marker: str) -> list[str]:
    """Extract arxiv IDs listed between two comment markers."""
    pattern = re.escape(start_marker) + r"(.*?)" + re.escape(end_marker)
    match = re.search(pattern, text, re.DOTALL)
    if not match:
        return []

    ids = []
    for line in match.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith("<!--"):
            continue
        # Expect: `- ARXIV_ID — optional note` or `- ARXIV_ID`
        m = re.match(r"^-\s+([\w./\-]+)", line)
        if m:
            ids.append(m.group(1).strip())
    return ids


def _extract_topic_lines(text: str, section_header: str) -> list[str]:
    """Extract bullet lines under a given ## section heading."""
    lines = text.splitlines()
    in_section = False
    topics = []

    for line in lines:
        stripped = line.strip()
        if stripped == section_header:
            in_section = True
            continue
        if in_section:
            if stripped.startswith("## "):
                break  # next section
            if stripped.startswith("- ") or stripped.startswith("* "):
                topics.append(stripped.lstrip("-* ").strip())

    return topics


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def add_liked_paper(arxiv_id: str, note: str = "") -> None:
    """Append an arxiv_id to the liked papers section."""
    _add_paper_to_section(arxiv_id, note, _LIKED_START, _LIKED_END)


def add_disliked_paper(arxiv_id: str, note: str = "") -> None:
    """Append an arxiv_id to the disliked papers section."""
    _add_paper_to_section(arxiv_id, note, _DISLIKED_START, _DISLIKED_END)


def remove_paper(arxiv_id: str) -> None:
    """Remove an arxiv_id from both liked and disliked sections."""
    for start, end in [(_LIKED_START, _LIKED_END), (_DISLIKED_START, _DISLIKED_END)]:
        _remove_id_from_section(arxiv_id, start, end)


def _add_paper_to_section(
    arxiv_id: str,
    note: str,
    start_marker: str,
    end_marker: str,
) -> None:
    if not PREFS_PATH.exists():
        return

    text = PREFS_PATH.read_text(encoding="utf-8")

    # Check it's not already there
    existing = _extract_ids_from_section(text, start_marker, end_marker)
    if arxiv_id in existing:
        return

    entry = f"- {arxiv_id}"
    if note:
        entry += f" — {note}"
    entry += "\n"

    # Insert before the end marker
    text = text.replace(end_marker, entry + end_marker)
    PREFS_PATH.write_text(text, encoding="utf-8")


def _remove_id_from_section(
    arxiv_id: str,
    start_marker: str,
    end_marker: str,
) -> None:
    if not PREFS_PATH.exists():
        return

    text = PREFS_PATH.read_text(encoding="utf-8")
    pattern = re.escape(start_marker) + r"(.*?)" + re.escape(end_marker)
    match = re.search(pattern, text, re.DOTALL)
    if not match:
        return

    inner = match.group(1)
    new_inner_lines = [
        line for line in inner.splitlines(keepends=True)
        if arxiv_id not in line
    ]
    new_inner = "".join(new_inner_lines)
    text = text[:match.start(1)] + new_inner + text[match.end(1):]
    PREFS_PATH.write_text(text, encoding="utf-8")
