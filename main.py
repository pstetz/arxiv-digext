#!/usr/bin/env python3
"""
arXiv Digest — personalized physics paper discovery.

Usage:
    python main.py run           # fetch + citations + score + digest
    python main.py fetch         # fetch new papers from arXiv
    python main.py citations     # pull citation counts for older papers
    python main.py score         # score and rank stored papers
    python main.py digest        # render digest.md from scored papers
    python main.py feedback      # interactive feedback loop
    python main.py show <id>     # show details for a specific paper
"""

import sys
import time
import yaml
import click
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box
from rich.progress import track

from arxiv_digest.db import (
    init_db,
    get_papers_since,
    get_unfeedback_papers,
    upsert_feedback,
)
from arxiv_digest.fetch import fetch_all_categories
from arxiv_digest.citations import fetch_citations_batch
from arxiv_digest.score import score_papers
from arxiv_digest.digest import render_digest
from arxiv_digest.preferences import add_liked_paper, add_disliked_paper
from arxiv_digest.db import get_papers_needing_citations, upsert_citation

console = Console()
CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config() -> dict:
    if not CONFIG_PATH.exists():
        console.print("[red]config.yaml not found.[/red]")
        sys.exit(1)
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@click.group()
def cli():
    """arXiv Digest — personalized physics paper discovery."""
    init_db()


@cli.command()
@click.pass_context
def run(ctx):
    """Fetch papers, pull citations, score, and write digest. Full pipeline."""
    cfg = load_config()
    ctx.invoke(fetch)
    ctx.invoke(citations)
    ctx.invoke(score)
    ctx.invoke(digest)


# ---------------------------------------------------------------------------
# fetch
# ---------------------------------------------------------------------------

@cli.command()
def fetch():
    """Fetch recent papers from arXiv for configured categories."""
    cfg = load_config()
    categories = cfg.get("categories", [])
    days = cfg.get("fetch_days", 1)
    max_per = cfg.get("fetch_max_per_category", 100)

    if not categories:
        console.print("[yellow]No categories configured in config.yaml.[/yellow]")
        return

    console.print(
        f"[bold]Fetching papers[/bold] from arXiv "
        f"(categories: {', '.join(categories)}, last {days} day(s))"
    )

    papers = fetch_all_categories(categories, days=days, max_per_category=max_per)
    console.print(f"[green]✓[/green] Fetched [bold]{len(papers)}[/bold] papers.")


# ---------------------------------------------------------------------------
# citations
# ---------------------------------------------------------------------------

@cli.command()
def citations():
    """Fetch citation counts from Semantic Scholar for eligible papers."""
    cfg = load_config()
    ss_cfg = cfg.get("semantic_scholar", {})

    if not ss_cfg.get("enabled", True):
        console.print("[yellow]Semantic Scholar disabled in config.[/yellow]")
        return

    min_age = ss_cfg.get("min_age_days", 30)
    delay   = float(ss_cfg.get("rate_limit_delay", 1.1))

    ids_needing = get_papers_needing_citations(min_age)
    if not ids_needing:
        console.print("[dim]No papers need citation data.[/dim]")
        return

    console.print(
        f"[bold]Fetching citations[/bold] for {len(ids_needing)} papers "
        f"(~{len(ids_needing) * delay:.0f}s at rate limit)"
    )

    def progress_cb(i, total, arxiv_id):
        if i % 10 == 0:
            console.print(f"  [{i}/{total}] {arxiv_id}", end="\r")

    results = fetch_citations_batch(ids_needing, rate_limit_delay=delay,
                                    progress_callback=progress_cb)

    saved = 0
    for arxiv_id, count in results.items():
        if count is not None:
            upsert_citation(arxiv_id, count)
            saved += 1

    console.print(
        f"\n[green]✓[/green] Saved citation counts for [bold]{saved}[/bold] papers."
    )


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------

@cli.command()
def score():
    """Score and rank papers using category, citation, and semantic signals."""
    cfg = load_config()

    console.print("[bold]Scoring papers…[/bold]")
    papers = score_papers(cfg)

    if not papers:
        console.print("[yellow]No papers to score.[/yellow]")
        return

    console.print(f"[green]✓[/green] Scored [bold]{len(papers)}[/bold] papers.")
    _print_top_papers(papers[:10])


# ---------------------------------------------------------------------------
# digest
# ---------------------------------------------------------------------------

@cli.command()
def digest():
    """Render the ranked digest to digest.md."""
    cfg = load_config()
    fetch_days = cfg.get("fetch_days", 1)
    papers = get_papers_since(fetch_days)

    if not papers:
        console.print("[yellow]No papers found. Run `fetch` first.[/yellow]")
        return

    papers.sort(key=lambda p: p.get("total_score") or 0.0, reverse=True)
    output_file = cfg.get("digest", {}).get("output_file", "digest.md")
    render_digest(papers, cfg)
    console.print(f"[green]✓[/green] Digest written to [bold]{output_file}[/bold]")


# ---------------------------------------------------------------------------
# feedback
# ---------------------------------------------------------------------------

@cli.command()
@click.option("--days", default=7, show_default=True,
              help="How many days back to look for unfeedback papers.")
def feedback(days):
    """
    Interactively review recent papers and record your feedback.

    Liked papers are added to preferences.md automatically.
    """
    papers = get_unfeedback_papers(days=days)

    if not papers:
        console.print("[green]All recent papers have feedback — nothing to review.[/green]")
        return

    console.print(
        f"\n[bold]Feedback mode[/bold] — {len(papers)} papers to review\n"
        "[dim](l)ike  (d)islike  (s)kip  (q)uit[/dim]\n"
    )

    liked = disliked = skipped = 0

    for i, p in enumerate(papers, 1):
        aid     = p["arxiv_id"]
        title   = p.get("title", "")
        cat     = p.get("primary_category", "")
        pub     = (p.get("published") or "")[:10]
        score   = p.get("total_score", 0.0)
        abstract = p.get("abstract", "")

        snippet = abstract[:400].rsplit(" ", 1)[0] + "…" if len(abstract) > 400 else abstract

        console.print(Panel(
            f"[bold]{title}[/bold]\n"
            f"[dim]{cat} · {pub} · score={score:.3f}[/dim]\n\n"
            f"{snippet}\n\n"
            f"[link=https://arxiv.org/abs/{aid}]https://arxiv.org/abs/{aid}[/link]",
            title=f"[{i}/{len(papers)}] {aid}",
            border_style="blue",
        ))

        while True:
            choice = console.input("[bold]> [/bold]").strip().lower()
            if choice in ("l", "like", "y", "yes"):
                upsert_feedback(aid, liked=True)
                add_liked_paper(aid)
                console.print("[green]  ✓ Liked[/green]")
                liked += 1
                break
            elif choice in ("d", "dislike", "n", "no"):
                upsert_feedback(aid, liked=False)
                add_disliked_paper(aid)
                console.print("[red]  ✗ Disliked[/red]")
                disliked += 1
                break
            elif choice in ("s", "skip", ""):
                console.print("[dim]  Skipped[/dim]")
                skipped += 1
                break
            elif choice in ("q", "quit", "exit"):
                console.print("\n[dim]Exiting feedback mode.[/dim]")
                _print_feedback_summary(liked, disliked, skipped)
                return
            else:
                console.print("[dim](l)ike  (d)islike  (s)kip  (q)uit[/dim]")

        console.print()

    _print_feedback_summary(liked, disliked, skipped)


def _print_feedback_summary(liked: int, disliked: int, skipped: int) -> None:
    console.print(
        f"\n[bold]Feedback complete:[/bold] "
        f"[green]{liked} liked[/green]  "
        f"[red]{disliked} disliked[/red]  "
        f"[dim]{skipped} skipped[/dim]"
    )
    if liked or disliked:
        console.print(
            "[dim]Run [bold]score[/bold] again to refresh rankings with your feedback.[/dim]"
        )


# ---------------------------------------------------------------------------
# show
# ---------------------------------------------------------------------------

@cli.command()
@click.argument("arxiv_id")
def show(arxiv_id):
    """Show full details for a paper by its arXiv ID."""
    from arxiv_digest.db import get_paper, get_synthesis
    p = get_paper(arxiv_id)
    if not p:
        console.print(f"[red]Paper {arxiv_id} not found in database.[/red]")
        return

    authors = p.get("authors", [])
    if isinstance(authors, str):
        import json
        try:
            authors = json.loads(authors)
        except Exception:
            authors = [authors]

    synthesis = get_synthesis(arxiv_id)

    console.print(Panel(
        f"[bold]{p['title']}[/bold]\n\n"
        f"[dim]Authors:[/dim] {', '.join(authors)}\n"
        f"[dim]Category:[/dim] {p.get('primary_category')} "
        f"· [dim]Published:[/dim] {(p.get('published') or '')[:10]}\n"
        f"[dim]URL:[/dim] {p.get('url')}\n\n"
        f"[bold]Abstract[/bold]\n{p.get('abstract', '')}"
        + (f"\n\n[bold]LLM Synthesis[/bold]\n{synthesis}" if synthesis else ""),
        title=arxiv_id,
        border_style="cyan",
    ))

    scores_line = (
        f"total={p.get('total_score', '?')}  "
        f"cat={p.get('category_score', '?')}  "
        f"cite={p.get('citation_score', '?')}  "
        f"sem={p.get('semantic_score', '?')}  "
        f"citations={p.get('citation_count', '?')}"
    )
    console.print(f"[dim]{scores_line}[/dim]")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _print_top_papers(papers: list[dict]) -> None:
    table = Table(box=box.SIMPLE, show_header=True, header_style="bold")
    table.add_column("ID", style="dim", width=20)
    table.add_column("Category", width=10)
    table.add_column("Score", justify="right", width=6)
    table.add_column("Title")

    for p in papers:
        table.add_row(
            p["arxiv_id"],
            p.get("primary_category", ""),
            f"{p.get('total_score', 0.0):.3f}",
            (p.get("title") or "")[:70],
        )

    console.print(table)


if __name__ == "__main__":
    cli()
