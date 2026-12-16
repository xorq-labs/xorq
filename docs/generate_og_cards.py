#!/usr/bin/env python3
"""Draw the docs' social preview cards (``images/og-card.png``, ``images/og/*.png``).

Each card is a 1200x630 page in xorq.dev's light design (Cloud paper,
Midnight ink, Archivo and Geist Mono, the red-pen line from the site footer),
written as HTML and photographed with headless Chromium. The sections'
``_metadata.yml`` files point at the PNGs; to add a section, add a card to
``CARDS`` and an ``image:`` line to its metadata.

Fonts come from Google Fonts, so the script needs the network. The PNGs are
committed; run this only when a card's wording or the design changes.

Usage:
    python docs/generate_og_cards.py [--browser PATH]

``--browser`` names a Chromium, Chrome or chrome-headless-shell binary;
otherwise the first of those on PATH is used.
"""

from __future__ import annotations

import argparse
import base64
import html
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import structlog


log = structlog.get_logger()

DOCS = Path(__file__).resolve().parent
IMAGES = DOCS / "images"
WIDTH, HEIGHT = 1200, 630

# (output path relative to images/, section label, headline, blurb)
CARDS = (
    (
        "og-card.png",
        "Open-source docs",
        "Xorq documentation.",
        "The open-source xorq library: quickstart, guides, and API reference.",
    ),
    (
        "og/getting-started.png",
        "Get started",
        "Get started.",
        "Build and run your first Xorq pipeline in under five minutes.",
    ),
    (
        "og/how-to.png",
        "How-to guides",
        "How-to guides.",
        "Install Xorq, connect your warehouse, and cache work so it never runs twice.",
    ),
    (
        "og/tutorials.png",
        "Tutorials",
        "Tutorials.",
        "Step-by-step builds, from core pipelines to ML workflows. Every step a real query.",
    ),
    (
        "og/concepts.png",
        "Concepts",
        "Concepts.",
        "How deferred execution, caching, and lineage make every result traceable.",
    ),
    (
        "og/reference.png",
        "Reference",
        "API reference.",
        "Python API, CLI commands, backends, and the expression format.",
    ),
    (
        "og/claude.png",
        "Claude Code plugin",
        "Xorq for Claude Code.",
        "Drive the Xorq catalog and CLI from Claude Code in plain language.",
    ),
)

FONTS = (
    "https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,100..900"
    "&family=Geist+Mono:wght@400;500&family=Mynerve&display=swap"
)

TEMPLATE = """<!DOCTYPE html>
<html><head><meta charset="utf-8">
<link rel="stylesheet" href="{fonts}">
<style>
  html, body {{ margin: 0; width: {w}px; height: {h}px; overflow: hidden; }}
  body {{
    box-sizing: border-box; padding: 64px 72px 52px; display: grid;
    grid-template-rows: auto 1fr auto; background: #f0faff; color: #05181a;
    font-family: Archivo, "Helvetica Neue", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .top {{ display: flex; align-items: center; gap: 14px; }}
  .top img.mark {{ height: 34px; }}
  .top img.word {{ height: 24px; }}
  .slug {{
    margin-left: 18px; padding-left: 20px; border-left: 1px solid #c7e0e6;
    font-family: "Geist Mono", ui-monospace, monospace; font-size: 19px;
    letter-spacing: .08em; text-transform: uppercase; color: #486b70;
  }}
  .body {{ align-self: center; display: grid; gap: 26px; }}
  h1 {{
    margin: 0; font-size: 92px; line-height: 1; font-weight: 780;
    font-stretch: 116%; letter-spacing: -.03em; text-wrap: balance;
  }}
  p {{ margin: 0; max-width: 900px; font-size: 30px; line-height: 1.35; color: #19393e; }}
  .foot {{
    display: flex; justify-content: space-between; align-items: baseline;
    padding-top: 22px; border-top: 1px solid #c7e0e6;
  }}
  .pen {{ font-family: Mynerve, "Bradley Hand", cursive; font-size: 34px; color: #c82f14; }}
  .url {{ font-family: "Geist Mono", ui-monospace, monospace; font-size: 20px; color: #486b70; }}
</style></head>
<body>
  <div class="top"><img class="mark" src="{mark}" alt=""><img class="word" src="{word}" alt="">
    <span class="slug">{label}</span></div>
  <div class="body"><h1>{headline}</h1><p>{blurb}</p></div>
  <div class="foot"><span class="pen">every number, with its proof.</span>
    <span class="url">xorq.dev/opensource</span></div>
</body></html>
"""


def data_uri(path: Path) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(path.read_bytes()).decode()


def find_browser(explicit: str | None) -> str:
    candidates = (
        explicit,
        *map(
            shutil.which,
            ("chrome-headless-shell", "chromium", "chromium-browser", "google-chrome"),
        ),
    )
    found = next((c for c in candidates if c), None)
    if found is None:
        sys.exit("no Chromium found: pass --browser")
    return found


def render(browser: str, page: Path, out: Path) -> None:
    subprocess.run(
        (
            browser,
            "--headless",
            "--no-sandbox",
            "--hide-scrollbars",
            f"--window-size={WIDTH},{HEIGHT}",
            "--virtual-time-budget=5000",
            f"--screenshot={out}",
            page.as_uri(),
        ),
        check=True,
        capture_output=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--browser", help="Chromium binary to photograph with")
    browser = find_browser(parser.parse_args().browser)
    mark = data_uri(IMAGES / "Xorq_BrandMark_RGB_Midnight.svg")
    word = data_uri(IMAGES / "Xorq_WordMark_RGB_Midnight.svg")
    with tempfile.TemporaryDirectory() as tmp:
        for name, label, headline, blurb in CARDS:
            page = Path(tmp) / (Path(name).stem + ".html")
            page.write_text(
                TEMPLATE.format(
                    fonts=FONTS,
                    w=WIDTH,
                    h=HEIGHT,
                    mark=mark,
                    word=word,
                    label=html.escape(label),
                    headline=html.escape(headline),
                    blurb=html.escape(blurb),
                )
            )
            render(browser, page, IMAGES / name)
            log.info("wrote card", path=f"images/{name}")


if __name__ == "__main__":
    main()
