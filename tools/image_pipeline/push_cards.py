#!/usr/bin/env python3
"""Publish a set of greeting cards and postcards from one list. Dry run unless --publish.

  push_cards.py --site sveta cards.json             make the files, show what would change
  push_cards.py --site sveta cards.json --publish   the same, then publish
  push_cards.py --example                           print a sample list

For each card it makes the website picture and the viewing PDF (card_view.py for a 5x7 greeting
card, postcard_view.py for a 4x6 postcard), then runs push_painting.py. The whole set goes through
a dry run first, and nothing is published if any card fails it. A run that stopped half-way can be
repeated: rows are matched by title and kind, and unchanged pictures stay as they are.

Fields of a card:
  kind         "greeting" or "postcard"                                             required
  title        as on the site                                                       required
  from         greeting: the card builder's folded.png                              required
               postcard: the postcard builder's folder with front.png and back.png
  orientation  "portrait" or "landscape"                                            required
  price        a number                                                             required
  set          postcard: its section and place, "Toronto:1" ("" = no section)       postcard only
  description, title_ru, description_ru, medium, size, slug                         optional

A field left out keeps what the sheet has. Run with the pipeline's .venv python.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "scripts"))
import site_config  # noqa: E402

REQUIRED = ("kind", "title", "from", "orientation", "price")
OPTIONAL = ("description", "title_ru", "description_ru", "medium", "size", "slug")
EXAMPLE = [
    {"kind": "greeting", "title": "Cardinal", "from": "~/cards/previews/cardinal-folded.png",
     "orientation": "portrait", "price": 8, "medium": "watercolor",
     "description": "English text.", "title_ru": "Кардинал", "description_ru": "Русский текст."},
    {"kind": "postcard", "title": "Downtown", "from": "~/cards/downtown-postcard",
     "orientation": "portrait", "price": 6, "set": "Toronto:1"},
]


def problems(cards) -> list[str]:
    if not isinstance(cards, list) or not cards:
        return ["the file must hold a list of cards (see --example)"]
    out, seen = [], set()
    for n, c in enumerate(cards, 1):
        if not isinstance(c, dict):
            out.append(f"card {n}: not an object")
            continue
        name = f"card {n} ({c.get('title', '?')})"
        out += [f"{name}: no {k}" for k in REQUIRED if c.get(k) in (None, "")]
        out += [f"{name}: unknown field {k!r}" for k in c if k not in REQUIRED + OPTIONAL + ("set",)]
        if c.get("kind") not in ("greeting", "postcard"):
            out.append(f"{name}: kind must be greeting or postcard")
        if c.get("orientation") not in ("portrait", "landscape"):
            out.append(f"{name}: orientation must be portrait or landscape")
        if c.get("kind") == "postcard" and "set" not in c:
            out.append(f'{name}: a postcard needs "set" ("Toronto:1", or "" for none)')
        if c.get("kind") == "greeting" and "set" in c:
            out.append(f"{name}: only postcards have a set")
        if "/" in str(c.get("title", "")):
            out.append(f"{name}: no / in a title")
        src = Path(str(c.get("from", ""))).expanduser()
        need = [src / "front.png", src / "back.png"] if c.get("kind") == "postcard" else [src]
        out += [f"{name}: no file {f}" for f in need if not f.is_file()]
        key = (c.get("kind"), str(c.get("title", "")).strip().lower())
        if key in seen:
            out.append(f"{name}: listed twice")
        seen.add(key)
    return out


def run(*cmd) -> subprocess.CompletedProcess:
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, cwd=HERE,
                          stdin=subprocess.DEVNULL)


def make_files(card: dict, out: Path, artist: str) -> tuple[Path, Path]:
    """(website picture, viewing PDF) of one card."""
    out.mkdir(parents=True, exist_ok=True)
    src, title = Path(card["from"]).expanduser(), card["title"]
    picture, pdf = out / f"{title}.jpeg", out / "card.pdf"
    if card["kind"] == "greeting":
        r = run(sys.executable, "card_view.py", src, out, "--title", title, "--slug", "card",
                "--orientation", card["orientation"], "--artist", artist)
    else:
        from PIL import Image
        Image.open(src / "front.png").convert("RGB").save(picture, quality=95, subsampling=0)
        r = run(sys.executable, "postcard_view.py", src, pdf, "--title", title, "--artist", artist)
    if r.returncode:
        sys.exit(f"{title}: could not make the files\n{r.stderr[-800:]}")
    return picture, pdf


def push(site: str, card: dict, picture: Path, pdf: Path, dry: bool) -> subprocess.CompletedProcess:
    collection = "Greeting cards" if card["kind"] == "greeting" else ",".join(filter(None, ["Postcards", card["set"]]))
    cmd = [sys.executable, "-W", "ignore", "push_painting.py", "--site", site, picture, "--title", card["title"],
           "--price", card["price"], "--orientation", card["orientation"], "--collection", collection, "--pdf", pdf]
    for k in OPTIONAL:
        if card.get(k) not in (None, ""):
            cmd += [f"--{k.replace('_', '-')}", card[k]]
    return run(*cmd, *(["--dry-run"] if dry else []))


def main() -> int:
    if "--example" in sys.argv[1:]:
        print(json.dumps(EXAMPLE, ensure_ascii=False, indent=2))
        return 0
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    site_config.add_site_arg(p)
    p.add_argument("cards", type=Path, help="JSON list of cards")
    p.add_argument("--publish", action="store_true", help="publish after a clean dry run of the whole set")
    p.add_argument("--out", type=Path, help="keep the made pictures and PDFs here (default: a temporary folder)")
    p.add_argument("--example", action="store_true", help="print a sample list and exit")
    args = p.parse_args()
    site_config.require(args.site, "sheetId", "sheetTab", "driveFolder")
    print(site_config.describe(args.site))

    cards = json.loads(args.cards.read_text(encoding="utf-8"))
    bad = problems(cards)
    if bad:
        sys.exit("\n".join(bad))

    artist = site_config.load(args.site)["site"]["artist"]["name"]
    out = (args.out or Path(tempfile.mkdtemp(prefix="cards-"))).resolve()
    made = [make_files(c, out / f"{n:02d}-{c['kind']}", artist) for n, c in enumerate(cards, 1)]
    print(f"files:          {out}")

    for dry in ([True, False] if args.publish else [True]):
        print(f"\n{'DRY RUN' if dry else 'PUBLISHING'}: {len(cards)} card(s)")
        failed = 0
        for card, (picture, pdf) in zip(cards, made):
            r = push(args.site, card, picture, pdf, dry)
            print(f"\n== {card['title']} ({card['kind']})")
            print("\n".join(line for line in r.stdout.splitlines()
                            if line.startswith(("slug", "size", "aspect", "drive file id", "pdf file", "sheet", "columns",
                                                "title_ru", "description_ru", "orphan", "  "))))
            if r.returncode:
                failed += 1
                print(f"FAILED: {(r.stderr or r.stdout).strip()[-800:]}")
                if not dry:
                    sys.exit("stopped; the cards above this one are published. Fix it and run the same command again.")
        if failed:
            sys.exit(f"\n{failed} card(s) failed the dry run; nothing was published.")
    if args.publish:
        print(f"\nPublished. In a few minutes check the live cards: scripts/verify_site.py --site {args.site} --cards")
    else:
        print("\nNothing was published. Look at the pictures in the files folder, then add --publish.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
