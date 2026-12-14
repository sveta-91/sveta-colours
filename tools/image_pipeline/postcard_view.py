#!/usr/bin/env python3
"""The viewing PDF of a 4x6 postcard (front + back), from the postcard builder's front.png and back.png.

  postcard_view.py POSTCARD_DIR OUT.pdf --title "Downtown"

For the sheet's `pdf` column (`push_painting.py --pdf`). Two picture pages at 200 dpi, no text
layer: screen size, not print quality, because anyone can download it. The greeting cards'
version is card_view.py.
"""
import argparse
from pathlib import Path

from PIL import Image

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("postcard", type=Path, help="folder with front.png and back.png")
p.add_argument("out", type=Path)
p.add_argument("--title", required=True)
p.add_argument("--artist", default="Sveta Mordkovich")
a = p.parse_args()


def page(name: str) -> Image.Image:
    im = Image.open(a.postcard / name).convert("RGB")
    return im.resize((1200, 800) if im.width > im.height else (800, 1200), Image.LANCZOS)


page("front.png").save(a.out, save_all=True, append_images=[page("back.png")], resolution=200,
                       quality=88, title=f"{a.title} (postcard)", author=a.artist)
print(a.out, a.out.stat().st_size // 1024, "KB")
