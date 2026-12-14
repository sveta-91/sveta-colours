#!/usr/bin/env python3
"""The website files of a greeting card, from the card builder's folded.png (front + back preview).

  card_view.py FOLDED.png OUT_DIR --title "Cardinal" --slug cardinal --orientation portrait

Writes OUT_DIR/<title>.jpeg (card front with its white margin, for the `image` column) and
OUT_DIR/<slug>.pdf (two picture pages, for `push_painting.py --pdf`). Both are screen size, not
print quality, and the PDF has no text layer: anyone can download it, and the back shows the email.
Needs ffmpeg and sips. FOLDED.png is the greeting-card plugin's 5x7 preview (30 px grey border).
"""
import argparse
import subprocess
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("folded", type=Path)
p.add_argument("out", type=Path)
p.add_argument("--title", required=True)
p.add_argument("--slug", required=True)
p.add_argument("--orientation", required=True, choices=["portrait", "landscape"])
p.add_argument("--artist", default="Sveta Mordkovich")
args = p.parse_args()
src, out, title, slug, land = args.folded, args.out, args.title, args.slug, args.orientation == "landscape"
W, H = (2016, 1440) if land else (1440, 2016)
x2 = 30 + W + 60
def cut(x, w, dst, q): subprocess.run(['ffmpeg','-v','error','-y','-i',str(src),'-vf',f'crop={W}:{H}:{x}:30,scale={w}:-2:flags=lanczos','-map_metadata','-1','-pix_fmt','yuvj444p','-q:v',str(q),'-frames:v','1',str(dst)],check=True,stdin=subprocess.DEVNULL)
out.mkdir(parents=True, exist_ok=True)
cut(30, 1400 if land else 1000, out/f'{title}.jpeg', 2)
cut(30, 1120 if land else 800, out/f'{slug}-1.jpg', 3)
cut(x2, 2016 if land else 1440, out/f'{slug}-2.jpg', 3)
def size(p):
    o = subprocess.run(['sips','-g','pixelWidth','-g','pixelHeight',str(p)],capture_output=True,text=True).stdout.split()
    return int(o[o.index('pixelWidth:')+1]), int(o[o.index('pixelHeight:')+1])
pw, ph = (504, 360) if land else (360, 504)
objs = [b'<</Type/Catalog/Pages 2 0 R/ViewerPreferences<</DisplayDocTitle true>>>>', b'<</Type/Pages/Count 2/Kids[3 0 R 6 0 R]>>']
for i, n in enumerate((1, 2)):
    d = (out/f'{slug}-{n}.jpg').read_bytes(); w, h = size(out/f'{slug}-{n}.jpg'); b = 3 + i*3
    c = f'q {pw} 0 0 {ph} 0 0 cm /I Do Q'.encode()
    objs.append(f'<</Type/Page/Parent 2 0 R/MediaBox[0 0 {pw} {ph}]/Contents {b+1} 0 R/Resources<</XObject<</I {b+2} 0 R>>>>>>'.encode())
    objs.append(f'<</Length {len(c)}>>stream\n'.encode() + c + b'\nendstream')
    objs.append(f'<</Type/XObject/Subtype/Image/Width {w}/Height {h}/ColorSpace/DeviceRGB/BitsPerComponent 8/Filter/DCTDecode/Length {len(d)}>>stream\n'.encode() + d + b'\nendstream')
objs.append(f'<</Title({title} - greeting card by {args.artist})/Author({args.artist})>>'.encode())
buf, off = bytearray(b'%PDF-1.4\n%\xe2\xe3\xcf\xd3\n'), []
for i, o in enumerate(objs, 1): off.append(len(buf)); buf += f'{i} 0 obj\n'.encode() + o + b'\nendobj\n'
x = len(buf); buf += f'xref\n0 {len(objs)+1}\n0000000000 65535 f \n'.encode() + b''.join(f'{o:010d} 00000 n \n'.encode() for o in off)
buf += f'trailer<</Size {len(objs)+1}/Root 1 0 R/Info {len(objs)} 0 R>>\nstartxref\n{x}\n%%EOF'.encode()
(out/f'{slug}.pdf').write_bytes(buf)
