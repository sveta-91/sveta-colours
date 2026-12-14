# Approved cards — Sveta Mordkovich

Greeting-card samples for the `greeting-card` plugin (profile `greeting-card.json` in this folder).
Match the settings and the shape, not the content. Commands rebuild the card from the source.
The plugin keeps the shared «Not like this» list.

## Winter Birches — horizontal, top fold, from a website photo (approved 2026-12-08)

- Source: a 1022×768 photo with the «© sveta-colours» watermark at the bottom right; watermark covered by a feathered
  patch of the clean snow just above it.
- `make_card.py painting-clean.png --title "Winter Birches" --even both --out DIR/card`
- Result: 5×7 top fold, sheet 7.25×10.25 in, 1 page; even 4 mm margin after ~8.6 mm of height cut (sky and empty
  snow, variant C2 that Sveta chose over A: narrower top margin, and B: A2 size). Only 153 dpi: a trial; the print
  needs the original scan.

## «Зима 2026» — 8 cards with signatures, in the 2026-winter card folder (approved 2026-12-08)

Sources: the scans `scan (1).pdf`, `scan (2).pdf`, `scan (3).pdf`; Sveta signed every painting «Sveta M» at the
bottom left, so turn each painting until the signature reads normally. All 5×7, one page, 4 mm white margin.
`scan.py extract "scan (N).pdf" sN`, then `scan.py edges` and `make_card.py --medium "Original watercolour" --name SLUG`:

| Card | edges | make_card | What was cut / why |
|---|---|---|---|
| Robin (horizontal) | `s1/page1.jpg --box 123:98:1980:1360` | `--even both` | 6.7 mm of width split left/right: signature at the left, holly at the right |
| Winter Deer | `s1/page1.jpg --box 105:1682:1962:2926 --rotate 90` | `--even top` | 7.3 mm of sky and tree tops |
| Winter Ornament | `s2/page1.jpg --box 70:53:2032:1419 --rotate 90` | `--even both` | 1.8 mm split top/bottom (signature too close to the bottom for all of it) |
| Pine Cones | `s2/page1.jpg --box 158:1647:2015:2908 --rotate 270` | `--even top` | 4.9 mm at the top; this scan lies the other way round than scan.pdf |
| Christmas Tree | `s2/page2.jpg --box 105:53:1962:1454 --rotate 90 --extend 0:0:45:0` | `--even top` | crop grown 45 px so the signature on the white paper is whole; 1.2 mm at the top |
| Winter Window (horizontal) | `s3/page2.jpg --box 35:105:1542:2453 --rotate 90`, then `crop=iw-123:ih:0:0` | no `--even` | far wider than 5×7: even margin needed 18.7 mm of the curtain; Sveta chose «чуть меньше, 8-10 мм» → 9 mm off the right, margin 4 mm sides / 7.6 mm top-bottom |
| Cardinal | no edges (painted on a white sheet, no paper edge on the scan): `crop=2180:2843:120:0,pad=2180:3127:0:284:white` | no `--even` | Sveta chose «bird larger and centred» over the sheet as scanned and over centred at sheet scale |
| Winter Creek | `s3/page3.jpg --box 420:0:1962:2383` (spiral holes at the left), then `crop=iw:ih-103:0:103` | no `--even` | the scanner cut the top of the sheet; Sveta: use it as is (B, no rescan); 7.5 mm more off the top, half the cut an even margin needed; sides 6.75 mm |

## Robin — postcard 4×6, mailable (approved 2026-12-14)

- Source: the scans `scan (1).pdf` (same as the «Robin» card). `scan.py extract`, then
  `scan.py edges s1/page1.jpg --box 123:98:1980:1360 --out robin.png`.
- `make_postcard.py robin.png --profile sites/sveta/greeting-card.json --title "Robin" --medium "Original watercolour" --even top`
- Result: 2-page PDF (front, back), 4×6 with 1/8″ bleed, even 4 mm margin after 3.8 mm of sky off the top (the
  signature is at the bottom left), 323 dpi. The 4×6 shape needs a different cut than the 5×7 card, which took 6.7 mm
  off the width.
- Back = variant 3, which Sveta chose from five: title, medium, *by Sveta Mordkovich*, site and a 13 mm QR at the top
  left; room for a message; 0.5 mm divider; stamp box; «To:» and 4 address lines. Canada Post's zones are clear:
  nothing in the 100×35 mm stamp zone except the box, and the bottom 19 mm is empty.

## Cabin in the Night Forest — horizontal, from a phone photo (2026-12-14)

- Source: a 665×1182 phone photo of the painted card; no scan or larger original exists. Straightened with ffmpeg
  `perspective` (4× enlarged first), then 10 px off the top, 22 px off the bottom, 76 px off the left (the stub of a fir)
  and 14 px off the right (ragged paper edge).
- `make_card.py cabin3.png --title "Cabin in the Night Forest" --medium "Original watercolour" --name cabin-proof`, no `--even`:
  an even margin would cut the last fir on the right. Margin 4 mm sides, 5.7 mm top/bottom.
- Real detail is about 83 dpi (the script reports the enlarged pixels): fine on the website, a test copy first for print.

## Toronto and Vancouver — 7 postcards 4×6 on the website (fronts approved 2026-12-14; not printed)

Sources: the website pictures. A 4:5 painting on a 4×6 card: an even 4 mm margin costs 15–21 mm of the width, so the
side to cut is chosen per painting. Sveta: «Downtown cut from the right, the streetcar should be in».

| Postcard | Cut | Notes |
|---|---|---|
| Downtown | `--even right` | the signature went with the cut: its red strokes copied to the new corner |
| Holding On In Winter | `crop=688:1024:104:0`, no `--even` | her own crop: lamp, tower and fir tree whole; 6.5 mm top/bottom; signature copied; 187 dpi, proof only |
| Snowfall | `--even both` | 145 dpi, proof only |
| Walking Home | `--even left` | signature at the right stays |
| Vancouver, Sunset in Vancouver | `--even both` | 350 dpi |
| Under Vancouver Sky | `--even both` | site watermark removed first by reversing the photo manager's drawing (white 30 %, outline 15 %) |
