# Approved cards — Olga Zai

Greeting-card samples for the `greeting-card` plugin (profile `greeting-card.json` in this folder).
Match the settings and the shape, not the content. Commands rebuild the card from the source.
The plugin keeps the shared «Not like this» list.

The printed name is **Olga Zai** (Sveta's choice, 2026-12-14).

## Olga Zai (then «Olga Zaitseva») — 8 cards for another artist, in ~/Documents/cards/2026-winter/olga (approved 2026-12-08)

Sources: `~/IdeaProjects/branding/brands/olgazai/` (12 files, 8 paintings: scans 1424×2028 and WhatsApp photos).
Back: `--profile sites/olga/greeting-card.json` (until 2026-12-14 the flags were `--artist "Olga Zaitseva" --site www.olgazai.com
--email olga.canvas.art@gmail.com --qr-url https://www.olgazai.com`; these 8 cards were printed with «Olga Zaitseva»).
Duplicates: keep the bigger, less compressed file with the signature (compare with md5, then ffmpeg `psnr`: inf = same
pixels). Titles were guessed and Sveta accepted them; medium by look (oil → «Original painting», else watercolour).

| Card | Source | Trim | dpi |
|---|---|---|---|
| Old City Hall | 87570.jpg (WhatsApp copy weaker, PSNR 37) | `crop=iw-65:ih:65:0`: half from the left, signature right | 408 |
| Robin on a Branch | scan 003628 (`edges --box 40:40:1384:1988 --inset 14`; the photo had no signature) | 46 px of background at the top | 279 |
| Christmas by the Fireplace | scan 003805, watercolour to the sheet edge: `crop=iw-20:ih-20:10:10` | none | 300 |
| Winter Cabin | scan 003933 (two identical copies) | 70 px of sky at the top | 271 |
| Winter Cat | WhatsApp 14.41.36 | 78 px at the top | 380 |
| Winter Walk in the Forest | WhatsApp 14.42.33 | 74 px from the left (half; trees) | 255 |
| Winter Walk by the CN Tower | named file (= WhatsApp 14.43.51) | 73 px from the left (half) | 255 |
| Winter Sunset in the Woods | 472×353 px only: `sunset-proof.pdf`, 73 dpi, trial | 11 px top/bottom | 73 |
