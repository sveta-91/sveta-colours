# Sveta Colours

Personal art portfolio site + local image-processing tooling for Sveta.

## Layout

```
index.html                       — main portfolio page (editorial gallery); shared code + Sveta's generated SITE block
favicon.ico                      — root favicon (legacy auto-request)
CNAME                            — custom domain for GitHub Pages
_config.yml                      — GitHub Pages: working files that stay in the repo but are not published on the site
404.html                         — GitHub Pages fallback: /paintings/<slug> → /#painting/<slug> (the app restores the path); else "Page not found"
icons/                           — favicon assets (SVG + multi-size PNG)
texts/                           — backup copies of the long site texts ([label] blocks); the live source is 3 published Google Docs (SITE.textDocs)
  home.txt                       — [headline], [under headline], [from the studio], [on painting]
  about.txt                      — [about] paragraphs
  faq.txt                        — [question]/[answer] pairs, in page order
  ru/                            — Russian versions of the same three files (EN·RU switch; English shows where one is missing)
images/                          — local fallbacks for site photos served from Drive
  sveta-portrait.jpg             — painter photo (home hero, desktop); live copy is Drive file 1b-kjtmZ97SymW3DDZ7VI7XlgRNajyztm
  hero-studio-phone.jpg          — phone home backdrop (SITE.heroBackdrop): 620×1024 slice of the studio picture, washed out behind the headline
  sveta-studio.jpeg              — studio photo (home "On painting" section, artist.studioPhotoUrl); served from here, not Drive
  og-image.jpg                   — 1200×630 link-preview picture (og:image / twitter:image): Held Summer, Where the Forest Breathes, Autumn Light on --bg
sites/                           — one folder per artist; build_site.py renders index.html's SITE block from it
  README.md                      — fields, commands, Cloudflare Pages setup for olgazai.com
  sveta/                         — site.json (head + SITE object), theme.css (tokens) and site.css (card rows, phone bar, collections in a row, tablet menu); root index.html carries it; greeting-card.json + card-samples.md (greeting-card plugin profile)
  olga/                          — olgazai.com: site.json, theme.css, site.css (logo, watercolor mats), texts/ (placeholders + drafted FAQ terms; ru/ in Russian), images/ (hero-studio-phone.jpg: phone home backdrop; her portrait and studio photo are in her Drive), icons/ + favicon.ico ("ZAI" in Cormorant Garamond on madder), greeting-card.json + card-samples.md (greeting-card plugin profile, printed name "Olga Zai")
inquiry/
  Code.gs                        — Apps Script backend for the inquiry form (deployed under sveta.colours; URL in site.json formEndpoint)
  README.md                      — site ↔ script contract and the one-time deploy steps
docs/
  roadmap.md                     — image pipeline implementation roadmap
  photo-manager-setup.md         — one-time Google setup + acceptance checklist
  painting-pages-plan.md         — planned: /paintings/<slug> pages with link previews via a Cloudflare Worker
  site-extensions-plan.md        — agreed plan: full painting pages, Umami traffic, Stripe for originals; Saatchi + 103-site survey
  prototypes/painting-page/      — #5 prototype: options A/B/C screenshots + code; A (gallery page) chosen
  plans/backlog.md               — epic/ticket ids → GitHub issue numbers (#1–#13)
  olgazai-plan.md                — planned: second site olgazai.com from the same code (shared index.html + per-site block)
  new-artist-onboarding.md       — runbook for the next artist's site: kit → Drive → sheet/Docs → form → Cloudflare, who does each step
  portfolio-playbook.md          — how to build a similar site from scratch; ends with "Extending the site" (backend plan)
  review.txt                     — external review of the site (sales, SEO, images), in Russian
  russian-copy-review.md          — approved Russian copy and review decisions; existing FAQ retained
  english-description-review.md   — meaning comparison with approved Russian; seven approved English updates applied
  english-site-text-review.md     — approved English homepage, process and footer copy with publication decisions
  watermark-removal-playbook.md  — techniques for clearing watermarks off artwork photos
  superpowers/                   — design/spec docs and rewrite plans
functions/                       — Cloudflare Pages Functions for olgazai.com (same code as worker/src/core.js); GitHub Pages ignores it
worker/                          — Cloudflare Worker (#7): per-painting <head>, JSON-LD, sitemap for /paintings/<slug>; README has run/test/go-live
  src/core.js                    — shared logic (CSV, head, rewriter, sitemap); src/index.js the Worker for sveta-colours.com
scripts/
  audit_gallery.py               — read-only pre-deploy audit of the gallery sheet data (`--site` required)
  build_site.py                  — render a site's SITE block: `sveta --root` (root index.html), `olga` (→ dist/), `--check`
  check_contrast.py              — WCAG check of a site's theme tokens (`--site`): text 4.5:1, focus ring 3:1
  verify_site.py                 — parameterized Selenium UI verification (`--site` required); `--smoke`: every page × language × 1440/390
  make_drive_kit.py              — Drive starter kit for a new artist (sheet CSV, photos named by title, site texts)
  verify_collection_order.py     — Selenium check: collection order + button pictures vs the sheet rules (`--site` required)
  verify_admin.py                — Selenium checks for the admin page + hidden contact email (stubbed AI; `--live` for the deployed pages)
  testdata/make_skewed.py        — synthetic framed, skewed painting photo with known corners (used by verify_admin.py)
  sync_texts.py                  — compare the published text Docs with the texts/ backups; --write updates them (`--site` required)
  site_config.py                 — per-site settings for the Python tools (`--site`, from sites/<name>/site.json)
  dev.sh                         — local static server: repo root on :8000 (Sveta's site, photo manager); `dev.sh olga` builds dist/ and serves it on :8001
  templates/                     — reusable Selenium verify templates
admin/
  index.html                     — the photo manager, live at <site>/admin/ behind Google sign-in: prepared image → watermark → AI title/description → Drive + sheet → live check
tools/
  image_pipeline/                — Python pipeline (download → process → upload)
  favicon/                       — favicon generation scripts (letter_icons.py: current SM and ZAI sets; older palette sampling + gradient render)
.claude/
  skills/publish-painting/       — the per-painting publishing workflow (canonical spec)
  skills/sveta-writing/          — voice spec for site copy + bilingual prompt-reading rule
  brainstorm-panel/roster.md     — confirmed panel roster + standing rules
  brainstorm-panel/log.md        — per-panel retrospectives
CLAUDE.md                        — project instructions for Claude Code agents
```

## Photo Manager (`admin/index.html`, served at `/admin/`)

Publishing a painting in one page. The image arrives already prepared (cropped);
the page never edits it except for an optional watermark.

1. Drop the image. A ready (cropped) image is uploaded **as is**; only a watermark
   (opacity > 0) re-saves it as JPEG 95%. A raw photo: **Straighten + crop with AI**
   (OpenAI `gpt-5.4` marks the canvas corners, then checks each one on three zoomed
   crops; a corner whose answers disagree is shown red), drag the dots onto the painted
   surface (a magnifier shows full-resolution pixels), **Apply**: the page warps your
   own pixels to the canvas proportions from Size and uploads that JPEG 95.
   **Mark corners by hand** does the same without AI. A warning shows when the photo's proportions don't
   match the canvas `size`, or the image orientation disagrees with the form.
2. The record fills itself from the sheet: an existing title loads its row
   (Save then updates it), otherwise medium/size/price take the most common values.
3. **Title & description with AI**: a dialog with OpenAI about this painting.
   It opens with three different options (each from a different reading of the
   painting), each with **Use n**, **title only** and **description only** buttons;
   revisions come one at a time. On wide screens the dialog stays beside the form.
   The voice rules are read live from `.claude/skills/sveta-writing/` (never
   copied). **Use this** fills the form; **Copy for corrections.md** keeps the
   voice skill learning. The API key stays in this browser on localhost; on the
   live admin page it lasts until the tab closes.
4. **Save to Drive + Sheet** (under the form): uploads, writes the row by the
   sheet's own header (extra columns kept; `slug` written once if the column
   exists), moves `hero` if ticked, warns on a duplicate `recent` position, then
   watches the published CSV until the site shows the painting and links to it.

Live: https://www.sveta-colours.com/admin/ and https://olgazai.com/admin/ (sign in
with Google; unlisted, noindex). Locally: run `scripts/dev.sh` and open
http://localhost:8000/admin/?site=sveta (or `?site=olga`). Sheet, folder, watermark and writing voice come from
`sites/<site>/site.json`; a site without a voice skill gets a neutral prompt.
OAuth as Sveta.

See `docs/photo-manager-setup.md` for one-time Google setup and the acceptance checklist.

## Image pipeline (`tools/image_pipeline/`)

Python tooling. Two distinct workflows:

- **Per-painting portfolio publishing** (the active path): Grok web UI for
  perspective+crop → `trim_borders.py` to strip Grok's white padding → discuss
  title/description with Claude in chat → `push_painting.py` to upload + upsert
  the sheet row. The Claude Code path; the photo manager (`admin/index.html`) does the same in one page.
- **Batch pipeline** (`run_pipeline.py`): scan a Drive inbox folder, straighten
  tilted phone photos, crop background, save locally. Older workflow; see
  `docs/roadmap.md`.

See `tools/image_pipeline/README.md` for the full file list and per-painting
runbook.
