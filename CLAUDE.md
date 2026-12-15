# Sveta Colours

Live single-artist portfolio at **www.sveta-colours.com** — a single-file `index.html`
(all CSS/JS inlined) served from GitHub Pages off `main` (custom domain via `CNAME`,
DNS fronted by Cloudflare). Gallery data comes from a Google Sheet published as CSV;
painting images live in one public Google Drive folder. No server, no build step.
The repo also holds local Python tooling for getting a painting photo onto the site.
"No server" describes today, not a rule: a Java/Spring Boot backend is accepted
for future work. Plan any extension from the playbook's **"Extending the site"** section.

Most accurate document in the repo: **`docs/portfolio-playbook.md`**. Read it before
any design- or layout-bearing change. Don't re-derive what it already answers.

---

## Two tracks — one is active

### 1. Per-painting publishing — ACTIVE, this is the default

Raw photo → **Grok web UI** (perspective correct + crop) → `trim_borders.py`
*(only if Grok padded to 1024×1024)* → discuss title + description in chat →
`push_painting.py` (upload to Drive + upsert the sheet row) → verify.

- **Canonical spec: `.claude/skills/publish-painting/SKILL.md`.** It owns the flags,
  the constants, and the traps. If it disagrees with anything else, it wins — fix
  the other file.
- Runbook prose + file inventory: `tools/image_pipeline/README.md`.
- Grok is web-UI only (paid account, **no xAI API key**). Never propose `geometry.py`
  for this path, and never propose a Grok/xAI API integration — both are settled.
- Two sites use this workflow: `--site sveta` (default target while Olga's sheet
  isn't set up) and `--site olga`; the skill says when to ask "Sveta or Olga?".
- Trigger phrase: **"publish this"** (also "publish", "new painting, go",
  "update <title>", or a bare painting photo) means run the whole workflow. Start;
  don't re-explain it back.

### 2. Batch inbox pipeline — PAUSED, reference only

`run_pipeline.py`: Drive inbox → straighten → crop → local `output/processed/{portrait,landscape}/`.
Service-account auth. Not the publishing path; don't merge the two.

Real status: straightening, orientation detection, crop *detection* (3 signals, 19/20)
and crop *implementation* (3 strategies + `_trim_frame_border()`) are all **implemented**
— 18/20 clean on the 2026-04 test set. The open problem is the **golden wooden frame**,
where the outer-frame trim leaves a thin remnant on 6 images. Approach it as finding the
*inner* painting rectangle, not trimming the outer frame. Thresholds, the 20-image
reference set, and every failed approach are in the `project_cropping_experience` memory —
read it before touching this code. Drive upload from this track is still unimplemented.

---

## Site architecture

`index.html` fetches the published-CSV snapshot of the `Paintings` sheet, parses it
client-side with a case-insensitive `get('column')` helper, and renders. Every field
degrades gracefully. **Newest first:** new paintings go to the bottom of the sheet, so the
site reads it bottom-up (All Paintings, strictly within each size section; collections after their numbered paintings,
Greeting Cards, previous/next). JS constants are the safety net (`HERO_PIN_TITLE`,
`FEATURED_TITLES`) so an emptied column never blanks the home page.

**Per-artist values live in `sites/<name>/`, not in `index.html`.** The block between
`<!-- SITE:BEGIN -->` and `<!-- SITE:END -->` (head meta, fonts, theme tokens, the
`SITE` object: sheet URL, text Docs, form endpoint, contact email, hero/recent safety
nets, the artist's short wording) is generated. Change Sveta's values in
`sites/sveta/site.json` or `theme.css`, then `python3 scripts/build_site.py sveta --root`;
`python3 scripts/build_site.py --check` must pass before committing. The rest of
`index.html` is shared by every site (olgazai.com: `docs/olgazai-plan.md`,
`sites/README.md`).

**Sheet schema — 11 columns, in order** (plus `slug` in column L, and optional `cover`, `order`; `push_painting.py` preserves extra columns):
`title, medium, price, sold, size, image, description, collection, orientation, hero, recent`

| Column | Semantics |
| --- | --- |
| `image` | Drive file ID only. Rendered as `https://lh3.googleusercontent.com/d/<id>` |
| `sold` | `yes`/`no`. Shown, never hidden — the portfolio is a record. Price → "Sold" |
| `orientation` | `portrait`/`landscape`. Drives card sizing (transposed dims, flex layout) |
| `hero` | `TRUE` or empty. **Exactly one at a time**; `--hero` does not unset the old one |
| `recent` | `1`–`6`, a *position* in the home carousel, not a boolean |
| `collection` | Comma-separated, no spaces. Values: `Big City`, `Flowers`, `Forest`, `Seasons`. The tags `Greeting cards` and `Postcards` put the row on that page only: not a collection, and out of All Paintings, Recent, the hero and the counts. A postcard's second tag is its section on the Postcards page: `Postcards,Toronto:1` (number = position). The menu item shows only while the sheet has postcards; set prices are `postcardSets` in `site.json`. Give a postcard its own slug (`--slug downtown-postcard`), its title is often the painting's. Empty `size` is `5x7 in` for a card, `4x6 in` for a postcard (site, `push_painting.py`, photo manager) |
| `slug` *(column L, after `recent`)* | Permanent link key, e.g. `noise-and-silence` (site `slugify()` of the title). Written once, **never changed**, even when the title is. Unique; `audit_gallery.py` checks. `push_painting.py` (`--slug` to override) and the photo manager (`admin/index.html`) write it for new paintings |
| `cover` *(optional, after `recent`)* | Collection name(s) this painting is the button picture for, e.g. `Forest`. Blank → first available painting in the collection's order |
| `title_ru`, `description_ru` *(optional, at the end)* | Russian for the RU version (EN·RU switch). Start as a plain translation; Sveta may edit. Tools fill **only empty cells** and never overwrite them (`push_painting.py --title-ru/--description-ru`, `fill_ru.py`, photo manager). Empty → the Russian page shows English |
| `ru_source` *(optional, at the end)* | 8-hex sha1 of the English title + description the Russian was made from. Written by the tools; `audit_gallery.py` warns when the English changed since. Don't edit by hand |
| `back` *(optional, at the end)* | Drive file ID of the back of a greeting card or postcard, a picture (about 1000 px wide portrait, 1400 landscape). The pop-up and the full page then show Front / Back under the picture; empty → the front only. Never a Drive link for visitors: on an iPhone it opens the Drive app and they don't come back (#27). The old `pdf` column is no longer read by the site |
| `order` *(optional)* | Position inside collections: `3` (every collection) or `Forest:2,Seasons:5`. Also accepted inline in `collection`: `Big City:1` (wins over `order`). Numbered first, then the rest newest first (bottom row of the sheet first) |

**Long site texts** (home headline and paragraphs, About, FAQ) are read at load from three
**published Google Docs** in the sveta.colours Drive (`home`, `about`, `faq`; links in
`SITE.textDocs`, from `sites/sveta/site.json`). The plain-text copies in `texts/*.txt` are the backup if a Doc can't be read.
A `[label]` line opens each block; a blank line starts a paragraph. Change copy by editing
the Doc, then mirror it into `texts/` — never in `index.html`. Short copy (titles,
subtitles, headings, contact, footer, buttons) stays in code. Format rules, why not
.txt-in-Drive (403), publish lag: playbook → "Long texts in plain .txt files".

**EN·RU switch** (both sites, English default; `?lang=ru` or the visitor's last choice).
UI words: `t('English')` with the `I18N_RU` table in `index.html` — any new visible string
goes through `t()` and gets a Russian entry. Per-site wording: `stringsRu` / `collectionsRu`
in `site.json`. Russian long texts: three published Russian Docs in the sveta.colours Drive
(`SITE.textDocsRu`), backup `texts/ru/*.txt` (drafts for Sveta to edit).
Painting Russian: sheet columns `title_ru`, `description_ru` (see the table below);
"publish this" adds a plain translation of the agreed English.

Gallery cards lock rendered aspect to the **physical canvas** (`size`), never to the
photo's pixel aspect; `push_painting.py`'s `check_canvas_aspect()` enforces the match at
publish time (<2% pass, 2–5% snap-crop, ≥5% hard exit). Layout patterns, the hero-sizing
trap, masonry timing, cursor scoping, and the CSV cache lag: all in the playbook.

---

## Skills in this repo

| Skill | Fires when |
| --- | --- |
| `sveta-writing` (`.claude/skills/sveta-writing/SKILL.md`) | Any site-visible text (descriptions, About, captions, buttons). Also carries the **always-on bilingual prompt-reading rule** |
| `publish-painting` (`.claude/skills/publish-painting/SKILL.md`) | The publishing workflow above |
| `brainstorm-panel` | Design-bearing batches with >3 simultaneous changes. Confirmed patterns: `.claude/brainstorm-panel/roster.md`. Per-panel narrative: `.claude/brainstorm-panel/log.md` |
| `watermark-removal` (global) | Removing logos/text/overlays from artwork photos. Playbook: `docs/watermark-removal-playbook.md` |

---

## Tooling

| Path | Purpose |
| --- | --- |
| `tools/image_pipeline/` | All Python tooling. Venv at `.venv/`; run commands from this dir |
| `admin/index.html` | The photo manager: one-page publishing for a prepared image, or a raw photo it straightens + crops (AI marks the canvas corners, Sveta drags to correct, the page warps her own pixels — never a model-redrawn image): watermark, AI title/description dialog (OpenAI, voice rules read live from `sveta-writing`), Save to Drive + sheet, live check. **Live, unlisted and noindex, at `sveta-colours.com/admin/` and `olgazai.com/admin/`**: the domain picks the site and nothing shows until a Google account that can read that site's sheet signs in; the OpenAI key lasts one tab. Locally: `scripts/dev.sh`, then `localhost:8000/admin/?site=sveta` or `?site=olga` (no default). Olga's whole site as on olgazai.com: `scripts/dev.sh olga` → `localhost:8001` |
| `scripts/audit_gallery.py` | Read-only pre-deploy data audit of the gallery (`--site` required). CSV-only by default; `--check-drive` opts into Drive checks against the sheet itself (a late public copy is a note, not an error); the voice checks run only for a site whose `tools.voiceSkill` is `sveta-writing` |
| `scripts/verify_site.py` | Parameterized Selenium UI verification against the deployed site. `--site sveta` (or `olga`) is required. **Waiting for a deploy after a push:** `--wait-for-text '<a string the commit added>'` (and `--deploy-timeout SEC`). Don't hand-roll `for i in $(seq…); curl \| grep -q` loops. **After any site change or deploy: `--smoke`** (every page × EN/RU × 1440/390: images, text source, h-scroll, JS errors, no capitals; `--url` for localhost or pages.dev) instead of a throwaway Selenium script. **After publishing cards: `--cards`** (price, note, PDF of every greeting card and postcard). **A phone picture:** `--phone --page home --screenshot NAME --open` (390×844, opens in Chrome) |
| `tools/image_pipeline/push_cards.py` | Publishes a set of greeting cards and postcards from one JSON list; dry run unless `--publish` |
| `tools/image_pipeline/drive_tool.py` | Drive / Sheets helper on the publishing OAuth: `ls`, `info`, `upload`, `ids`, `fill` (empty cells only), `public`. Use it instead of one-off API scripts |
| `scripts/make_drive_kit.py` | Drive starter kit for a new artist; the whole setup order is `docs/new-artist-onboarding.md` |
| `scripts/sync_texts.py` | Compares the published text Docs (EN + RU) with their backup `.txt` copies block by block; `--write` updates the copies. `--site` required. Run it when Sveta says "sync texts" and after any lasting Doc edit |
| `scripts/check_contrast.py` | WCAG contrast of a site's theme tokens (`--site`); run after any theme change |
| `scripts/verify_collection_order.py` | Checks each collection's painting order and button picture against the `collection`/`order`/`cover` rules, on real sheet data plus synthetic cases. Run after touching ordering code. `--site` required |
| `scripts/verify_admin.py` | Selenium checks for `admin/index.html` (straighten + zoom pass, AI dialog, form dropdowns, sign-in gate per host) and the hidden contact email; OpenAI is stubbed. `--live` checks the deployed `/admin/` pages and the Google sign-in window. Run with the image-pipeline venv after any admin-page change |
| `scripts/templates/selenium_verify.py` | Generic verify scaffold — copy to `/tmp/<intent>_verify.py` and edit the assertions |

---

## Working rules

### Never

- Commit `config.json`, `service-account-key.json`, `oauth-client.json`, any `*-token.json`, or credentials.
- Run `dry_run: false` (or drop `--dry-run`) without confirming with Sveta first.
- Guess a painting's orientation from a photo thumbnail. Photos include landscape
  context around portrait paintings — guessing got **5 of 17 wrong**. Read the
  `orientation` column, or the *cropped* image's dimensions, or ask.
- Straighten or re-encode images that don't need it — pass through clean JPEGs.
- Push visual QA onto Sveta as the default. Verify it yourself first.
- Hide unused code behind a flag, `display:none` or "kept for later". Remove it; git
  history keeps it ("why not remove it?").
- Put painting data (titles, IDs, slug lists, legacy maps) in code. The sheet is the
  only list, so she can change it any time. The documented fallback constants
  (`HERO_PIN_TITLE`, `FEATURED_TITLES`) are the only exception.

### Always

- **Read every prompt in both English and Russian.** Sveta mixes languages mid-thought;
  when the halves diverge, **prefer the Russian** — it's the honest version. She switches
  to Russian when she means it most. Cyrillic-keyboard-typed English
  (*"аре тчере нехт степс"*) parses as English. Reply in English unless her message is
  entirely Russian.
- **"go" means execute immediately** — no confirmation, no plan, no discussion.
- **"auto mode" means zero approvals AND zero harness permission popups.** A popup is a
  bug, not a speed bump: pre-wire `.claude/settings.local.json` before dispatching, use
  venv binaries by absolute path, one command per Bash call (no `&&`), and avoid inline
  `python -c` (it's gated separately).
- **Preserve flavor over minimalism.** Confirmed across three brainstorm panels: the
  gallery grid kept meta + price, About kept "learning to really see", descriptions
  promoted "the small thing". When in doubt keep the richer option and lean on typography.
- **Show the actual output images**, not just log lines. She judges by looking.
- **Verify UI changes with Selenium before declaring done** — Selenium 4 is in
  `tools/image_pipeline/.venv`, Chrome is in `/Applications`. Screenshots + computed-CSS
  diffs; hand her evidence, not a "go look".
- Reset `dry_run: true` in `config.json` after any real batch run.
- Activate the venv, or call `.venv/bin/python` by absolute path, from `tools/image_pipeline/`.
- **Commit and push as one action.** Stage specific files (never `git add -A`); the
  message says what was implemented, the approach, and what was tested.
- **Keep the README layout map in sync** whenever a file or folder is added, removed,
  renamed, or moved.
- Work incrementally on pipeline code — one stage, tested, before the next.
