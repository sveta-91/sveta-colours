# sites/

One folder per artist. `index.html` is shared code plus one generated block
(`<!-- SITE:BEGIN -->` … `<!-- SITE:END -->`) rendered from a folder here by
`scripts/build_site.py`. Plan and reasons: `docs/olgazai-plan.md`.

| Site | Domain | Hosting | How it's built |
| --- | --- | --- | --- |
| `sveta` | www.sveta-colours.com | GitHub Pages, off `main` | root `index.html` carries this block; no build |
| `olga` | olgazai.com | Cloudflare Pages, Olga's account | `python3 scripts/build_site.py olga --strict` → `dist/` |

## Files in a site folder

- **`site.json`**
  - `head`: title, description, Open Graph / Twitter text, canonical URL, og image
    (empty → no og:image tags), Google Fonts URL, the Person JSON-LD.
  - `files`: what the build copies next to `index.html` (`texts`, `images`,
    `icons`, `favicon`), as repo paths.
  - `site`: becomes `const SITE` in the page. Name, domain, `artist`, contact email,
    currency, `formEndpoint`, `sheetCsvUrl`, `textDocs` (published Google Docs in the
    artist's own Drive, never Sveta's: `docs/new-artist-onboarding.md` step 9),
    `heroPinTitle` / `featuredTitles` (safety nets when the sheet's `hero` / `recent`
    are empty), `chapterBy` (`size` or `medium` for the All paintings chapters),
    `portrait` (null → none), `placeholderGradients` (card backgrounds before an
    image loads), `strings` (the artist's own short wording),
    `fallbackPaintings` (shown only when the sheet can't be read).
  - `collectionOrder` (optional): collection names in the order the nav list and the
    Collections page show them, e.g. `["Watercolor", "Acrylic", "Flowers"]`. Names it
    leaves out follow, A to Z; empty or missing → all A to Z.
  - `heroPhone` (optional): the phone's first screen inside one painting, `{"slug": "sunset-in-vancouver",
    "position": "30% 0%"}`: the painting's slug in the sheet and which part stays in view (CSS
    object-position). Collection links go under it. Without it: `heroBackdrop`, or the plain home.
  - `strings.holdNote` / `stringsRu.holdNote` (optional): added to the thank-you after a message about
    a painting for sale (not a card, not a sold one), e.g. "I'll hold the painting for you while we talk."
  - `strings.heroPlace` / `stringsRu.heroPlace` (optional): one line over the headline on phones
    (what this is and where); `heroPrice: true` (optional): the price in the home painting's caption.
  - `processOnHome: false` (optional): the "On painting" section (text + studio photo) only on About,
    not on the home page.
  - `postcardSets` (optional): the set offer under each section of the Postcards page,
    `[{"name": "Toronto", "count": 4, "price": 20}]`. Shown only while that section has
    exactly `count` postcards; also sets the order of the sections.
  - Languages: `languages` (`["en", "ru"]` shows the EN·RU switch; English is the
    default; `["en"]` turns the switch off and the site stays English, ignoring
    `?lang=ru` and a remembered choice: olgazai.com since 2026-12-02; the Russian
    settings below stay, so turning it back on is one line), `stringsRu` (Russian for each `strings` key), `uiStrings` / `uiStringsRu` (this site's own wording for a shared button, English / Russian, e.g. `"Write to studio": "Write to me"`), `collectionsRu`
    (collection name → Russian label; the English name stays the key and the URL),
    `textDocsRu` (published Russian Docs, optional), `artist.locationRu`. Paintings
    take Russian from the sheet's optional `title_ru`, `description_ru`, `medium_ru`
    columns; empty means English (`ru_source` and the fill rules: `tools/image_pipeline/fill_ru.py`).
    Russian long texts: `textDocsRu` first, then `texts/ru/*.txt`. Sveta's three Russian Docs
    are owned by the sveta.colours account ("sveta-colours site text: home (RU)" etc.),
    published to the web; edit them there and mirror into `texts/ru/`.
- **`theme.css`**: the `:root` colour and font tokens, including the surfaces
  built on the palette (`--nav-bg`, `--nav-menu-bg`, `--paper-veil`,
  `--paper-veil-strong`, `--overlay`, `--ink-bar`, `--placeholder`). Check with
  `python3 scripts/check_contrast.py --site <name>` (AA 4.5 for text, 3:1 for the
  focus ring); `--strict` builds run it too.
- **`site.css`** (optional): rules that must override the shared styles, put
  after them (`<!-- SITE:CSS:BEGIN -->`). Olga's logo and watercolor mats live
  here, keyed by `data-medium="watercolor" | "other"` on cards, the home
  painting and the painting window.
- **`texts/`** (Olga): backup copies of the long texts, `[label]` format as in the root `texts/`; `texts/ru/` in Russian.
- **`images/`** (Olga): `hero-studio-phone.jpg` (phone home backdrop, `heroBackdrop` in site.json); portrait fallback and og image once she sends them. Copied to the site root as `images/`.

## Commands

```bash
python3 scripts/build_site.py sveta --root    # after editing sites/sveta/*: rewrite the root block
python3 scripts/build_site.py --check         # root block == sites/sveta? (run before committing)
python3 scripts/build_site.py olga            # → dist/ (warns about empty required links)
python3 scripts/build_site.py olga --strict   # fails while contactEmail / sheetCsvUrl / formEndpoint are empty
python3 scripts/build_site.py olga --out /tmp/x --dev-csv some.csv   # local test with a stand-in sheet
```

Never edit the block in `index.html` by hand: `--check` fails and the next
`--root` overwrites it.

## olgazai.com on Cloudflare Pages (live since 2026-11-15)

Pages project `olgazai` in **Olga's** Cloudflare account (Sveta is an
Administrator member); test address olgazai.pages.dev. How it was set up:

1. Cloudflare dashboard, **Olga's account** → Workers & Pages → Create → Pages →
   Connect to Git → this GitHub repo, branch `main`. The default "Create an app"
   screen is the **Workers** flow (wants a deploy command and wrangler config):
   take its "Continue to Pages" link instead. The Cloudflare GitHub app is
   installed on `sveta-91/sveta-colours` only.
2. Build settings: framework preset **None**; build command
   `python3 scripts/build_site.py olga --strict`; output directory `dist`.
3. Save and deploy; check the `*.pages.dev` address first.
4. Custom domains → add `olgazai.com` (and `www.olgazai.com`). The zone is in the
   same account, so Cloudflare creates the DNS records itself.
   A read-only DNS record means another Cloudflare app owns the name: here it was
   an earlier temporary Worker `olgazai` (repo DreamyRTFX/olgazai). Its custom
   domains were removed; the Worker itself still runs on its workers.dev address.
   The zone's MX/TXT records are Email Routing (hello@olgazai.com): leave them.
5. Every push to `main` rebuilds olgazai.com. sveta-colours.com keeps deploying
   from GitHub Pages as before.

Until Olga's links are in `sites/olga/site.json`, `--strict` makes the Cloudflare
build fail on purpose, so a half-filled site can't go live.

## Accounts: who owns what (checked 2026-11-16)

In Sveta's Chrome ("Sveta" profile) both Google accounts are signed in:
sveta.mordkovich (`authuser=0`) and sveta.colours (`authuser=1`).

| Thing | Owner account | Where | State |
| --- | --- | --- | --- |
| Google Cloud project `sveta-colours` (OAuth client `754552250731-…` for the admin page) | sveta.colours | `console.cloud.google.com/...?authuser=1&project=sveta-colours` (sveta.mordkovich sees no projects) | Testing mode; test users sveta.colours, olga.canvas.art; JS origins localhost:8000, 127.0.0.1:8000, both sveta-colours.com hosts, both olgazai.com hosts |
| Cloudflare zone sveta-colours.com (DNS for GitHub Pages) | Cloudflare account "Sveta.colours@gmail.com's Account" | `dash.cloudflare.com` → that account | No Email Routing (no MX) |
| Cloudflare zone olgazai.com + Pages project | Cloudflare account "Olga.canvas.art@gmail.com's Account" (Sveta's login is a member) | `dash.cloudflare.com` → that account | Email Routing enabled, destination olga.canvas.art verified, **no routing rules** (mail to hello@olgazai.com is not delivered) |

The sites never show the contact address as text: `build_site.py` writes it
base64-encoded (`contactEmailB64`) and the page shows "Email <site name>".
