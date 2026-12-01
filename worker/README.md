# worker/: per-painting link previews (#7)

`/paintings/<slug>` answers with the site's own `index.html` whose `<head>` describes
that painting: title, description, `og:*` (type `product`, the painting's own picture,
price), `twitter:*`, canonical, `hreflang` EN/RU, JSON-LD `["Product","VisualArtwork"]`
with an `Offer` (InStock / SoldOut) and a `BreadcrumbList`, plus a `<noscript>` text.
`/sitemap.xml` lists home and every painting. The sheet's published CSV is the only
list; nothing about paintings is in this code. Plan: `docs/painting-pages-plan.md`.

| File | What |
| --- | --- |
| `src/core.js` | CSV parsing, head data, HTML rewriting, sitemap: shared by both sites |
| `src/index.js` | the Worker for **www.sveta-colours.com** (GitHub Pages stays the origin) |
| `pages-function/functions/` | the same for **olgazai.com**, as a Cloudflare Pages Function (see below) |
| `src/sites.json` | generated from `../sites/*/site.json` by `npm run sites`; committed |
| `test/core.test.mjs` | unit tests (`npm test`) |

## Why two wrappers

olgazai.com is a Cloudflare Pages project in **Olga's** Cloudflare account, and
sveta-colours.com is a zone in Sveta's. A Worker can only be routed on a zone of its
own account, so "one Worker for both hosts" isn't possible. Olga's site gets the
same code as a Pages Function instead: Pages runs `functions/` from the project root.
**It is not live:** it sits in `worker/pages-function/` until #8 copies
`functions/` to the repo root, after Sveta says yes. Copying it there makes the
next Pages build deploy it.

## Run and test locally

```
cd worker
npm install                      # once; wrangler, ~290 MB, git-ignored
npm test                         # unit tests
npm run sites                    # after editing a site.json
npx wrangler dev --ip 127.0.0.1 --port 8796
#   → http://127.0.0.1:8796/paintings/downtown   (fetches the live shell + sheet)
#   --var CSV_URL:http://127.0.0.1:8794/synthetic.csv  to test with a made-up row
cd pages-function && npx wrangler pages dev ../../dist --port 8797   # Olga, after build_site.py olga
```

Ports 8765 and 8787 are taken by other local projects on this Mac. Open pages in a
browser at `http://sveta.localhost:8796/…`: Drive's image host refuses a `localhost`
Referer (429).

Check what a preview bot sees with curl, not a browser (bots don't run JS):
`curl -s localhost:8796/paintings/<slug> | grep og:image`.

## Go live (#8, ask Sveta first)

1. Cloudflare DNS for sveta-colours.com: `www` from DNS only (grey) to Proxied (orange).
2. SSL/TLS mode **Full** (not Flexible: GitHub Pages redirects to HTTPS, Flexible loops).
3. Uncomment `routes` in `wrangler.toml`; `npx wrangler login` (Sveta approves in the
   browser), `npx wrangler deploy`; set the routes' failure mode to **fail open**.
4. Olga: copy `pages-function/functions/` to the repo root, fix the two import paths
   (`../../../src/` → `../../worker/src/`), push; Pages deploys it on the next build.
5. Check live: the curl checks, Facebook Sharing Debugger, a Telegram link preview,
   Search Console → submit `/sitemap.xml`.

**Rollback:** delete the Worker routes (or set `www` back to DNS only); for Olga,
delete `functions/` and push. The site then behaves exactly as before; GitHub
Pages' `404.html` keeps `/paintings/<slug>` links working.
