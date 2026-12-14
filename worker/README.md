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
| `../functions/` (repo root) | the same for **olgazai.com**, as Cloudflare Pages Functions (see below) |
| `src/sites.json` | generated from `../sites/*/site.json` by `npm run sites`; committed; `scripts/build_site.py --check` fails when it is out of date |
| `test/core.test.mjs` | unit tests (`npm test`) |

## Why two wrappers

olgazai.com is a Cloudflare Pages project in **Olga's** Cloudflare account, and
sveta-colours.com is a zone in Sveta's. A Worker can only be routed on a zone of its
own account, so "one Worker for both hosts" isn't possible. Olga's site gets the
same code as a Pages Function instead: Pages runs `functions/` from the project root.
It lives in `functions/` at the repo root, where Pages looks; every push to
`main` redeploys it with Olga's site. Live since 2026-11-30 (#8).

## Run and test locally

```
cd worker
npm install                      # once; wrangler, ~290 MB, git-ignored
npm test                         # unit tests
npm run sites                    # after editing a site.json
npx wrangler dev --var SITE:sveta --ip 127.0.0.1 --port 8796
#   → http://127.0.0.1:8796/paintings/downtown   (fetches the live shell + sheet)
#   --var CSV_URL:http://127.0.0.1:8794/synthetic.csv  to test with a made-up row
cd .. && worker/node_modules/.bin/wrangler pages dev dist --port 8797   # Olga, after build_site.py olga
```

Ports 8765 and 8787 are taken by other local projects on this Mac. Open pages in a
browser at `http://sveta.localhost:8796/…`: Drive's image host refuses a `localhost`
Referer (429).

Check what a preview bot sees with curl, not a browser (bots don't run JS):
`curl -s localhost:8796/paintings/<slug> | grep og:image`.

## Going live: how it was done (#8, 2026-11-30, Sveta said yes)

1. Cloudflare DNS for sveta-colours.com: `www` from DNS only (grey) to Proxied (orange).
2. SSL/TLS mode **Full** (not Flexible: GitHub Pages redirects to HTTPS, Flexible loops).
3. Uncomment `routes` in `wrangler.toml`; `npx wrangler login` (Sveta approves in the
   browser), `npx wrangler deploy`; set the routes' failure mode to **fail open**.
4. Olga: `functions/` at the repo root; pushed, Pages deployed it with the next build.
5. The Worker redirects `http://` to `https://` for its routes (GitHub Pages did
   that before the proxy).
6. Check live: the curl checks, Facebook Sharing Debugger, a Telegram link preview,
   Search Console → submit `/sitemap.xml`.

**The address without www** (2026-12-14, Sveta said yes): the four `A` records of
`sveta-colours.com` are Proxied too, and the Redirect Rule "sveta-colours.com to www"
sends every path to `https://www.sveta-colours.com` (301, query kept). Cloudflare's
certificate covers both names and renews itself. GitHub's own certificate expires
2026-12-31 and can't renew behind the proxy, so keep SSL/TLS on **Full**: with
Full (strict) both addresses would fail after that date. Undo: the four records back
to DNS only (only while GitHub's certificate is valid).

**Rollback:** Cloudflare → sveta-colours.com → DNS → `www` → Proxy status off
(DNS only; not after 2026-12-31, see above), or delete the two Workers Routes; for Olga, delete `functions/` and push. The site then behaves exactly as before; GitHub
Pages' `404.html` keeps `/paintings/<slug>` links working.
