# Backlog: painting pages, traffic, payments

Plan: `docs/site-extensions-plan.md` (agreed 2026-11-30). State lives on the GitHub
issues; this file maps ids to issue numbers once they exist.

## E1 (#1): a full page for each painting (epic)

Goal: every painting has `/paintings/<slug>`, a full page like Saatchi's, whose HTML
head (title, description, og:image, JSON-LD Product+VisualArtwork+Offer) comes from
the server, on both sites. Out of scope: images/WebP, collection pages, room mockups.

| Id | Ticket | Done when | Issue |
| --- | --- | --- | --- |
| E1.1 | Path routing + `404.html` fallback | `/paintings/<slug>` opens the painting on GitHub Pages (via 404 redirect); old `#painting/<slug>` links still work; Back/close behave; `verify_site.py --smoke` passes on both sites | #4 |
| E1.2 | Painting page prototype | 2–3 layout options at 1440 and 390, EN and RU, a sold and an unsold painting; Sveta picks one | #5 |
| E1.3 | Build the chosen painting page | Matches the picked prototype; prev/next inside the collection; sold state; Inquire; modal links to it; all strings through `t()`; Selenium screenshots both sites | #6 |
| E1.4 | Cloudflare Worker: head, JSON-LD, sitemap | `wrangler dev`: curl shows each painting's own og:image for every slug, unknown slug → 404 + noindex, escaped special characters, valid sitemap; both hosts | #7 |
| E1.5 | Go live behind Cloudflare (asks Sveta first) | `www` proxied, Full SSL, routes fail-open; curl checks on live; Facebook debugger + Telegram preview correct; sitemap in Search Console; rollback written down | #8 |
| E1.6 | Search Console for both sites, sitemaps submitted | both properties verified, sitemaps "Success", one painting per site passes URL Inspection with structured data | #14 |

## E2 (#2): traffic for the admin (epic)

Goal: Sveta sees visitors, sources and per-painting views, cookie-free.
Out of scope: ad pixels, in-admin charts.

| Id | Ticket | Done when | Issue |
| --- | --- | --- | --- |
| E2.1 | Umami: snippet, events, admin link | `site.json` → `analytics.umamiWebsiteId` (empty = off); events painting-open, inquiry-open, inquiry-sent, buy-click, language-switch arrive in Umami; own visits excluded; "Traffic" link in `/admin/` | #9 |

## E3 (#3): buy originals online with Stripe (epic)

Goal: an unsold original can be bought on its page; sold ones can't be bought twice.
Originals only (decided 2026-11-30). Out of scope: greeting cards, PayPal.

| Id | Ticket | Done when | Issue |
| --- | --- | --- | --- |
| E3.1 | Shipping & returns + terms pages, shipping rates | Pages in Sveta's voice, EN+RU, linked from the painting page; rates per region agreed | #10 |
| E3.2 | Stripe Payment Links (stage A) | `buy_link` column; Buy shows only when filled and not sold; thank-you page; tested in Stripe test mode; per-site switch | #11 |
| E3.3 | Worker checkout + webhook → sold (stage B) | Session price from the sheet; refuses sold or open-session paintings; webhook sets `sold=yes` through Apps Script; tested with Stripe CLI in test mode | #12 |
| E3.4 | "Make an offer" | Second button opens the inquiry form with an offer field; the offer arrives in the inquiry sheet + email | #13 |
