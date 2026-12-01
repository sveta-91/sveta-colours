// Writes src/sites.json from ../sites/<name>/site.json: the few per-site values
// the Worker needs (host, sheet CSV, names, currency, fallback picture).
// Run by `npm run dev` / before deploy; the output is committed so a deploy
// never depends on a local build step having been run.
import { readFileSync, readdirSync, writeFileSync, existsSync } from 'node:fs';

const root = new URL('../sites/', import.meta.url);
const out = {};
for (const name of readdirSync(root)) {
  const file = new URL(`${name}/site.json`, root);
  if (!existsSync(file)) continue;
  const cfg = JSON.parse(readFileSync(file, 'utf8'));
  const url = new URL(cfg.head.url);
  out[name] = {
    origin: url.origin,
    hosts: [...new Set([url.host, cfg.site.domain, 'www.' + cfg.site.domain])],
    csvUrl: cfg.site.sheetCsvUrl,
    siteName: cfg.head.siteName || cfg.site.name,
    artist: cfg.site.artist.name,
    currency: cfg.site.currency,
    currencyCode: cfg.site.currencyCode,
    languages: cfg.site.languages || ['en'],
    fallbackImage: cfg.head.ogImage || '',
    description: cfg.head.description || '',
    shipping: cfg.site.shipping || null,
    returns: cfg.site.returns || null,
  };
}
writeFileSync(new URL('./src/sites.json', import.meta.url), JSON.stringify(out, null, 2) + '\n');
console.log('src/sites.json:', Object.keys(out).join(', '));
