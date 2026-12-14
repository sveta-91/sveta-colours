// Per-painting <head> for /paintings/<slug>, and /sitemap.xml (#7).
// The sheet (published CSV) stays the only list of paintings; the page shell is
// the site's own index.html, fetched from the origin. Shared by the Worker
// (sveta-colours.com, src/index.js) and Olga's Pages Function (pages-function/).

const CACHE_SECONDS = 300;          // the published CSV itself lags ~5 min
export const PAINTING_PATH = /^\/paintings\/([^/?#]+)\/?$/;

// ---- CSV ---------------------------------------------------------------
// RFC 4180: quoted fields, "" escapes, commas and newlines inside quotes.
export function parseCSV(text) {
  const rows = []; let row = []; let field = ''; let q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) {
      if (c === '"') { if (text[i + 1] === '"') { field += '"'; i++; } else q = false; }
      else field += c;
    } else if (c === '"') q = true;
    else if (c === ',') { row.push(field); field = ''; }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++;
      row.push(field); rows.push(row); row = []; field = '';
    } else field += c;
  }
  if (field !== '' || row.length) { row.push(field); rows.push(row); }
  return rows.filter(r => r.some(x => x.trim() !== ''));
}

// Same column rule as the site's get('column'): case-insensitive, letters only
// ("title_ru" → "titleru").
const key = h => String(h).toLowerCase().replace(/[^a-z]/g, '');
export const slugify = s => String(s).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');

export function paintingsFromCSV(text) {
  const [head, ...rows] = parseCSV(text);
  if (!head) return [];
  const idx = {}; head.forEach((h, i) => { if (!(key(h) in idx)) idx[key(h)] = i; });
  const get = (r, k) => (idx[k] !== undefined ? (r[idx[k]] || '').trim() : '');
  return rows.map(r => {
    const title = get(r, 'title');
    if (!title) return null;
    const priceStr = get(r, 'price');
    const price = priceStr ? parseFloat(priceStr.replace(/[^0-9.]/g, '')) : null;
    return {
      title, titleRu: get(r, 'titleru'),
      slug: (get(r, 'slug') || slugify(title)).toLowerCase(),
      medium: get(r, 'medium'), size: get(r, 'size'),
      price: Number.isFinite(price) && price > 0 ? price : null,
      sold: ['yes', 'true', '1', 'y'].includes(get(r, 'sold').toLowerCase()),
      image: driveImage(get(r, 'image')),
      description: get(r, 'description'), descriptionRu: get(r, 'descriptionru'),
      collections: get(r, 'collection').split(',').map(c => c.replace(/:.*$/, '').trim()).filter(Boolean),
      orientation: get(r, 'orientation').toLowerCase(),
    };
  }).filter(Boolean);
}

// Greeting cards share the sheet with the paintings (same tags as index.html's CARD_TAGS).
const CARD_TAGS = ['greeting cards', 'postcards'];
const isCard = p => p.collections.some(c => CARD_TAGS.includes(c.toLowerCase()));

export function driveImage(raw) {
  if (!raw) return '';
  const m = raw.match(/\/d\/([\w-]+)/) || raw.match(/id=([\w-]+)/) || raw.match(/^([\w-]{20,})$/);
  if (m) return `https://lh3.googleusercontent.com/d/${m[1]}`;
  return /^https?:/.test(raw) ? raw : '';
}

// ---- text helpers --------------------------------------------------------
export const esc = s => String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
// JSON inside <script>: "</script>" and "<!--" must not appear raw.
const ldJSON = o => JSON.stringify(o).replace(/</g, '\\u003c');
const clip = (s, n) => (s.length > n ? s.slice(0, n - 1).replace(/\s+\S*$/, '') + '…' : s);

function dims(p) {
  const m = (p.size || '').match(/(\d+(?:\.\d+)?)\s*[x×]\s*(\d+(?:\.\d+)?)/i);
  if (!m) return null;
  const a = parseFloat(m[1]), b = parseFloat(m[2]);
  const land = ['landscape', 'wide', 'l'].includes(p.orientation);
  return land ? { w: Math.max(a, b), h: Math.min(a, b) } : { w: Math.min(a, b), h: Math.max(a, b) };
}

// Shipping prices and the return policy from site.json, as schema.org wants them
// on an Offer. Only countries with their own rate are listed ("other" has no
// single country to name); nothing when the site has no rates.
export function offerTerms(site) {
  const out = {};
  const sh = site.shipping, rates = sh && sh.rates;
  if (rates) {
    const range = (a) => a && { '@type': 'QuantitativeValue', minValue: a[0], maxValue: a[1], unitCode: 'DAY' };
    out.shippingDetails = Object.keys(rates).filter(c => /^[A-Z]{2}$/.test(c)).map(c => ({
      '@type': 'OfferShippingDetails',
      shippingRate: { '@type': 'MonetaryAmount', value: rates[c], currency: site.currencyCode },
      shippingDestination: { '@type': 'DefinedRegion', addressCountry: c },
      ...(sh.handlingDays || (sh.transitDays || {})[c] ? { deliveryTime: { '@type': 'ShippingDeliveryTime',
        ...(sh.handlingDays ? { handlingTime: range(sh.handlingDays) } : {}),
        ...((sh.transitDays || {})[c] ? { transitTime: range(sh.transitDays[c]) } : {}) } } : {}),
    }));
  }
  const r = site.returns;
  if (r && r.days) {
    const countries = rates ? Object.keys(rates).filter(c => /^[A-Z]{2}$/.test(c)) : [];
    out.hasMerchantReturnPolicy = {
      '@type': 'MerchantReturnPolicy',
      ...(countries.length ? { applicableCountry: countries } : {}),
      returnPolicyCategory: 'https://schema.org/MerchantReturnFiniteReturnWindow',
      merchantReturnDays: r.days,
      returnMethod: 'https://schema.org/ReturnByMail',
      returnFees: r.returnShippingPaidBy === 'buyer' ? 'https://schema.org/ReturnFeesCustomerResponsibility' : 'https://schema.org/FreeReturn',
    };
  }
  return out;
}

// Everything the <head> needs for one painting, in one language.
export function headFor(p, site, url, lang) {
  const ru = lang === 'ru';
  const card = isCard(p);
  const title = (ru && p.titleRu) || p.title;
  const desc = (ru && p.descriptionRu) || p.description || site.description;
  const medium = p.medium ? p.medium[0].toUpperCase() + p.medium.slice(1) : '';
  const facts = [medium, p.size].filter(Boolean).join(', ');
  const priceText = p.sold ? (ru ? 'Продана' : 'Sold') : (p.price ? `${site.currency}${p.price} ${site.currencyCode}` : '');
  const metaDesc = clip([facts, priceText, desc].filter(Boolean).join('. '), 300);
  const pathUrl = `${site.origin}/paintings/${p.slug}`;
  const canonical = ru ? `${pathUrl}?lang=ru` : pathUrl;
  const image = p.image ? `${p.image}=w1200` : site.fallbackImage;
  const d = dims(p);
  const ld = {
    '@context': 'https://schema.org',
    '@type': card ? 'Product' : ['Product', 'VisualArtwork'],
    name: title,
    url: canonical,
    image,
    description: desc,
    ...(card ? {} : { artform: 'Painting' }),
    ...(medium ? { artMedium: medium } : {}),
    ...(d ? { width: { '@type': 'QuantitativeValue', value: d.w, unitCode: 'INH' },
              height: { '@type': 'QuantitativeValue', value: d.h, unitCode: 'INH' } } : {}),
    creator: { '@type': 'Person', name: site.artist },
    brand: { '@type': 'Brand', name: site.siteName },
    ...(p.price || p.sold ? { offers: {
      '@type': 'Offer', url: canonical, priceCurrency: site.currencyCode,
      ...(p.price ? { price: p.price } : {}),
      availability: p.sold ? 'https://schema.org/SoldOut' : 'https://schema.org/InStock',
      itemCondition: 'https://schema.org/NewCondition',
      ...(!p.sold && !card ? offerTerms(site) : {}),   // the site's rates and returns are for paintings
    } } : {}),
  };
  const crumbs = {
    '@context': 'https://schema.org', '@type': 'BreadcrumbList',
    itemListElement: [
      { '@type': 'ListItem', position: 1, name: site.siteName, item: site.origin + '/' },
      { '@type': 'ListItem', position: 2, name: title, item: canonical },
    ],
  };
  return {
    lang: ru ? 'ru' : 'en',
    title: `${title} · ${site.siteName}`,
    description: metaDesc,
    ogTitle: `${title} — ${site.artist}`,
    image, canonical, pathUrl,
    price: p.sold ? null : p.price, currencyCode: site.currencyCode,
    availability: p.sold ? 'out of stock' : 'in stock',
    ld: [ld, crumbs],
    noscript: `<h1>${esc(title)}</h1><p>${esc(facts)}${priceText ? ' — ' + esc(priceText) : ''}</p><p>${esc(desc)}</p><p><img src="${esc(image)}" alt="${esc(title)}" width="600"></p>`,
  };
}

// ---- HTML rewriting -----------------------------------------------------
// Sets content on existing <meta>/<link>/<title>, appends what is missing.
export function rewriteShell(res, h, site, extra = {}) {
  const metas = {
    'meta[name="description"]': h.description,
    'meta[property="og:title"]': h.ogTitle,
    'meta[property="og:description"]': h.description,
    'meta[property="og:image"]': h.image,
    'meta[property="og:url"]': h.canonical,
    'meta[property="og:type"]': 'product',
    'meta[name="twitter:title"]': h.ogTitle,
    'meta[name="twitter:description"]': h.description,
    'meta[name="twitter:image"]': h.image,
  };
  const seen = new Set();
  let rw = new HTMLRewriter()
    .on('html', { element: e => { e.setAttribute('lang', h.lang); } })
    .on('title', { element: e => { e.setInnerContent(h.title); } })
    .on('link[rel="canonical"]', { element: e => { e.setAttribute('href', esc(h.canonical)); seen.add('canonical'); } })
    // the shell's own image size/alt describe the generic site picture
    .on('meta[property="og:image:width"], meta[property="og:image:height"], meta[property="og:image:alt"], meta[name="twitter:image:alt"]', { element: e => e.remove() });
  for (const [sel, val] of Object.entries(metas)) {
    // setAttribute escapes only '"' (checked with a synthetic row), so escape & < > too.
    rw = rw.on(sel, { element: e => { e.setAttribute('content', esc(val)); seen.add(sel); } });
  }
  rw = rw.on('head', { element: e => {
    e.onEndTag(end => {
      const add = [];
      for (const [sel, val] of Object.entries(metas)) {
        if (seen.has(sel)) continue;
        const [, attr, name] = sel.match(/\[(name|property)="([^"]+)"\]/);
        add.push(`<meta ${attr}="${name}" content="${esc(val)}">`);
      }
      if (!seen.has('canonical')) add.push(`<link rel="canonical" href="${esc(h.canonical)}">`);
      if (h.price) add.push(`<meta property="product:price:amount" content="${esc(h.price)}">`, `<meta property="product:price:currency" content="${esc(h.currencyCode)}">`);
      add.push(`<meta property="product:availability" content="${esc(h.availability)}">`);
      if (site.languages.includes('ru')) {
        add.push(`<link rel="alternate" hreflang="en" href="${esc(h.pathUrl)}">`,
                 `<link rel="alternate" hreflang="ru" href="${esc(h.pathUrl)}?lang=ru">`,
                 `<link rel="alternate" hreflang="x-default" href="${esc(h.pathUrl)}">`);
      }
      if (extra.noindex) add.push('<meta name="robots" content="noindex">');
      for (const o of h.ld) add.push(`<script type="application/ld+json">${ldJSON(o)}</script>`);
      end.before(add.join('\n'), { html: true });
    });
  } })
    .on('body', { element: e => { e.prepend(`<noscript>${h.noscript}</noscript>`, { html: true }); } });
  return rw.transform(res);
}

// ---- fetching with a 5-minute edge cache ---------------------------------
async function cachedText(url, ctx) {
  const cache = typeof caches !== 'undefined' ? caches.default : null;
  const cacheKey = new Request('https://cache.internal/' + encodeURIComponent(url));
  if (cache) {
    const hit = await cache.match(cacheKey);
    if (hit) return hit.text();
  }
  const res = await fetch(url, { redirect: 'follow', cf: { cacheTtl: CACHE_SECONDS } });
  if (!res.ok) throw new Error(`${url} → ${res.status}`);
  const text = await res.text();
  if (cache) {
    const put = cache.put(cacheKey, new Response(text, { headers: { 'Cache-Control': `max-age=${CACHE_SECONDS}` } }));
    if (ctx && ctx.waitUntil) ctx.waitUntil(put); else await put;
  }
  return text;
}

const htmlHeaders = (status) => ({ status, headers: {
  'Content-Type': 'text/html; charset=utf-8',
  'Cache-Control': `public, max-age=${CACHE_SECONDS}`,
} });

// ---- request handlers ----------------------------------------------------
// shellFetch(): returns the site's index.html as a Response (the Worker fetches
// the origin; the Pages Function asks env.ASSETS).
export async function paintingPage(request, site, ctx, shellFetch, csvUrl) {
  const url = new URL(request.url);
  const m = url.pathname.match(PAINTING_PATH);
  const slug = decodeURIComponent(m[1]).toLowerCase();
  const lang = url.searchParams.get('lang') === 'ru' && site.languages.includes('ru') ? 'ru' : 'en';
  let shell;
  try { shell = await shellFetch(); } catch (e) { return new Response('Temporarily unavailable', { status: 502 }); }
  const shellRes = () => new Response(shell, htmlHeaders(200));
  let paintings;
  try { paintings = paintingsFromCSV(await cachedText(csvUrl || site.csvUrl, ctx)); }
  catch (e) { return shellRes(); }        // sheet unreachable: generic head, page still works
  const p = paintings.find(x => x.slug === slug);
  if (!p) {
    return new HTMLRewriter()
      .on('head', { element: e => e.append('<meta name="robots" content="noindex">', { html: true }) })
      .transform(new Response(shell, htmlHeaders(404)));
  }
  return rewriteShell(shellRes(), headFor(p, site, url, lang), site);
}

export async function sitemap(site, ctx, csvUrl) {
  let paintings = [];
  try { paintings = paintingsFromCSV(await cachedText(csvUrl || site.csvUrl, ctx)); } catch (e) { /* home only */ }
  const ru = site.languages.includes('ru');
  const urls = [`${site.origin}/`, ...paintings.map(p => `${site.origin}/paintings/${encodeURIComponent(p.slug)}`)];
  const body = urls.map(u => `  <url><loc>${esc(u)}</loc>${ru ? `
    <xhtml:link rel="alternate" hreflang="en" href="${esc(u)}"/>
    <xhtml:link rel="alternate" hreflang="ru" href="${esc(u)}?lang=ru"/>` : ''}</url>`).join('\n');
  return new Response(`<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml">
${body}
</urlset>
`, { headers: { 'Content-Type': 'application/xml; charset=utf-8', 'Cache-Control': `public, max-age=${CACHE_SECONDS}` } });
}
