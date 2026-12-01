// Worker for www.sveta-colours.com (GitHub Pages stays the origin). Routes, set in
// #8: www.sveta-colours.com/paintings/* and www.sveta-colours.com/sitemap.xml.
// Fetching "/" from here reaches GitHub Pages directly: "/" is not on a route.
import SITES from './sites.json';
import { PAINTING_PATH, paintingPage, sitemap } from './core.js';

function siteFor(url, env) {
  if (env.SITE && SITES[env.SITE]) return SITES[env.SITE];           // wrangler dev
  return Object.values(SITES).find(s => s.hosts.includes(url.host)) || null;
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const site = siteFor(url, env);
    if (!site) return fetch(request);                                    // not ours: pass through
    // GitHub Pages redirected http → https before the proxy; keep doing that here.
    if (url.protocol === 'http:' && site.hosts.includes(url.host)) {
      url.protocol = 'https:';
      return Response.redirect(url.toString(), 301);
    }
    const shell = async () => {
      const r = await fetch(site.origin + '/', { cf: { cacheTtl: 300 } });
      if (!r.ok) throw new Error('shell ' + r.status);
      return r.text();
    };
    if (url.pathname === '/sitemap.xml') return sitemap(site, ctx, env.CSV_URL);
    if (PAINTING_PATH.test(url.pathname)) return paintingPage(request, site, ctx, shell, env.CSV_URL);
    return fetch(request);
  },
};
