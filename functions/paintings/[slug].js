// olgazai.com is a Cloudflare Pages project in Olga's account, so a Worker in
// Sveta's account can't route it: the same code (worker/src/core.js) runs here as a
// Pages Function. Live since 2026-11-30 (#8). GitHub Pages (sveta-colours.com)
// ignores this folder; its /paintings/* go to the Worker. /sitemap.xml: ../sitemap.xml.js.
import SITES from '../../worker/src/sites.json';
import { paintingPage } from '../../worker/src/core.js';

export async function onRequestGet({ request, env, waitUntil }) {
  const site = SITES.olga;
  const shell = async () => {
    const r = await env.ASSETS.fetch(new URL('/', request.url));
    if (!r.ok) throw new Error('shell ' + r.status);
    return r.text();
  };
  return paintingPage(request, site, { waitUntil }, shell);
}
