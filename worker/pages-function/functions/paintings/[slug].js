// olgazai.com is a Cloudflare Pages project in Olga's account, so a Worker in
// Sveta's account can't route it. Same code as a Pages Function instead. NOT live:
// #8 copies pages-function/functions/ to the repo root (Pages' functions dir) after
// Sveta says yes; until then this file is only here. /sitemap.xml: functions/sitemap.xml.js.
import SITES from '../../../src/sites.json';
import { paintingPage } from '../../../src/core.js';

export async function onRequestGet({ request, env, waitUntil }) {
  const site = SITES.olga;
  const shell = async () => {
    const r = await env.ASSETS.fetch(new URL('/', request.url));
    if (!r.ok) throw new Error('shell ' + r.status);
    return r.text();
  };
  return paintingPage(request, site, { waitUntil }, shell);
}
