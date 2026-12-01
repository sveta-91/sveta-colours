import SITES from '../worker/src/sites.json';
import { sitemap } from '../worker/src/core.js';

export async function onRequestGet({ waitUntil }) {
  return sitemap(SITES.olga, { waitUntil });
}
