import SITES from '../../src/sites.json';
import { sitemap } from '../../src/core.js';

export async function onRequestGet({ waitUntil }) {
  return sitemap(SITES.olga, { waitUntil });
}
