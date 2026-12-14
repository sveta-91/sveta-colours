import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseCSV, paintingsFromCSV, headFor, esc, slugify } from '../src/core.js';

const site = { origin: 'https://www.example.com', siteName: 'Studio', artist: 'Ann', currency: '$', currencyCode: 'CAD',
  languages: ['en', 'ru'], fallbackImage: 'https://www.example.com/og.jpg', description: 'Site description' };

test('CSV: quotes, escaped quotes, commas and newlines inside a field', () => {
  const rows = parseCSV('a,b\r\n"x, ""y""","line1\nline2"\n\n');
  assert.deepEqual(rows, [['a', 'b'], ['x, "y"', 'line1\nline2']]);
});

test('columns by header, case-insensitive; slug column wins, else slugify(title)', () => {
  const ps = paintingsFromCSV('Title,Slug,SOLD,price,image,Title_RU,collection\nNoise and Silence,,no,"$1,200",1abcdefghijklmnopqrstuvwxyz,Шум,"Big City:2,Forest"\nB,custom-b,yes,,,,\n,,,,,,\n');
  assert.equal(ps.length, 2);
  assert.equal(ps[0].slug, 'noise-and-silence');
  assert.equal(ps[0].price, 1200);
  assert.equal(ps[0].titleRu, 'Шум');
  assert.deepEqual(ps[0].collections, ['Big City', 'Forest']);
  assert.equal(ps[0].image, 'https://lh3.googleusercontent.com/d/1abcdefghijklmnopqrstuvwxyz');
  assert.equal(ps[1].slug, 'custom-b');
  assert.equal(ps[1].sold, true);
});

test('head: product offer, sold → SoldOut and no price meta, Russian picks title_ru', () => {
  const [p, s] = paintingsFromCSV('title,price,sold,size,medium,orientation,description,title_ru,description_ru\nA,400,no,16x20 in,acrylic,landscape,Desc,Тест,Описание\nB,300,yes,,,,,,\n');
  const h = headFor(p, site, null, 'en');
  assert.equal(h.ld[0].offers.availability, 'https://schema.org/InStock');
  assert.equal(h.ld[0].offers.price, 400);
  assert.deepEqual([h.ld[0].width.value, h.ld[0].height.value], [20, 16]);   // landscape
  assert.equal(h.canonical, 'https://www.example.com/paintings/a');
  const hs = headFor(s, site, null, 'en');
  assert.equal(hs.ld[0].offers.availability, 'https://schema.org/SoldOut');
  assert.equal(hs.price, null);
  const hr = headFor(p, site, null, 'ru');
  assert.ok(hr.title.startsWith('Тест'));
  assert.equal(hr.canonical, 'https://www.example.com/paintings/a?lang=ru');
  assert.equal(headFor(s, site, null, 'en').image, site.fallbackImage);        // no image → site picture
});

test('escaping helpers', () => {
  assert.equal(esc(`"<a href='x'>&</a>`), '&quot;&lt;a href=&#39;x&#39;&gt;&amp;&lt;/a&gt;');
  assert.equal(slugify('Noise & Silence!'), 'noise-silence');
  const [p] = paintingsFromCSV('title,description\n"Bad </script><b>",x\n');
  const h = headFor(p, site, null, 'en');
  assert.ok(!h.noscript.includes('<b>'));
});

test('offer terms: shipping per country, return policy; none without rates; none when sold', () => {
  const s2 = { ...site, shipping: { rates: { CA: 40, US: 60, other: 90 }, handlingDays: [0, 5], transitDays: { CA: [7, 14] } },
               returns: { days: 14, returnShippingPaidBy: 'buyer' } };
  const [p, sold] = paintingsFromCSV('title,price,sold\nA,400,no\nB,300,yes\n');
  const o = headFor(p, s2, null, 'en').ld[0].offers;
  assert.deepEqual(o.shippingDetails.map(d => [d.shippingDestination.addressCountry, d.shippingRate.value]), [['CA', 40], ['US', 60]]);
  assert.equal(o.shippingDetails[0].deliveryTime.transitTime.maxValue, 14);
  assert.equal(o.shippingDetails[1].deliveryTime.transitTime, undefined);
  assert.equal(o.hasMerchantReturnPolicy.merchantReturnDays, 14);
  assert.deepEqual(o.hasMerchantReturnPolicy.applicableCountry, ['CA', 'US']);
  assert.equal(o.hasMerchantReturnPolicy.returnFees, 'https://schema.org/ReturnFeesCustomerResponsibility');
  assert.equal(headFor(sold, s2, null, 'en').ld[0].offers.shippingDetails, undefined);
  assert.equal(headFor(p, site, null, 'en').ld[0].offers.shippingDetails, undefined);
});

test('greeting card: a product with a price, no painting type, no painting shipping rates or returns', () => {
  const s2 = { ...site, shipping: { rates: { CA: 40 } }, returns: { days: 14 } };
  const [c, p] = paintingsFromCSV('title,price,sold,size,collection\nCardinal,8,no,,Greeting cards\nA,400,no,16x20 in,Forest\n');
  const ld = headFor(c, s2, null, 'en').ld[0];
  assert.equal(ld['@type'], 'Product');
  assert.equal(ld.artform, undefined);
  assert.equal(ld.offers.price, 8);
  assert.equal(ld.offers.shippingDetails, undefined);
  assert.equal(ld.offers.hasMerchantReturnPolicy, undefined);
  assert.deepEqual(headFor(p, s2, null, 'en').ld[0]['@type'], ['Product', 'VisualArtwork']);
  assert.ok(headFor(p, s2, null, 'en').ld[0].offers.shippingDetails);
});
