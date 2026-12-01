/* #5 prototype: three layouts of the full painting page inside the real site.
   URL: /?v=a|b|c&p=<slug>[&lang=ru]. Only for screenshots; not shipped. */
(function () {
  const Q = new URLSearchParams(location.search);
  const V = Q.get('v') || 'a';
  const SLUG = Q.get('p') || '';
  const L = {
    'About this painting': 'О картине',
    'Details': 'Подробности',
    'Shipping & delivery': 'Доставка',
    'More from': 'Ещё из коллекции',
    'Previous': 'Предыдущая',
    'Next': 'Следующая',
    'One of a kind, an original': 'Единственный экземпляр, оригинал',
    'Painted by the artist, in Canada': 'Написана автором в Канаде',
    'Write to studio': 'Написать в студию',
    'Ask about this painting': 'Спросить о картине',
    'Commission similar': 'Заказать похожую',
    'All paintings': 'Все картины',
    'Close-ups': 'Фрагменты',
    'Sold': 'Продана',
    'Size': 'Размер', 'Medium': 'Техника', 'Year': 'Год', 'Signed': 'Подпись', 'Collection': 'Коллекция',
    'Original painting': 'Оригинальная картина',
  };
  const tr = s => (RU ? (L[s] || t(s)) : s);

  function find() { return PAINTINGS.find(p => paintingSlug(p) === SLUG) || PAINTINGS[0]; }
  function firstColl(p) { return (p.collections || []).find(c => !CARD_TAGS.includes(c.toLowerCase())); }
  function neighbours(p) {
    const c = firstColl(p);
    const list = c ? collectionItems(c) : PAINTINGS;
    const i = list.indexOf(p);
    return { c, list, prev: list[(i - 1 + list.length) % list.length], next: list[(i + 1) % list.length] };
  }
  const img = (p, w) => p.image ? `${p.image}=w${w}` : '';
  const priceBlock = p => p.sold
    ? `<div class="pp-price sold">${tr('Sold')}</div>`
    : `<div class="pp-price">${CURRENCY}${p.price.toLocaleString()}<span class="price-code">${CURRENCY_CODE}</span></div>`;
  const facts = p => {
    const rows = [];
    const dims = formatDimensions(p); if (dims) rows.push(['Size', dims]);
    if (p.medium) rows.push(['Medium', mediumLabel(p) + (p.surface ? (RU ? ', ' : ' on ') + p.surface.toLowerCase() : '')]);
    if (p.year) rows.push(['Year', p.year]);
    if (p.signed) rows.push(['Signed', p.signed]);
    const c = (p.collections || []).filter(x => !CARD_TAGS.includes(x.toLowerCase()));
    if (c.length) rows.push(['Collection', c.map(collLabel).join(', ')]);
    return `<dl class="pp-facts">${rows.map(([k, v]) => `<dt>${tr(k)}</dt><dd>${v}</dd>`).join('')}</dl>`;
  };
  const trust = p => `<ul class="pp-trust">
      <li>${tr('One of a kind, an original')}</li>
      <li>${tr('Painted by the artist, in Canada')}</li>
      ${p.sold ? '' : `<li>${SHIPPING_NOTE}</li>`}
    </ul>`;
  const cta = p => p.sold
    ? `<button class="pp-btn">${tr('Commission similar')} &rarr;</button>`
    : `<button class="pp-btn">${tr('Ask about this painting')} &rarr;</button>`;
  const crumbs = p => {
    const c = firstColl(p);
    return `<div class="pp-crumbs" role="navigation" aria-label="breadcrumb"><a href="/#paintings">${tr('All paintings')}</a>${c ? ` / <a href="/#collections/${slugify(c)}">${collLabel(c)}</a>` : ''} / <span>${p.title}</span></div>`;
  };
  const more = p => {
    const n = neighbours(p);
    const others = n.list.filter(x => x !== p).slice(0, 4);
    if (!others.length) return '';
    return `<section class="pp-more"><h2>${tr('More from')} ${n.c ? collLabel(n.c) : ''}</h2>
      <div class="pp-more-row">${others.map(x => `<a href="/paintings/${paintingSlug(x)}" class="pp-more-card">
        <img src="${img(x, 600)}" alt="" style="aspect-ratio:${aspectRatioFor(x)}">
        <span class="t">${x.title}</span><span class="m">${x.sold ? tr('Sold') : CURRENCY + x.price.toLocaleString()}</span></a>`).join('')}</div></section>`;
  };
  const prevNext = p => {
    const n = neighbours(p);
    return `<div class="pp-prevnext"><a href="#">&larr; ${tr('Previous')}: ${n.prev.title}</a><a href="#">${tr('Next')}: ${n.next.title} &rarr;</a></div>`;
  };
  const desc = p => p.description ? `<p class="pp-desc">${p.description}</p>` : '';

  // A: Saatchi-like gallery page. Big image left, sticky panel right, tabs below.
  function A(p) {
    return `<article class="pp pp-a">
      ${crumbs(p)}
      <div class="pp-a-top">
        <div class="pp-a-image"><img src="${img(p, 2000)}" alt="${p.title}" style="aspect-ratio:${aspectRatioFor(p)}"></div>
        <aside class="pp-a-panel">
          <h1>${p.title}</h1>
          <div class="pp-sub">${tr('Original painting')} · ${paintingMeta(p)}</div>
          ${priceBlock(p)}
          ${cta(p)}
          ${trust(p)}
        </aside>
      </div>
      <div class="pp-tabs" role="tablist">
        <button class="on">${tr('About this painting')}</button><button>${tr('Details')}</button><button>${tr('Shipping & delivery')}</button>
      </div>
      <div class="pp-tabpanel">${desc(p)}</div>
      ${prevNext(p)}
      ${more(p)}
    </article>`;
  }

  // B: museum catalogue. Image centred on a paper mat with side arrows; a label
  // underneath: description left, facts right. Everything visible, no tabs.
  function B(p) {
    const n = neighbours(p);
    return `<article class="pp pp-b">
      ${crumbs(p)}
      <div class="pp-b-stage">
        <a class="pp-b-arrow" href="#" aria-label="${tr('Previous')}">&larr;</a>
        <div class="pp-b-mat"><img src="${img(p, 2000)}" alt="${p.title}" style="aspect-ratio:${aspectRatioFor(p)}"></div>
        <a class="pp-b-arrow" href="#" aria-label="${tr('Next')}">&rarr;</a>
      </div>
      <header class="pp-b-head"><h1>${p.title}</h1><div class="pp-sub">${paintingMeta(p)}</div></header>
      <div class="pp-b-label">
        <div>${desc(p)}</div>
        <div>${facts(p)}<div class="pp-b-buy">${priceBlock(p)}${cta(p)}</div>${trust(p)}</div>
      </div>
      <div class="pp-b-count">${n.list.indexOf(p) + 1} / ${n.list.length} · ${n.c ? collLabel(n.c) : ''}</div>
      ${more(p)}
    </article>`;
  }

  // C: detail-first. Painting large with three close-up crops beside it (brushwork),
  // compact facts; on phones the price and button stay pinned at the bottom.
  function C(p) {
    const crops = ['22% 30%', '70% 55%', '45% 85%'];
    return `<article class="pp pp-c">
      <div class="pp-c-grid">
        <div class="pp-c-main"><img src="${img(p, 2000)}" alt="${p.title}" style="aspect-ratio:${aspectRatioFor(p)}"></div>
        <div class="pp-c-side">
          ${crumbs(p)}
          <h1>${p.title}</h1>
          <div class="pp-sub">${paintingMeta(p)}</div>
          ${desc(p)}
          <div class="pp-c-crops-label">${tr('Close-ups')}</div>
          <div class="pp-c-crops">${crops.map(pos => `<div class="crop" style="background-image:url('${img(p, 2000)}');background-position:${pos}"></div>`).join('')}</div>
          ${facts(p)}
          ${trust(p)}
        </div>
      </div>
      <div class="pp-c-bar">${priceBlock(p)}${cta(p)}</div>
      ${prevNext(p)}
      ${more(p)}
    </article>`;
  }

  function protoRender() {
    const p = find();
    document.getElementById('app').innerHTML = ({ a: A, b: B, c: C }[V] || A)(p);
    document.title = `${p.title} · ${SITE.name}`;
    document.body.classList.add('proto-' + V);
    if (typeof renderNavCollections === 'function') renderNavCollections();
  }
  const wait = setInterval(() => {
    if (typeof PAINTINGS !== 'undefined' && PAINTINGS.length && PAINTINGS[0].image && document.getElementById('app').innerHTML) {
      clearInterval(wait);
      render = protoRender;   // the page's own re-renders draw the prototype too
      protoRender();
      window.__protoReady = true;
    }
  }, 150);
})();
