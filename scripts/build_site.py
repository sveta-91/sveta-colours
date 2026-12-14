#!/usr/bin/env python3
"""Build one artist's site from the shared index.html (docs/olgazai-plan.md).

index.html is shared code plus one block between <!-- SITE:BEGIN --> and
<!-- SITE:END --> that holds everything belonging to one artist. The block is
rendered from sites/<name>/site.json (head tags + the SITE object) and
sites/<name>/theme.css (colour and font tokens). An optional
sites/<name>/site.css goes into a second slot after the shared <style>
(<!-- SITE:CSS:BEGIN --> … <!-- SITE:CSS:END -->) for rules that override it.

  build_site.py sveta --root      rewrite the block in the root index.html
                                  (GitHub Pages serves the root as is)
  build_site.py olga              write dist/ for Cloudflare Pages, with the
                                  admin page (admin/index.html → /admin/) and
                                  the sites/<name>/site.json it reads
  build_site.py olga --strict     the same, but fail while a required link
                                  is still empty or the theme fails
                                  scripts/check_contrast.py (Cloudflare uses this)
  build_site.py --check           fail if the root block is not what
                                  sites/sveta renders, if GitHub Pages would
                                  publish a working file, or if the Worker's
                                  sites.json is out of date (needs node; run
                                  before committing)

Options for local testing:
  --out DIR        output folder (default dist/)
  --dev-csv FILE   copy this CSV into the build and read paintings from it

Standard library only, so the Cloudflare build image needs no installs.
"""
import argparse, base64, html, json, re, shutil, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BEGIN, END = '<!-- SITE:BEGIN', '<!-- SITE:END -->'
# Second slot, after the shared <style>: site.css rules that must win over it.
CSS_BEGIN, CSS_END = '<!-- SITE:CSS:BEGIN', '<!-- SITE:CSS:END -->'
ROOT_SITE = 'sveta'          # the site the root index.html carries
# A real deploy needs these; an empty one means the artist hasn't sent it yet.
REQUIRED = ['contactEmail', 'sheetCsvUrl', 'formEndpoint']


def a(v):
    """Attribute-safe text (keeps & entities the source already uses)."""
    return html.escape(str(v), quote=True).replace('&amp;', '&')


def render_block(cfg, theme):
    h = cfg['head']
    icons = '/icons/'  # the build copies files.icons to <out>/icons, whatever its source path
    og_image = h.get('ogImage')
    lines = [
        '<!-- SITE:BEGIN ===========================================================',
        '     Everything that belongs to one artist lives between these markers:',
        '     identity meta, fonts, theme tokens and the SITE object. The rest of',
        '     the page is shared code. Do not edit this block by hand: it is',
        '     rendered from sites/<site>/ by scripts/build_site.py (the root',
        '     index.html carries sites/sveta, so GitHub Pages needs no build).',
        '     ===================================================================== -->',
        f'<title>{a(h["title"])}</title>',
        '',
        '<!-- SEO -->',
        f'<meta name="description" content="{a(h["description"])}">',
        f'<meta name="author" content="{a(h["author"])}">',
        '',
        '<!-- Open Graph -->',
        f'<meta property="og:title" content="{a(h["ogTitle"])}">',
        f'<meta property="og:description" content="{a(h["ogDescription"])}">',
        '<meta property="og:type" content="website">',
        f'<meta property="og:url" content="{a(h["url"])}">',
        f'<meta property="og:site_name" content="{a(h["siteName"])}">',
        f'<link rel="canonical" href="{a(h["url"])}">',
    ]
    if og_image:
        lines += [
            '<!-- Static on purpose: messenger and social crawlers don\'t run JS. -->',
            f'<meta property="og:image" content="{a(og_image)}">',
            f'<meta property="og:image:width" content="{h["ogImageWidth"]}">',
            f'<meta property="og:image:height" content="{h["ogImageHeight"]}">',
            f'<meta property="og:image:alt" content="{a(h["ogImageAlt"])}">',
        ]
    lines += [
        '',
        '<!-- Twitter Card -->',
        f'<meta name="twitter:card" content="{"summary_large_image" if og_image else "summary"}">',
        f'<meta name="twitter:title" content="{a(h["twitterTitle"])}">',
        f'<meta name="twitter:description" content="{a(h["twitterDescription"])}">',
    ]
    if og_image:
        lines.append(f'<meta name="twitter:image" content="{a(og_image)}">')
    lines += [
        '',
        f'<link rel="icon" type="image/svg+xml" href="{icons}favicon.svg">',
        f'<link rel="icon" type="image/png" sizes="32x32" href="{icons}favicon-32.png">',
        f'<link rel="icon" type="image/png" sizes="16x16" href="{icons}favicon-16.png">',
        f'<link rel="apple-touch-icon" sizes="180x180" href="{icons}apple-touch-icon.png">',
        '',
        '<!-- Fonts -->',
        '<link rel="preconnect" href="https://fonts.googleapis.com">',
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>',
        f'<link rel="preload" as="style" href="{a(h["fontsHref"])}">',
        f'<link href="{a(h["fontsHref"])}" rel="stylesheet">',
        '',
        '<!-- JSON-LD: injected per painting by JS; this is a fallback for the site itself -->',
        '<script type="application/ld+json">',
        json.dumps(h['jsonLd'], indent=2, ensure_ascii=False),
        '</script>',
        '',
        '<style id="site-theme">',
        theme.rstrip('\n'),
        '</style>',
        '',
        '<script>',
        'const SITE = ' + json.dumps(site_for_page(cfg['site']), indent=2, ensure_ascii=False).replace('</', '<\\/') + ';',
        '</script>',
        END,
    ]
    return '\n'.join(lines) + '\n'


def swap_block(page, block):
    i, j = page.index(BEGIN), page.index(END)
    return page[:i] + block + page[j + len(END) + 1:]


def swap_css(page, css):
    i = page.index(CSS_BEGIN)
    j = page.index(CSS_END) + len(CSS_END)
    head = page[i:page.index('-->', i) + 3]          # keep the marker line as is
    body = f'\n<style id="site-css">\n{css.rstrip()}\n</style>' if css.strip() else ''
    return page[:i] + head + body + '\n' + CSS_END + page[j:]


def render_page(shared, cfg, theme, css):
    page = swap_css(swap_block(shared, render_block(cfg, theme)), css)
    return fill_static(page, cfg['site'])


def site_for_page(site):
    """SITE as the page gets it: the contact address only base64-encoded, so it
    never appears in the page source as text (spam harvesters); the page decodes it."""
    out = dict(site)
    if out.get('contactEmail'):
        out['contactEmailB64'] = base64.b64encode(out.pop('contactEmail').encode()).decode()
    return out


def fill_static(page, site):
    """Put SITE values into the static HTML that carries data-site-* markers,
    so crawlers and no-JS readers see this artist's text too."""
    strings = site.get('strings', {})
    look = lambda k: site.get(k) if isinstance(site.get(k), str) else strings.get(k, '')
    page = re.sub(r'(data-site-text="(\w+)">)[^<]*(<)',
                  lambda m: m.group(1) + html.escape(look(m.group(2)), quote=False) + m.group(3), page)
    page = re.sub(r'(data-site-html="(\w+)">).*?(</)',
                  lambda m: m.group(1) + strings.get(m.group(2), '') + m.group(3), page, flags=re.S)
    page = re.sub(r'aria-label="[^"]*"( data-site-aria="(\w+)")',
                  lambda m: f'aria-label="{a(strings.get(m.group(2), ""))}"' + m.group(1), page)
    return page


def load(name):
    d = REPO / 'sites' / name
    cfg = json.loads((d / 'site.json').read_text())
    css = (d / 'site.css').read_text() if (d / 'site.css').exists() else ''
    return cfg, (d / 'theme.css').read_text(), css


def missing(cfg):
    s = cfg['site']
    return [k for k in REQUIRED if not s.get(k)]


# What www.sveta-colours.com may serve; every other tracked file must be in
# _config.yml's exclude list (GitHub Pages publishes the rest of the repo).
PUBLIC = ('index.html', '404.html', 'CNAME', 'favicon.ico', '_config.yml', 'icons/', 'images/',
          'texts/', 'admin/', f'sites/{ROOT_SITE}/site.json')


def unlisted_files():
    """Tracked files that GitHub Pages would publish but the site doesn't need."""
    excluded = re.findall(r'^\s+-\s+(\S+)', (REPO / '_config.yml').read_text(), re.M)
    files = subprocess.run(['git', 'ls-files'], cwd=REPO, capture_output=True, text=True, check=True).stdout.split('\n')
    return [f for f in files if f and not f.startswith('.')          # Pages skips dotfiles
            and not any(f == p or (p.endswith('/') and f.startswith(p)) for p in PUBLIC)
            and not any(f == e or f.startswith(e + '/') for e in excluded)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('site', nargs='?')
    ap.add_argument('--root', action='store_true')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--strict', action='store_true')
    ap.add_argument('--out', default=str(REPO / 'dist'))
    ap.add_argument('--dev-csv')
    args = ap.parse_args()

    shared = (REPO / 'index.html').read_text()

    if args.check:
        cfg, theme, css = load(ROOT_SITE)
        want = render_page(shared, cfg, theme, css)
        if want != shared:
            sys.exit(f'index.html block differs from sites/{ROOT_SITE}: run scripts/build_site.py {ROOT_SITE} --root')
        print(f'ok: index.html carries sites/{ROOT_SITE}')
        extra = unlisted_files()
        if extra:
            sys.exit('these would be published on the site; add them to exclude in _config.yml '
                     '(or to PUBLIC in this script): ' + ', '.join(extra))
        print('ok: only site files are published')
        if not shutil.which('node'):
            sys.exit('node not found: cannot check worker/src/sites.json')
        r = subprocess.run(['node', str(REPO / 'worker' / 'gen-sites.mjs'), '--check'], capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stderr.strip())
        print(r.stdout.strip())
        return

    if not args.site:
        ap.error('name the site (sveta, olga, …); there is no default')
    if not (REPO / 'sites' / args.site / 'site.json').exists():
        ap.error(f'no sites/{args.site}/site.json')
    cfg, theme, css = load(args.site)

    if args.root:
        if args.site != ROOT_SITE:
            ap.error(f'only sites/{ROOT_SITE} goes into the root index.html')
        (REPO / 'index.html').write_text(render_page(shared, cfg, theme, css))
        print(f'index.html block rewritten from sites/{ROOT_SITE}')
        return

    out = Path(args.out)
    if args.dev_csv and not Path(args.dev_csv).is_file():
        ap.error(f'--dev-csv: no file {args.dev_csv}')
    if args.dev_csv:
        cfg['site']['sheetCsvUrl'] = '/data/paintings.csv'
    if args.strict:
        # The theme must pass the contrast check before it can deploy.
        r = subprocess.run([sys.executable, str(REPO / 'scripts' / 'check_contrast.py'), '--site', args.site],
                           capture_output=True, text=True)
        if r.returncode:
            sys.exit('refusing to build: contrast check failed\n' + r.stdout)
    gaps = missing(cfg)
    if gaps:
        msg = f'sites/{args.site}: still empty: {", ".join(gaps)}'
        if args.strict:
            sys.exit('refusing to build: ' + msg)
        print('warning: ' + msg)

    page = render_page(shared, cfg, theme, css)
    if args.site != ROOT_SITE:
        # Source notes in HTML comments are the root artist's working notes;
        # another artist's page source shouldn't carry them.
        page = re.sub(r'<!--(?!\s*SITE:).*?-->', '', page, flags=re.S)

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / 'index.html').write_text(page)
    for key, path in cfg['files'].items():
        p = REPO / path
        dest = out / ('favicon.ico' if key == 'favicon' else key)
        if p.is_dir():
            shutil.copytree(p, dest)
        elif p.is_file():
            shutil.copy2(p, dest)
        else:
            print(f'warning: files.{key}: {path} not found')
    # The admin page (photo manager) and the config it reads at /sites/<name>/site.json.
    (out / 'admin').mkdir()
    shutil.copy2(REPO / 'admin' / 'index.html', out / 'admin' / 'index.html')
    (out / 'sites' / args.site).mkdir(parents=True)
    shutil.copy2(REPO / 'sites' / args.site / 'site.json', out / 'sites' / args.site / 'site.json')
    if args.dev_csv:
        (out / 'data').mkdir()
        shutil.copy2(args.dev_csv, out / 'data' / 'paintings.csv')
    print(f'built sites/{args.site} → {out}')


if __name__ == '__main__':
    main()
