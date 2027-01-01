"""HTML building blocks of the QA report: page frame, tables, images.

Pages are plain, self-contained HTML: the style sheet and the little
script (sortable tables and a filter box) are written into every page, so
the ``qa/`` directory can be copied anywhere and opened from disk.
"""

import html

__all__ = ['page', 'table', 'image', 'esc', 'fmt']

CSS = """
body { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; margin: 0;
       color: #222; background: #fafafa; font-size: 14px; }
header { background: #2b3a4a; color: #fff; padding: 10px 18px; }
header a { color: #cfe3ff; }
header h1 { font-size: 18px; margin: 0 0 4px 0; }
nav.pn { font-size: 13px; }
nav.pn a { margin-right: 14px; }
main { padding: 10px 18px 40px 18px; }
h2 { font-size: 16px; border-bottom: 1px solid #ccc; padding-bottom: 3px; margin-top: 26px; }
h3 { font-size: 14px; margin-bottom: 4px; }
table.qa { border-collapse: collapse; font-size: 12px; background: #fff; }
table.qa th, table.qa td { border: 1px solid #ddd; padding: 2px 6px; text-align: left;
                           white-space: nowrap; }
table.qa th { background: #eef1f5; cursor: pointer; position: sticky; top: 0; }
table.qa th.sorted-asc::after { content: ' \\25B2'; font-size: 9px; }
table.qa th.sorted-desc::after { content: ' \\25BC'; font-size: 9px; }
tr.warn td { background: #fff4d6; }
tr.bad td { background: #fde2e1; }
tr.muted td { color: #999; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
.scroll { max-height: 480px; overflow: auto; display: inline-block; border: 1px solid #ddd; }
.filter { margin: 4px 0; font-size: 12px; }
.cards { display: flex; flex-wrap: wrap; gap: 14px; }
.card { background: #fff; border: 1px solid #ddd; padding: 8px; width: 340px; }
.card img { max-width: 100%; max-height: 420px; display: block; margin: 0 auto; }
.card .nums { font-size: 12px; color: #444; }
img.plot { max-width: 100%; border: 1px solid #ddd; background: #fff; }
.grid img { max-width: 100%; border: 1px solid #ddd; margin-bottom: 8px; background: #fff; }
.legend { font-size: 12px; color: #555; }
.tag { display: inline-block; padding: 0 5px; border-radius: 3px; font-size: 11px; }
.tag.bad { background: #fde2e1; } .tag.warn { background: #fff4d6; } .tag.ok { background: #e3f4e1; }
pre { background: #fff; border: 1px solid #ddd; padding: 6px; font-size: 12px; overflow: auto; }
"""

JS = """
function qaCell(td) {
  var t = td.getAttribute('data-v'); if (t === null) t = td.textContent.trim();
  var v = parseFloat(t); return (isNaN(v) || !/^[-+]?[0-9.]/.test(t)) ? t.toLowerCase() : v;
}
function qaSort(th) {
  var table = th.closest('table'), body = table.tBodies[0];
  var idx = Array.prototype.indexOf.call(th.parentNode.children, th);
  var asc = !th.classList.contains('sorted-asc');
  Array.prototype.forEach.call(th.parentNode.children, function (h) {
    h.classList.remove('sorted-asc', 'sorted-desc'); });
  th.classList.add(asc ? 'sorted-asc' : 'sorted-desc');
  var rows = Array.prototype.slice.call(body.rows);
  rows.sort(function (a, b) {
    var x = qaCell(a.cells[idx]), y = qaCell(b.cells[idx]);
    if (typeof x !== typeof y) { x = String(x); y = String(y); }
    return (x < y ? -1 : x > y ? 1 : 0) * (asc ? 1 : -1); });
  rows.forEach(function (r) { body.appendChild(r); });
}
function qaFilter(input) {
  var table = document.getElementById(input.getAttribute('data-table'));
  var q = input.value.toLowerCase();
  Array.prototype.forEach.call(table.tBodies[0].rows, function (r) {
    r.style.display = (q === '' || r.textContent.toLowerCase().indexOf(q) >= 0) ? '' : 'none'; });
}
document.addEventListener('click', function (e) {
  if (e.target.tagName === 'TH' && e.target.closest('table.qa')) qaSort(e.target); });
document.addEventListener('keydown', function (e) {
  if (e.target.tagName === 'INPUT') return;
  var a = null;
  if (e.key === 'ArrowLeft' || e.key === 'p') a = document.getElementById('prev');
  if (e.key === 'ArrowRight' || e.key === 'n') a = document.getElementById('next');
  if (e.key === 'u') a = document.getElementById('up');
  if (a && a.href) window.location.href = a.href; });
"""


def esc(text):
    """Escape text for HTML.

    Parameters
    ----------
    text : object
        Anything; converted with ``str``.

    Returns
    -------
    str
        The escaped text.
    """
    return html.escape(str(text), quote=True)


def fmt(v, spec='{:.3g}', none=''):
    """Format a number for a table cell; NaN and None give `none`.

    Parameters
    ----------
    v : object
        The value.
    spec : str, optional
        Format for floats.  Default ``'{:.3g}'``.
    none : str, optional
        Text for missing values.  Default empty.

    Returns
    -------
    str
        The formatted value (not escaped).
    """
    if v is None:
        return none
    try:
        import numpy.ma as ma
        if v is ma.masked:
            return none
    except ImportError:
        pass
    if isinstance(v, (bool,)):
        return 'yes' if v else 'no'
    try:
        import numpy as np
        if isinstance(v, (np.bool_,)):
            return 'yes' if bool(v) else 'no'
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        f = float(v)
        if not np.isfinite(f):
            return none
        return spec.format(f)
    except (TypeError, ValueError):
        return str(v)


def page(title, body, nav=None, subtitle=''):
    """A complete HTML page.

    Parameters
    ----------
    title : str
        Page title (plain text).
    body : str
        HTML of the page content.
    nav : list of tuple, optional
        ``(label, href, id)`` links for the header bar; `id` may be
        ``'prev'``, ``'next'`` or ``'up'`` (keyboard shortcuts: arrow keys
        or p/n, and u) or None.  An empty `href` gives plain text.
        Default none.
    subtitle : str, optional
        HTML shown under the title.  Default none.

    Returns
    -------
    str
        The page.
    """
    links = []
    for label, href, lid in nav or []:
        if href:
            links.append('<a href="{}"{}>{}</a>'.format(esc(href), ' id="{}"'.format(lid) if lid else '',
                                                        esc(label)))
        else:
            links.append('<span style="color:#8899aa;margin-right:14px">{}</span>'.format(esc(label)))
    return ('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>{t}</title><style>{css}</style></head><body>'
            '<header><h1>{t}</h1>{sub}<nav class="pn">{nav}</nav></header>'
            '<main>{body}</main><script>{js}</script></body></html>\n').format(
                t=esc(title), css=CSS, js=JS, body=body, nav=''.join(links),
                sub='<div style="font-size:12px">{}</div>'.format(subtitle) if subtitle else '')


def table(columns, rows, tid, row_classes=None, filter_box=True, scroll=True, numeric=()):
    """A sortable HTML table, optionally with a filter box.

    Parameters
    ----------
    columns : list of str
        Column headings (plain text).
    rows : list of list
        Cell contents, already HTML (escape plain text with :func:`esc`).
    tid : str
        The table's element id (unique in the page).
    row_classes : list of str, optional
        CSS class of each row (``'warn'``, ``'bad'``, ``'muted'`` or '').
        Default none.
    filter_box : bool, optional
        Add a text box that hides the rows not containing its text.
        Default True.
    scroll : bool, optional
        Put the table in a scrolling box of limited height.  Default True.
    numeric : sequence of int, optional
        Columns aligned right.  Default none.

    Returns
    -------
    str
        The HTML.
    """
    out = []
    if filter_box:
        out.append('<div class="filter">filter: <input type="text" data-table="{0}" '
                   'oninput="qaFilter(this)" size="30" placeholder="type to filter the rows">'
                   ' &nbsp;<span class="legend">(click a heading to sort)</span></div>'.format(tid))
    out.append('<div class="{}"><table class="qa" id="{}"><thead><tr>'.format(
        'scroll' if scroll else '', tid))
    out.append(''.join('<th>{}</th>'.format(esc(c)) for c in columns))
    out.append('</tr></thead><tbody>')
    num = set(numeric)
    for i, r in enumerate(rows):
        cls = row_classes[i] if row_classes else ''
        out.append('<tr{}>'.format(' class="{}"'.format(cls) if cls else ''))
        out.append(''.join('<td{}>{}</td>'.format(' class="num"' if j in num else '', c)
                           for j, c in enumerate(r)))
        out.append('</tr>')
    out.append('</tbody></table></div>')
    return ''.join(out)


def image(src, href=None, alt='', cls='plot', width=None):
    """An image, lazily loaded, optionally a link to a bigger version.

    Parameters
    ----------
    src : str
        Image file, relative to the page.
    href : str, optional
        Link target (e.g. the full-size image).  Default `src` itself.
    alt : str, optional
        Alternative text.  Default empty.
    cls : str, optional
        CSS class.  Default ``'plot'``.
    width : int, optional
        Display width in pixels.  Default natural width (up to the page).

    Returns
    -------
    str
        The HTML.
    """
    return '<a href="{h}"><img class="{c}" src="{s}" alt="{a}" loading="lazy"{w}></a>'.format(
        h=esc(href or src), s=esc(src), a=esc(alt), c=cls,
        w=' width="{:d}"'.format(width) if width else '')
