"""DOM-derived accessibility tree extractor and viewport screenshot helper for e-commerce pages."""

from __future__ import annotations

# Walks the live DOM, tags interactive elements with `data-rsi-id`, and returns a compact hierarchical tree.
TREE_JS = r"""
() => {
  const shown = el => {
    const s = getComputedStyle(el);
    return s.display !== 'none' && s.visibility !== 'hidden';
  };
  const boxed = el => {
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };
  const onScreen = el => {
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0 && r.right > 0 && r.bottom > 0 && r.left < innerWidth && r.top < innerHeight;
  };
  document.querySelectorAll('[data-rsi-id]').forEach(e => e.removeAttribute('data-rsi-id'));
  const INTER = 'a[href],button,input:not([type=hidden]),select,textarea,summary,label,[role=button],[role=link],[role=tab],[role=menuitem],[role=option],[role=checkbox],[role=radio],[role=switch]';
  const LAND = {HEADER:'banner',NAV:'navigation',MAIN:'main',FOOTER:'contentinfo',ASIDE:'complementary',FORM:'form',DIALOG:'dialog'};
  const name = el => (
    el.getAttribute('aria-label') || el.getAttribute('alt') || el.getAttribute('title') ||
    el.innerText || el.getAttribute('placeholder') || el.value || el.getAttribute('name') || ''
  ).replace(/\s+/g, ' ').trim().slice(0, 120);
  const usable = el => boxed(el) || (el.matches('input[type=radio],input[type=checkbox]') && !el.labels?.length);
  const modal = [...document.querySelectorAll('[aria-modal="true"],dialog[open]')].filter(m => shown(m) && onScreen(m)).pop();
  const lines = [];
  let id = 0;
  const emit = (el, depth) => {
    el.setAttribute('data-rsi-id', String(id));
    const tag = el.tagName, role = el.getAttribute('role'), t = (el.getAttribute('type') || '').toLowerCase();
    const r = role || (tag === 'A' ? 'link' : tag === 'INPUT' ? (t === 'checkbox' || t === 'radio' ? t : 'textbox') : tag.toLowerCase());
    const st = [
      el.disabled ? 'disabled' : '',
      el.checked ? 'checked' : '',
      el.getAttribute('aria-expanded') === 'true' ? 'expanded' : '',
      (tag === 'INPUT' || tag === 'TEXTAREA') && el.value && !['checkbox','radio','submit'].includes(t) ? `value="${el.value.slice(0,40)}"` : '',
      tag === 'SELECT' ? `selected="${(el.selectedOptions[0]||{}).text||''}"` : '',
    ].filter(Boolean).join(' ');
    lines.push(`${'  '.repeat(depth)}[${id++}] ${r} "${name(el)}"${st ? ' ' + st : ''}`);
  };
  const walk = (el, depth) => {
    if (lines.length > 800 || !(el instanceof Element) || !shown(el)) return;
    const tag = el.tagName, role = el.getAttribute('role');
    if (el.matches(INTER)) {
      if (usable(el)) emit(el, depth);
      if (el.querySelector(INTER)) for (const c of el.children) walk(c, depth + 1);
      return;
    }
    let d = depth;
    if (/^H[1-6]$/.test(tag)) {
      if (boxed(el)) lines.push(`${'  '.repeat(depth)}heading "${name(el)}"`);
      if (el.querySelector(INTER)) for (const c of el.children) walk(c, depth + 1);
      return;
    }
    if (tag === 'IMG') {
      const a = el.getAttribute('alt');
      if (a && boxed(el)) lines.push(`${'  '.repeat(depth)}image "${a.slice(0,100)}"`);
      return;
    }
    if (LAND[tag] || ['dialog','navigation','main','banner','contentinfo','region'].includes(role)) {
      lines.push(`${'  '.repeat(depth)}${role || LAND[tag]}`);
      d = depth + 1;
    }
    const own = [...el.childNodes].filter(n => n.nodeType === 3).map(n => n.textContent).join(' ').replace(/\s+/g, ' ').trim();
    if (own && own.length > 1 && boxed(el)) lines.push(`${'  '.repeat(d)}text "${own.slice(0, 200)}"`);
    for (const c of el.children) walk(c, d);
  };
  walk(modal || document.body, 0);
  return {url: location.href, title: document.title, tree: lines.join('\n')};
}
"""
