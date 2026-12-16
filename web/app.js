{
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const SVGNS = 'http://www.w3.org/2000/svg';
const store = {
  get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* storage unavailable */ } }
};

/* ---------- previews of statements, equations, figures, sections ---------- */
function preview(id) {
  const t = document.getElementById(id);
  if (!t) return null;
  let c;
  if (t.matches('figure')) c = t.querySelector('figcaption').cloneNode(true);
  else if (t.matches('li')) {
    c = document.createElement('ul');
    c.className = 'items';
    c.append(t.cloneNode(true));
  }
  else c = t.cloneNode(true);
  c.removeAttribute('id');
  $$('[id]', c).forEach(e => e.removeAttribute('id'));
  $$('button,input,.try', c).forEach(e => e.remove());
  return c;
}

const pop = $('#pop');
const canHover = matchMedia('(hover: hover)').matches;
let popFor = null;
function showPop(a) {
  const c = preview(a.dataset.p || a.dataset.t); // terms have a short preview of their own
  if (!c) return;
  popFor = a;
  pop.replaceChildren(c);
  pop.hidden = false;
  const r = a.getBoundingClientRect(), pw = pop.offsetWidth, ph = pop.offsetHeight;
  const left = Math.max(8, Math.min(r.left, innerWidth - pw - 8));
  const below = r.bottom + 8 + ph < innerHeight;
  pop.style.left = left + 'px';
  pop.style.top = (below ? r.bottom + 8 : Math.max(8, r.top - ph - 8)) + 'px';
}
function hidePop() { pop.hidden = true; popFor = null; }
document.addEventListener('mouseover', e => {
  if (!canHover) return;
  const a = e.target.closest('a.ref[data-t]');
  if (a && a !== popFor) showPop(a);
  else if (!a && popFor) hidePop();
});
document.addEventListener('focusin', e => {
  const a = e.target.closest('a.ref[data-t]');
  if (a) showPop(a); else hidePop();
});
addEventListener('scroll', () => { if (popFor && document.activeElement !== popFor) hidePop(); }, { passive: true });

/* ---------- in-page jumps with a way back ---------- */
const back = $('#back');
const trail = [];
function flash(el) {
  el.classList.remove('flash');
  void el.offsetWidth;
  el.classList.add('flash');
}
function jump(id, remember) {
  const t = document.getElementById(id);
  if (!t) return;
  if (remember) { trail.push(scrollY); back.hidden = false; }
  if (t.closest('.proof.closed')) t.closest('.proof').classList.remove('closed');
  t.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' });
  flash(t.matches('h2,h3') ? t : t);
}
document.addEventListener('click', e => {
  const a = e.target.closest('a[href^="#"]');
  if (!a) return;
  e.preventDefault();
  hidePop();
  const inSide = a.closest('#side');
  jump(a.getAttribute('href').slice(1), !inSide);
  if (inSide) closeDrawer();
});
back.addEventListener('click', () => {
  const y = trail.pop();
  if (y !== undefined) scrollTo({ top: y, behavior: 'smooth' });
  back.hidden = trail.length === 0;
});
if (location.hash.length > 1) setTimeout(() => jump(location.hash.slice(1), false), 50);

/* ---------- proofs ---------- */
const proofsBox = $('#proofs');
function setProof(p, open) {
  p.classList.toggle('closed', !open);
  const b = $('.ph', p);
  b.setAttribute('aria-expanded', String(open));
  $('.pt', b).textContent = open ? 'hide' : 'show proof';
}
$$('.proof').forEach(p => {
  setProof(p, true);
  $('.ph', p).addEventListener('click', () => setProof(p, p.classList.contains('closed')));
});
function allProofs(open) { $$('.proof').forEach(p => setProof(p, open)); }
proofsBox.addEventListener('change', () => { allProofs(proofsBox.checked); store.set('phases-proofs', proofsBox.checked ? '1' : '0'); });
if (store.get('phases-proofs') === '0') { proofsBox.checked = false; allProofs(false); }

/* ---------- contents: drawer and current section ---------- */
const tocBtn = $('#tocbtn');
function closeDrawer() { document.body.classList.remove('drawer'); tocBtn.setAttribute('aria-expanded', 'false'); }
tocBtn.addEventListener('click', () => {
  const open = !document.body.classList.contains('drawer');
  document.body.classList.toggle('drawer', open);
  tocBtn.setAttribute('aria-expanded', String(open));
});
const tocLinks = new Map($$('#toc a').map(a => [a.getAttribute('href').slice(1), a]));
const bartitle = $('#bartitle');
const spy = new IntersectionObserver(entries => {
  for (const en of entries) {
    if (!en.isIntersecting) continue;
    const a = tocLinks.get(en.target.id);
    if (!a) continue;
    tocLinks.forEach(x => x.classList.remove('on'));
    a.classList.add('on');
    bartitle.textContent = a.textContent;
  }
}, { rootMargin: '-8% 0px -80% 0px' });
$$('.doc h2[id], .doc h3[id]').forEach(h => spy.observe(h));

/* ---------- graph drawing shared by the two charts ---------- */
function anchor(r, box, a) {
  const x = r.left - box.left, y = r.top - box.top, w = r.width, h = r.height, k = 2.5;
  return { n: [x + w / 2, y], s: [x + w / 2, y + h], e: [x + w, y + h / 2], w: [x, y + h / 2],
    ne: [x + w - k, y + k], nw: [x + k, y + k], se: [x + w - k, y + h - k], sw: [x + k, y + h - k] }[a];
}
function drawEdges(g, edges) {
  const svg = $('svg.edges', g), box = g.getBoundingClientRect();
  const nodes = {};
  $$('.node', g).forEach(n => { nodes[n.dataset.n] = n.getBoundingClientRect(); });
  const out = [];
  svg.replaceChildren();
  edges.forEach(([f, t, fa, ta, route], i) => {
    const p = anchor(nodes[f], box, fa), q = anchor(nodes[t], box, ta);
    let pts = [p, q];
    if (route === 'loop') pts = [p, [p[0] - 16, p[1]], [p[0] - 16, q[1]], q];
    if (route === 'split') { const ym = p[1] + 14; pts = [p, [p[0], ym], [q[0], ym], q]; }
    const [a, b] = [pts[pts.length - 2], pts[pts.length - 1]];
    const L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, ux = (b[0] - a[0]) / L, uy = (b[1] - a[1]) / L;
    const tip = [b[0] - ux, b[1] - uy], base = [tip[0] - 9 * ux, tip[1] - 9 * uy];
    const line = pts.slice(0, -1).concat([base]);
    const gEl = document.createElementNS(SVGNS, 'g');
    gEl.setAttribute('class', 'edge');
    gEl.dataset.i = i;
    const path = document.createElementNS(SVGNS, 'path');
    path.setAttribute('d', 'M' + line.map(v => v[0].toFixed(1) + ',' + v[1].toFixed(1)).join('L'));
    const head = document.createElementNS(SVGNS, 'polygon');
    head.setAttribute('points', [tip, [base[0] + 4.5 * uy, base[1] - 4.5 * ux], [base[0] - 4.5 * uy, base[1] + 4.5 * ux]]
      .map(v => v[0].toFixed(1) + ',' + v[1].toFixed(1)).join(' '));
    gEl.append(path, head);
    svg.append(gEl);
    let best = 0, mid = [(pts[0][0] + q[0]) / 2, (pts[0][1] + q[1]) / 2];
    for (let j = 0; j + 1 < pts.length; j++) {
      const d = Math.hypot(pts[j + 1][0] - pts[j][0], pts[j + 1][1] - pts[j][1]);
      if (d > best) { best = d; mid = [(pts[j][0] + pts[j + 1][0]) / 2, (pts[j][1] + pts[j + 1][1]) / 2]; }
    }
    out.push(mid);
  });
  return out;
}

/* ---------- Figure: the logical structure ---------- */
const road = $('#road');
if (road) {
  const edges = JSON.parse(road.dataset.edges);
  const panel = $('#roadpanel');
  const inn = {}, outs = {};
  edges.forEach(([f, t]) => { (outs[f] ??= []).push(t); (inn[t] ??= []).push(f); });
  const reach = (s, adj) => { const seen = new Set(), st = [s]; while (st.length) { const x = st.pop(); for (const y of adj[x] || []) if (!seen.has(y)) { seen.add(y); st.push(y); } } return seen; };
  let current = 'T12';
  function paint() {
    const anc = reach(current, inn), desc = reach(current, outs);
    $$('.node', road).forEach(n => {
      const k = n.dataset.n;
      n.classList.toggle('sel', k === current);
      n.classList.toggle('anc', anc.has(k));
      n.classList.toggle('desc', desc.has(k));
      n.classList.toggle('dim', k !== current && !anc.has(k) && !desc.has(k));
      n.setAttribute('aria-pressed', String(k === current));
    });
    $$('.edge', road).forEach(e => {
      const [f, t] = edges[e.dataset.i];
      const ea = anc.has(f) && (t === current || anc.has(t));
      const ed = desc.has(t) && (f === current || desc.has(f));
      e.setAttribute('class', 'edge' + (ea ? ' ea' : ed ? ' ed' : ' dim'));
    });
    const node = $(`.node[data-n="${current}"]`, road);
    const id = node.dataset.t, c = preview(id);
    const head = document.createElement('div');
    head.className = 'gp-h';
    const name = document.createElement('span');
    name.textContent = `Its proof uses ${anc.size} of the boxes; ${desc.size} rely on it.`;
    const go = document.createElement('a');
    go.href = '#' + id;
    go.textContent = 'Read it in the text';
    head.append(name, go);
    panel.replaceChildren(head);
    if (c) panel.append(c);
  }
  $$('.node', road).forEach(n => n.addEventListener('click', () => { current = n.dataset.n; paint(); }));
  const draw = () => { drawEdges(road, edges); paint(); };
  const roadRO = new ResizeObserver(draw);
  roadRO.observe(road);
}

/* ================= the figures on the torus ================= */
const Tor = window.Torus;
const TAU = Tor.TAU, PI = Math.PI;
const G = 120; // samples per side; vortices sit near corners of these cells (Tor.snap)

/* colours: the stylesheet tokens, resolved for the current theme */
const probe = document.createElement('span');
probe.hidden = true;
document.body.append(probe);
function cssColor(name) { probe.style.color = `var(${name})`; return getComputedStyle(probe).color; }
function isDark() { const c = cssColor('--sheet').match(/\d+/g).map(Number); return c[0] + c[1] + c[2] < 300; }
function oklch(L, C, h) {
  const a = C * Math.cos(h), b = C * Math.sin(h);
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3;
  const f = x => { x = Math.max(0, Math.min(1, x)); return Math.round(255 * (x <= 0.0031308 ? 12.92 * x : 1.055 * x ** (1 / 2.4) - 0.055)); };
  return [f(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s),
    f(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
    f(-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s)];
}
let pal = null;
function palette() {
  const dark = isDark(), hue = [], shade = [];
  for (let k = 0; k < 360; k++) hue.push(oklch(dark ? 0.52 : 0.83, dark ? 0.085 : 0.095, k * PI / 180));
  for (let k = 0; k < 256; k++) {
    const t = k / 255;
    shade.push(oklch(dark ? 0.27 + 0.42 * t : 0.97 - 0.40 * t, 0.012 + 0.05 * t, 4.45));
  }
  pal = { hue, shade, ink: cssColor('--ink'), ink2: cssColor('--ink2'), acc: cssColor('--acc'), blue: cssColor('--blue'),
    sheet: cssColor('--sheet'), vio: cssColor('--vio'), panel: cssColor('--panel'), grn: cssColor('--grn') };
}
palette();
const redraws = [];
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { palette(); redraws.forEach(f => f()); });

/* a canvas showing a square of the plane (or a rectangle, for the dipole) */
function plot(cv, box, pad) {
  const ctx = cv.getContext('2d'), P = { cv, ctx, box, pad: Object.assign({ l: 30, r: 10, t: 10, b: 24 }, pad) };
  P.resize = () => {
    const w = cv.clientWidth, h = cv.clientHeight, dpr = devicePixelRatio || 1;
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    P.w = w; P.h = h;
    P.sx = (w - P.pad.l - P.pad.r) / (box[2] - box[0]);
    P.sy = (h - P.pad.t - P.pad.b) / (box[3] - box[1]);
  };
  P.X = x => P.pad.l + (x - box[0]) * P.sx;
  P.Y = y => P.h - P.pad.b - (y - box[1]) * P.sy;
  P.inv = (px, py) => [box[0] + (px - P.pad.l) / P.sx, box[1] + (P.h - P.pad.b - py) / P.sy];
  P.resize();
  return P;
}
const off = document.createElement('canvas');
/* paint n x n values (row 0 at the bottom) with colour(index) over the plotted square */
function paintGrid(P, n, colour) {
  off.width = n; off.height = n;
  const octx = off.getContext('2d'), img = octx.createImageData(n, n);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const c = colour(j * n + i), o = 4 * ((n - 1 - j) * n + i);
    img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255;
  }
  octx.putImageData(img, 0, 0);
  const { ctx, box } = P;
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, P.X(box[0]), P.Y(box[3]), P.X(box[2]) - P.X(box[0]), P.Y(box[1]) - P.Y(box[3]));
}
const hueOf = psi => pal.hue[((Math.round(psi * 180 / PI) % 360) + 360) % 360];
function shadeOf(phi) {
  let lo = Infinity, hi = -Infinity;
  for (const v of phi) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const r = hi - lo || 1;
  return k => pal.shade[Math.round(255 * (phi[k] - lo) / r)];
}
/* the frame: edges, chevrons for the identifications, tick labels */
function frame(P, labels) {
  const { ctx, box } = P, x0 = P.X(box[0]), x1 = P.X(box[2]), y0 = P.Y(box[1]), y1 = P.Y(box[3]);
  ctx.strokeStyle = pal.ink2; ctx.lineWidth = 1;
  ctx.strokeRect(x0, y1, x1 - x0, y0 - y1);
  ctx.fillStyle = pal.ink2;
  ctx.font = '13px KaTeX_Main, "STIX Two Text", serif';
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  labels.x.forEach(([v, t]) => ctx.fillText(t, P.X(v), y0 + 5));
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  labels.y.forEach(([v, t]) => ctx.fillText(t, x0 - 6, P.Y(v)));
  if (!labels.chevrons) return;
  const chev = (x, y, dx, dy, k) => { // k chevrons pointing along (dx, dy)
    for (let q = 0; q < k; q++) {
      const cx = x + (q - (k - 1) / 2) * 7 * dx, cy = y + (q - (k - 1) / 2) * 7 * dy;
      ctx.beginPath();
      ctx.moveTo(cx - 5 * dx - 4 * dy, cy - 5 * dy + 4 * dx); ctx.lineTo(cx, cy); ctx.lineTo(cx - 5 * dx + 4 * dy, cy - 5 * dy - 4 * dx);
      ctx.stroke();
    }
  };
  ctx.strokeStyle = pal.ink; ctx.lineWidth = 1.4;
  const xm = (x0 + x1) / 2, ym = (y0 + y1) / 2;
  chev(xm, y0, 1, 0, 1); chev(xm, y1, 1, 0, 1); chev(x0, ym, 0, -1, 2); chev(x1, ym, 0, -1, 2);
}
const ticks = (a, b) => [[a, a === 0 ? '0' : '−π/2'], [a + PI, a === 0 ? 'π' : 'π/2'], [b, a === 0 ? '2π' : '3π/2']];
/* an oriented segment, with an arrowhead at its middle */
function arrowSeg(P, a, b, colour, width, head) {
  const { ctx } = P, x1 = P.X(a[0]), y1 = P.Y(a[1]), x2 = P.X(b[0]), y2 = P.Y(b[1]);
  ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.lineCap = 'round';
  ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  const L = Math.hypot(x2 - x1, y2 - y1);
  if (!head || L < 22) return;
  const ux = (x2 - x1) / L, uy = (y2 - y1) / L;
  arrowHead(ctx, (x1 + x2) / 2 + 5 * ux, (y1 + y2) / 2 + 5 * uy, ux, uy, colour, width);
}
/* an arrowhead with its tip at (mx, my), pointing along the unit vector (ux, uy), in pixels */
function arrowHead(ctx, mx, my, ux, uy, colour, width) {
  const s = 4 + width;
  ctx.fillStyle = colour;
  ctx.beginPath();
  ctx.moveTo(mx, my); ctx.lineTo(mx - s * ux - 0.6 * s * uy, my - s * uy + 0.6 * s * ux); ctx.lineTo(mx - s * ux + 0.6 * s * uy, my - s * uy - 0.6 * s * ux);
  ctx.fill();
}
function drawCut(P, pieces, colour, width, dashed) {
  const { ctx, box } = P;
  ctx.save();
  ctx.beginPath(); ctx.rect(P.X(box[0]), P.Y(box[3]), P.X(box[2]) - P.X(box[0]), P.Y(box[1]) - P.Y(box[3])); ctx.clip();
  if (dashed) ctx.setLineDash([6, 5]);
  pieces.forEach(([a, b]) => arrowSeg(P, a, b, colour, width, !dashed));
  ctx.restore();
}
/* vortices: dot for positive, ring for negative, with copies on identified edges */
function drawVortex(P, v, positive, label, selected) {
  const { ctx, box } = P, span = box[2] - box[0];
  for (const dx of [-span, 0, span]) for (const dy of [-span, 0, span]) {
    const x = v[0] + dx, y = v[1] + dy;
    if (x < box[0] - 1e-9 || x > box[2] + 1e-9 || y < box[1] - 1e-9 || y > box[3] + 1e-9) continue;
    const px = P.X(x), py = P.Y(y);
    if (selected && !dx && !dy) { ctx.strokeStyle = pal.acc; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(px, py, 11, 0, TAU); ctx.stroke(); }
    ctx.lineWidth = 2; ctx.strokeStyle = pal.ink; ctx.fillStyle = positive ? pal.ink : pal.sheet;
    ctx.beginPath(); ctx.arc(px, py, 5.5, 0, TAU); ctx.fill(); ctx.stroke();
    if (label && !dx && !dy) {
      ctx.font = 'italic 13px KaTeX_Main, "STIX Two Text", serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
      ctx.lineWidth = 3; ctx.strokeStyle = pal.sheet; ctx.strokeText(label, px + 7, py - 4);
      ctx.fillStyle = pal.ink; ctx.fillText(label, px + 7, py - 4);
    }
  }
}
/* an arrow for one value of u */
function arrow(P, x, y, a, len) {
  const { ctx } = P, cx = P.X(x), cy = P.Y(y), ux = Math.cos(a), uy = -Math.sin(a);
  ctx.beginPath(); ctx.moveTo(cx - len * ux, cy - len * uy); ctx.lineTo(cx + len * ux, cy + len * uy); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(cx + len * ux, cy + len * uy);
  ctx.lineTo(cx + len * ux - 4 * ux - 2.4 * uy, cy + len * uy - 4 * uy + 2.4 * ux);
  ctx.lineTo(cx + len * ux - 4 * ux + 2.4 * uy, cy + len * uy - 4 * uy - 2.4 * ux); ctx.fill();
}
function drawArrows(P, phase, n) {
  const { ctx, box } = P, h = (box[2] - box[0]) / n, len = Math.min(P.sx, P.sy) * h * 0.36;
  ctx.strokeStyle = pal.ink; ctx.fillStyle = pal.ink; ctx.lineWidth = 1.1;
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const x = box[0] + (i + 0.5) * h, y = box[1] + (j + 0.5) * h;
    arrow(P, x, y, phase(x, y), len);
  }
}
const fmt = (x, d = 2) => (Math.abs(x) < 5e-13 ? 0 : x).toFixed(d).replace('-', '−');
const vec = (v, d = 0) => '(' + v.map(x => fmt(x, d)).join(', ') + ')';
const inPi = x => fmt(x / PI, 2) + 'π';
const vecPi = v => '(' + v.map(inPi).join(', ') + ')';
function segButtons(root, attr, onChange) {
  const bs = $$(`[data-${attr}]`, root);
  bs.forEach(b => b.addEventListener('click', () => {
    bs.forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    onChange(b.dataset[attr]);
  }));
}
function whenVisible(el, draw) { // draw now, again on resize and on a change of theme (not while the canvas has no size)
  const go = () => { if (el.clientWidth) draw(); };
  new ResizeObserver(go).observe(el);
  redraws.push(go);
}
const SQ = [0, 0, TAU, TAU];
const sqLabels = { x: ticks(0, TAU), y: ticks(0, TAU), chevrons: true };
const snapAll = vs => vs.map(v => Tor.snap(v, G));

/* ---------- the torus in space: x runs along the long circles, y along the short ones ---------- */
const RB = 2, RS = 0.82;
function torusSpace(cv, NX = 72, NY = 30) {
  const ctx = cv.getContext('2d'), V = { yaw: 0.55, elev: 0.95 };
  const pt = (x, y, lift) => { const r = RS + lift, c = RB + r * Math.cos(y); return [c * Math.cos(x), c * Math.sin(x), r * Math.sin(y)]; };
  const nrm = (x, y) => [Math.cos(y) * Math.cos(x), Math.cos(y) * Math.sin(x), Math.sin(y)];
  const ex = x => [-Math.sin(x), Math.cos(x), 0];
  const ey = (x, y) => [-Math.sin(y) * Math.cos(x), -Math.sin(y) * Math.sin(x), Math.cos(y)];
  const cell = (x, y) => { const i = Math.floor(((x % TAU) + TAU) % TAU / TAU * NX) % NX, j = Math.floor(((y % TAU) + TAU) % TAU / TAU * NY) % NY; return j * NX + i; };
  V.turn = (dx, dy) => { V.yaw += dx; V.elev = Math.max(0.12, Math.min(1.5, V.elev + dy)); };
  /* o: { colour(k) on a G x G grid, phase(x, y) for arrows or null, cuts: [{ pieces, colour, width, dashed }], vortices: [{ v, positive, label }] } */
  V.draw = o => {
    const w = cv.clientWidth, h = cv.clientHeight, dpr = devicePixelRatio || 1;
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const s = 0.96 * Math.min(w, h) / (2 * (RB + RS)), cx = w / 2, cy = h / 2;
    const cw = Math.cos(V.yaw), sw = Math.sin(V.yaw), ce = Math.cos(V.elev), se = Math.sin(V.elev);
    const rot = p => [cw * p[0] - sw * p[1], sw * p[0] + cw * p[1], p[2]];
    const toward = q => -ce * q[1] + se * q[2], up = q => se * q[1] + ce * q[2];
    const scr = p => { const q = rot(p); return [cx + s * q[0], cy - s * up(q), toward(q)]; };
    const facing = n => toward(rot(n)) > 0;
    const Lx = -0.42, Ly = 0.55, Lz = 0.72;
    const light = n => { const q = rot(n); return Math.max(0, Lx * q[0] + Ly * up(q) + Lz * toward(q)); };
    const att = Array.from({ length: NX * NY }, () => []);
    if (o.phase) for (let j = 1; j < NY; j += 3) for (let i = 1; i < NX; i += 3) {
      const x = (i + 0.5) * TAU / NX, y = (j + 0.5) * TAU / NY;
      att[j * NX + i].push({ k: 'arrow', x, y });
    }
    for (const c of o.cuts || []) {
      let par = 0;
      for (const [a, b] of c.pieces) {
        const L = Math.hypot(b[0] - a[0], b[1] - a[1]), n = Math.max(1, Math.ceil(L / 0.07));
        for (let q = 0; q < n; q++, par++) {
          if (c.dashed && par % 2) continue;
          const p0 = [a[0] + (b[0] - a[0]) * q / n, a[1] + (b[1] - a[1]) * q / n], p1 = [a[0] + (b[0] - a[0]) * (q + 1) / n, a[1] + (b[1] - a[1]) * (q + 1) / n];
          att[cell((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)].push({ k: 'seg', p0, p1, c, head: !c.dashed && q === Math.floor(n / 2) && L > 0.5 });
        }
      }
    }
    for (const v of o.vortices || []) att[cell(v.v[0], v.v[1])].push({ k: 'vortex', v });
    const quads = [];
    for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
      const xc = (i + 0.5) * TAU / NX, yc = (j + 0.5) * TAU / NY, n = nrm(xc, yc);
      if (!facing(n)) continue;
      quads.push({ i, j, xc, yc, n, d: scr(pt(xc, yc, 0))[2] });
    }
    quads.sort((a, b) => a.d - b.d);
    const Gc = o.G || G;
    for (const q of quads) {
      const x0 = q.i * TAU / NX, x1 = (q.i + 1) * TAU / NX, y0 = q.j * TAU / NY, y1 = (q.j + 1) * TAU / NY;
      const cs = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(([x, y]) => scr(pt(x, y, 0)));
      const ii = Math.min(Gc - 1, Math.floor(q.xc / TAU * Gc)), jj = Math.min(Gc - 1, Math.floor(q.yc / TAU * Gc));
      const base = o.colour(jj * Gc + ii), f = 0.66 + 0.42 * light(q.n);
      const col = `rgb(${Math.min(255, base[0] * f) | 0},${Math.min(255, base[1] * f) | 0},${Math.min(255, base[2] * f) | 0})`;
      ctx.fillStyle = col; ctx.strokeStyle = col; ctx.lineWidth = 0.7;
      ctx.beginPath(); cs.forEach((c, k) => (k ? ctx.lineTo(c[0], c[1]) : ctx.moveTo(c[0], c[1]))); ctx.closePath(); ctx.fill(); ctx.stroke();
      for (const a of att[q.j * NX + q.i]) {
        if (a.k === 'arrow') {
          const psi = o.phase(a.x, a.y), e1 = ex(a.x), e2 = ey(a.x, a.y), L = 0.12;
          const d = [0, 1, 2].map(m => Math.cos(psi) * e1[m] + Math.sin(psi) * e2[m]), b = pt(a.x, a.y, 0.02);
          const t0 = scr(b.map((v, m) => v - L * d[m])), t1 = scr(b.map((v, m) => v + L * d[m]));
          ctx.strokeStyle = pal.ink; ctx.lineWidth = 1.1;
          ctx.beginPath(); ctx.moveTo(t0[0], t0[1]); ctx.lineTo(t1[0], t1[1]); ctx.stroke();
          const ll = Math.hypot(t1[0] - t0[0], t1[1] - t0[1]);
          if (ll > 4) { const hs = Math.min(3.6, ll * 0.45); arrowHead(ctx, t1[0], t1[1], (t1[0] - t0[0]) / ll, (t1[1] - t0[1]) / ll, pal.ink, hs - 4); }
        } else if (a.k === 'seg') {
          const t0 = scr(pt(a.p0[0], a.p0[1], 0.015)), t1 = scr(pt(a.p1[0], a.p1[1], 0.015));
          ctx.strokeStyle = a.c.colour; ctx.lineWidth = a.c.width; ctx.lineCap = 'round';
          ctx.beginPath(); ctx.moveTo(t0[0], t0[1]); ctx.lineTo(t1[0], t1[1]); ctx.stroke();
          const ll = Math.hypot(t1[0] - t0[0], t1[1] - t0[1]);
          if (a.head && ll > 0.5) arrowHead(ctx, t1[0] + 4 * (t1[0] - t0[0]) / ll, t1[1] + 4 * (t1[1] - t0[1]) / ll, (t1[0] - t0[0]) / ll, (t1[1] - t0[1]) / ll, a.c.colour, a.c.width);
        } else {
          const p = scr(pt(a.v.v[0], a.v.v[1], 0.02));
          dotAt(ctx, p[0], p[1], a.v.positive, a.v.label);
        }
      }
    }
  };
  return V;
}
/* a vortex at a pixel: dot for positive, ring for negative */
function dotAt(ctx, px, py, positive, label, selected, r) {
  r = r || 5.5;
  if (selected) { ctx.strokeStyle = pal.acc; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(px, py, r + 5.5, 0, TAU); ctx.stroke(); }
  ctx.lineWidth = r > 3 ? 2 : 1.2; ctx.strokeStyle = pal.ink; ctx.fillStyle = positive ? pal.ink : pal.sheet;
  ctx.beginPath(); ctx.arc(px, py, r, 0, TAU); ctx.fill(); ctx.stroke();
  if (label) {
    ctx.font = 'italic 13px KaTeX_Main, "STIX Two Text", serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
    ctx.lineWidth = 3; ctx.strokeStyle = pal.sheet; ctx.strokeText(label, px + 7, py - 4);
    ctx.fillStyle = pal.ink; ctx.fillText(label, px + 7, py - 4);
  }
}
/* drag or the arrow keys turn a torus in space while active() */
function spin(cv, V, active, redraw) {
  let last = null;
  cv.addEventListener('pointerdown', e => { if (!active()) return; last = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); e.preventDefault(); });
  cv.addEventListener('pointermove', e => {
    if (!active()) return;
    cv.style.cursor = 'grab';
    if (!last) return;
    V.turn((e.clientX - last[0]) * 0.012, (e.clientY - last[1]) * 0.01);
    last = [e.clientX, e.clientY];
    redraw();
  });
  const end = () => { last = null; };
  cv.addEventListener('pointerup', end);
  cv.addEventListener('pointercancel', end);
  cv.addEventListener('keydown', e => {
    if (!active()) return;
    const d = { ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, -0.1], ArrowDown: [0, 0.1] }[e.key];
    if (!d) return;
    V.turn(d[0], d[1]); redraw(); e.preventDefault();
  });
}
/* an offscreen picture of n x n values, row 0 at the bottom */
function gridImage(n, colour) {
  const c = document.createElement('canvas');
  c.width = n; c.height = n;
  const x = c.getContext('2d'), img = x.createImageData(n, n);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const v = colour(j * n + i), o = 4 * ((n - 1 - j) * n + i);
    img.data[o] = v[0]; img.data[o + 1] = v[1]; img.data[o + 2] = v[2]; img.data[o + 3] = 255;
  }
  x.putImageData(img, 0, 0);
  return c;
}

/* ---------- Figure: a map and a shortest cut ---------- */
const fieldCv = $('#fieldcv');
if (fieldCv) {
  const pair = { P: snapAll([[1.25 * PI, PI]]), N: snapAll([[0.75 * PI, PI]]) };
  const presets = [
    { P: [], N: [], D: [1, 0], name: 'Winding (1, 0), no vortices' },
    { P: [], N: [], D: [1, 2], name: 'Winding (1, 2), no vortices' },
    { P: pair.P, N: pair.N, D: [0, 0], name: 'One pair of vortices at distance π/2, no winding' },
    { P: pair.P, N: pair.N, D: [1, 0], name: 'The same pair, with winding (1, 0)' },
  ];
  let cur = 0, view = 'flat';
  const P = plot(fieldCv, SQ), out = $('#fieldout'), showCut = $('#fieldcut'), V3 = torusSpace(fieldCv);
  function draw() {
    const pr = presets[cur], F = Tor.makeField(pr.P, pr.N, pr.D[0], pr.D[1]), psi = F.grid(G);
    const K = [-pr.D[1], pr.D[0]], sol = Tor.solve(pr.P, pr.N, K), rel = Tor.relaxed(pr.P, pr.N), cut = Tor.wrapAll(sol.segs);
    if (view === 'space') {
      V3.draw({ colour: k => hueOf(psi[k]), phase: F.phase, cuts: showCut.checked ? [{ pieces: cut, colour: pal.acc, width: 3.2 }] : [],
        vortices: pr.P.map(v => ({ v, positive: true })).concat(pr.N.map(v => ({ v, positive: false }))) });
    } else {
      P.resize();
      P.ctx.clearRect(0, 0, P.w, P.h);
      paintGrid(P, G, k => hueOf(psi[k]));
      drawArrows(P, F.phase, 12);
      if (showCut.checked) drawCut(P, cut, pal.acc, 3.2);
      pr.P.forEach(v => drawVortex(P, v, true));
      pr.N.forEach(v => drawVortex(P, v, false));
      frame(P, sqLabels);
    }
    out.innerHTML = `${pr.name}. Shortest cut: length ${fmt(sol.len)}, so <i>Σ</i>(<i>u</i>) = 2π · ${fmt(sol.len)} = ${fmt(TAU * sol.len)}`
      + ` = ${fmt(TAU * sol.len / PI / PI, 3)}π². Without the winding condition: <i>Σ</i><sup>′</sup>(<i>u</i>) = ${fmt(TAU * rel.len)}.`
      + (view === 'space' ? ' Drag the torus to turn it.' : '');
  }
  const fig = fieldCv.closest('figure');
  segButtons($('#fieldctl'), 'fp', v => { cur = +v; draw(); });
  segButtons(fig, 'fv', v => { view = v; fieldCv.style.touchAction = v === 'space' ? 'none' : ''; draw(); });
  showCut.addEventListener('change', draw);
  spin(fieldCv, V3, () => view === 'space', draw);
  whenVisible(fieldCv, draw);
}

/* ---------- Figure: the current of a map as a flow ---------- */
const flowCv = $('#flowcv');
if (flowCv) {
  const y0 = 0.62 * PI, wd = 0.5 * PI, smooth = t => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t));
  const pair = { P: snapAll([[1.25 * PI, PI]]), N: snapAll([[0.75 * PI, PI]]) };
  const two = { P: snapAll([[1.35 * PI, 0.55 * PI], [0.6 * PI, 1.45 * PI]]), N: snapAll([[0.55 * PI, 0.5 * PI], [1.45 * PI, 1.5 * PI]]) };
  const presets = [
    { P: [], N: [], D: [1, 0], name: 'The map <i>e</i><sup><i>ix</i></sup>' },
    { P: pair.P, N: pair.N, D: [0, 0], name: 'A pair of vortices' },
    { P: pair.P, N: pair.N, D: [1, 0], name: 'The pair times <i>e</i><sup><i>ix</i></sup>' },
    { P: two.P, N: two.N, D: [0, 1], name: 'Two pairs, with degrees (0, 1) on the edges' },
    { P: [], N: [], D: [0, -1], collar: true, name: 'The map <i>v<sub>c</sub></i> for the horizontal circle <i>c</i> at height 0.62π, with its collar above it' },
  ];
  const h = TAU / G;
  presets.forEach(pr => {
    let psi;
    if (pr.collar) {
      psi = new Float64Array(G * G);
      for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) psi[j * G + i] = -TAU * smooth(((j + 0.5) * h - y0) / wd);
      pr.cut = [[[0, y0], [TAU, y0]]];
    } else {
      psi = Tor.makeField(pr.P, pr.N, pr.D[0], pr.D[1]).grid(G);
      pr.cut = Tor.wrapAll(Tor.solve(pr.P, pr.N, [-pr.D[1], pr.D[0]]).segs);
    }
    const vx = new Float32Array(G * G), vy = new Float32Array(G * G), at = (i, j) => psi[((j + G) % G) * G + (i + G) % G];
    for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
      const gx = Tor.wrap(at(i + 1, j) - at(i - 1, j)) / (2 * h), gy = Tor.wrap(at(i, j + 1) - at(i, j - 1)) / (2 * h);
      vx[j * G + i] = -gy; vy[j * G + i] = gx; // X = (-j2, j1)
    }
    Object.assign(pr, { psi, vx, vy });
  });
  let cur = 0, img = null, playing = !matchMedia('(prefers-reduced-motion: reduce)').matches, visible = false, last = 0;
  const P = plot(flowCv, SQ), out = $('#flowout'), showCut = $('#flowcut'), play = $('#flowplay');
  const X = (x, y) => { // bilinear interpolation of the cell values
    const pr = presets[cur], u = x / h - 0.5, v = y / h - 0.5, i = Math.floor(u), j = Math.floor(v), a = u - i, b = v - j;
    const k = (ii, jj) => ((jj % G + G) % G) * G + ((ii % G) + G) % G;
    const k00 = k(i, j), k10 = k(i + 1, j), k01 = k(i, j + 1), k11 = k(i + 1, j + 1);
    return [(1 - a) * (1 - b) * pr.vx[k00] + a * (1 - b) * pr.vx[k10] + (1 - a) * b * pr.vx[k01] + a * b * pr.vx[k11],
      (1 - a) * (1 - b) * pr.vy[k00] + a * (1 - b) * pr.vy[k10] + (1 - a) * b * pr.vy[k01] + a * b * pr.vy[k11]];
  };
  const NP = 340, px = new Float32Array(NP), py = new Float32Array(NP), age = new Float32Array(NP), life = new Float32Array(NP);
  function spawn(k, anyAge) {
    for (let t = 0; t < 40; t++) {
      const x = Math.random() * TAU, y = Math.random() * TAU, v = X(x, y), sp = Math.hypot(v[0], v[1]);
      if (Math.random() < Math.min(1, sp / 0.7) || t === 39) { px[k] = x; py[k] = y; break; }
    }
    life[k] = 2.5 + 3 * Math.random();
    age[k] = anyAge ? Math.random() * life[k] : 0;
  }
  const reset = () => { for (let k = 0; k < NP; k++) spawn(k, true); };
  function step(dt) {
    const pr = presets[cur];
    for (let k = 0; k < NP; k++) {
      const v = X(px[k], py[k]), sp = Math.hypot(v[0], v[1]), f = 0.55 * Math.min(1, 3 / (sp || 1));
      px[k] = ((px[k] + dt * f * v[0]) % TAU + TAU) % TAU;
      py[k] = ((py[k] + dt * f * v[1]) % TAU + TAU) % TAU;
      age[k] += dt;
      const absorbed = pr.P.some(p => Math.hypot(Tor.wrap(p[0] - px[k]), Tor.wrap(p[1] - py[k])) < 0.09);
      if (age[k] > life[k] || absorbed || sp > 40) spawn(k, false);
    }
  }
  function draw() {
    P.resize();
    const pr = presets[cur], { ctx } = P;
    if (!img) img = gridImage(G, k => hueOf(pr.psi[k]));
    ctx.clearRect(0, 0, P.w, P.h);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(img, P.X(0), P.Y(TAU), P.X(TAU) - P.X(0), P.Y(0) - P.Y(TAU));
    if (showCut.checked) drawCut(P, pr.cut, pal.acc, 3.2);
    ctx.lineWidth = 1.3; ctx.lineCap = 'round';
    for (let k = 0; k < NP; k++) {
      const v = X(px[k], py[k]), sp = Math.hypot(v[0], v[1]);
      if (sp < 0.03) continue;
      const len = 4 + 5 * Math.min(1, sp / 1.5), ux = v[0] / sp, uy = -v[1] / sp, cx = P.X(px[k]), cy = P.Y(py[k]);
      ctx.globalAlpha = Math.min(1, 3 * Math.sin(PI * age[k] / life[k]));
      ctx.strokeStyle = pal.ink;
      ctx.beginPath(); ctx.moveTo(cx - len * ux, cy - len * uy); ctx.lineTo(cx + len * ux, cy + len * uy); ctx.stroke();
      arrowHead(ctx, cx + len * ux + 1.5 * ux, cy + len * uy + 1.5 * uy, ux, uy, pal.ink, -0.6);
    }
    ctx.globalAlpha = 1;
    pr.P.forEach(v => drawVortex(P, v, true));
    pr.N.forEach(v => drawVortex(P, v, false));
    frame(P, sqLabels);
  }
  const sgn = n => String(n).replace('-', '−');
  function describe() {
    const pr = presets[cur], [D1, D2] = pr.D;
    const s = [0, 1].map(d => pr.P.reduce((t, v) => t + v[d], 0) - pr.N.reduce((t, v) => t + v[d], 0));
    const b = [s[0] - TAU * D2, s[1] + TAU * D1];
    out.innerHTML = `${pr.name}. Net flow across the bottom edge, upward: <i>D</i>₁ = ${sgn(D1)}; across the left edge, to the left: <i>D</i>₂ = ${sgn(D2)}.`
      + (pr.P.length ? ` One unit leaves each ring and one arrives at each dot.` : '')
      + ` The total displacement of the flow is <i>b</i> = ${vecPi(b)} (Lemma 6.1).`;
  }
  function tick(t) {
    if (!playing || !visible) { last = 0; return; }
    const dt = last ? Math.min(0.05, (t - last) / 1000) : 0;
    last = t;
    step(dt); draw();
    requestAnimationFrame(tick);
  }
  const kick = () => { if (playing && visible && !last) requestAnimationFrame(tick); };
  new IntersectionObserver(es => { visible = es.some(e => e.isIntersecting); kick(); }).observe(flowCv);
  const setPlay = on => { playing = on; play.textContent = on ? 'pause' : 'play'; play.setAttribute('aria-pressed', String(on)); kick(); if (!on) draw(); };
  play.addEventListener('click', () => setPlay(!playing));
  segButtons($('#flowctl'), 'fl', v => { cur = +v; img = null; reset(); describe(); draw(); });
  showCut.addEventListener('change', draw);
  reset(); describe(); setPlay(playing);
  redraws.push(() => { img = null; });
  whenVisible(flowCv, draw);
}

/* ---------- Figure: three phases of one map ---------- */
const cutCv = $('#cutcv');
if (cutCv) {
  const Pv = snapAll([[1.25 * PI, PI]]), Nv = snapAll([[0.75 * PI, PI]]);
  const F = Tor.makeField(Pv, Nv, 1, 0), psi = F.grid(G);
  const best = Tor.solve(Pv, Nv, [0, 1]), xc = 0.3 * PI + 0.0123;
  const dc = [0.42 * PI, 0.5 * PI], dr = 0.24 * PI, disc = Tor.circle(dc, dr, 72);
  const discLen = disc.reduce((t, [p, q]) => t + Math.hypot(q[0] - p[0], q[1] - p[1]), 0);
  const cuts = [
    { pieces: Tor.wrapAll(best.segs), len: best.len, what: 'one geodesic arc that goes once around the torus' },
    { pieces: [[Nv[0], Pv[0]], [[xc, 0], [xc, TAU]]], len: Math.hypot(Pv[0][0] - Nv[0][0], Pv[0][1] - Nv[0][1]) + TAU,
      what: 'the short arc between the vortices together with a closed vertical geodesic' },
    { pieces: Tor.wrapAll(best.segs).concat(disc), len: best.len + discLen, what: 'the shortest cut together with the boundary of a disc' },
  ];
  cuts.forEach(c => { c.phi = Tor.lift(psi, G, c.pieces).phi; });
  let cur = 0;
  const P = plot(cutCv, SQ), out = $('#cutout');
  function draw() {
    P.resize();
    const c = cuts[cur];
    P.ctx.clearRect(0, 0, P.w, P.h);
    paintGrid(P, G, shadeOf(c.phi));
    drawCut(P, c.pieces, pal.acc, 3);
    if (cur === 2) arrowHead(P.ctx, P.X(dc[0]) - 5, P.Y(dc[1] + dr), -1, 0, pal.acc, 3); // counterclockwise: the disc is on the left
    Pv.forEach(v => drawVortex(P, v, true));
    Nv.forEach(v => drawVortex(P, v, false));
    frame(P, sqLabels);
    out.innerHTML = `This cut is ${c.what}. Its length is ${fmt(c.len)}, and the argument jumps by 2π across it, so the total jump is`
      + ` 2π · ${fmt(c.len)} = ${fmt(TAU * c.len)}. The least total jump is <i>Σ</i>(<i>u</i>) = ${fmt(TAU * best.len)}.`;
  }
  segButtons($('#cutctl'), 'cp', v => { cur = +v; draw(); });
  whenVisible(cutCv, draw);
}

/* ---------- Figure: the dipole ---------- */
const dipCv = $('#dipcv');
if (dipCv) {
  const P = plot(dipCv, [-1.6, -1, 1.6, 1]), eps = $('#dipeps'), epsv = $('#dipepsv'), out = $('#dipout');
  function draw() {
    P.resize();
    const e = eps.value / 100, hgt = x => e * (1 - Math.abs(x)), { ctx } = P;
    epsv.textContent = fmt(e);
    ctx.clearRect(0, 0, P.w, P.h);
    ctx.fillStyle = pal.panel;
    ctx.beginPath(); ctx.moveTo(P.X(-1), P.Y(0)); ctx.lineTo(P.X(0), P.Y(e)); ctx.lineTo(P.X(1), P.Y(0)); ctx.lineTo(P.X(0), P.Y(-e)); ctx.closePath(); ctx.fill();
    ctx.strokeStyle = pal.ink2; ctx.setLineDash([4, 4]); ctx.lineWidth = 1; ctx.stroke(); ctx.setLineDash([]);
    const nx = 25, ny = 15, len0 = Math.min(P.sx * 3.2 / nx, P.sy * 2 / ny) * 0.36;
    ctx.strokeStyle = pal.ink; ctx.fillStyle = pal.ink; ctx.lineWidth = 1.1;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { // outside the lens u = 1
      const x = -1.6 + (i + 0.5) * 3.2 / nx, y = -1 + (j + 0.5) * 2 / ny;
      if (Math.abs(y) >= hgt(x)) arrow(P, x, y, 0, len0);
    }
    for (let i = 1; i < 12; i++) { // inside, the phase turns once on every vertical segment
      const x = -1 + i / 6, hx = hgt(x), k = Math.max(3, Math.min(9, Math.round(2 * hx * P.sy / 9)));
      for (let q = 0; q < k; q++) {
        const y = -hx + (q + 0.5) * 2 * hx / k;
        arrow(P, x, y, PI * (1 - y / hx), Math.min(len0, hx * P.sy / k * 0.9 + 2));
      }
    }
    drawVortex(P, [1, 0], true, 'P');
    drawVortex(P, [-1, 0], false, 'N');
    frame(P, { x: [[-1, '−1'], [0, '0'], [1, '1']], y: [[-1, '−1'], [0, '0'], [1, '1']] });
    const E = TAU * (Math.sqrt(1 + e * e) + Math.asinh(e) / e);
    out.innerHTML = `ε = ${fmt(e)}: the energy is 2π(√(1 + ε²) + arsinh(ε)/ε) = ${fmt(E, 3)},`
      + ` between 4π = ${fmt(4 * PI, 3)} and 4π + 2πε = ${fmt(4 * PI + TAU * e, 3)}.`;
  }
  eps.addEventListener('input', draw);
  whenVisible(dipCv, draw);
}

/* ---------- Figure: the flat torus explorer ---------- */
const torCv = $('#toruscv');
if (torCv) {
  const starts = {
    1: { P: [[PI, PI / 2]], N: [[PI / 2, PI / 2]] },
    2: { P: [[1.25 * PI, 0.6 * PI], [0.55 * PI, 1.45 * PI]], N: [[0.45 * PI, 0.5 * PI], [1.5 * PI, 1.55 * PI]] },
    3: { P: [[1.3 * PI, 0.45 * PI], [0.5 * PI, 1.3 * PI], [1.6 * PI, 1.6 * PI]], N: [[0.4 * PI, 0.4 * PI], [1.1 * PI, 1.25 * PI], [0.35 * PI, 1.75 * PI]] },
  };
  const LATS = { sq: [0, 1], hex: [0.5, Math.sqrt(3) / 2], skew: [0.32, 0.78] };
  const st = { m: 1, D: [1, 0], bg: 'map', view: 'fd', tau: LATS.sq, P: [], N: [], sel: null, manual: null };
  const load = m => { st.m = m; st.P = snapAll(starts[m].P); st.N = snapAll(starts[m].N); st.sel = null; st.manual = null; };
  load(1);
  const fig = torCv.closest('figure'), out = $('#torusout'), ctx = torCv.getContext('2d'), V3 = torusSpace(torCv);
  const sub = i => String.fromCharCode(0x2081 + i);
  const all = () => st.P.map((v, i) => ['P', i, v]).concat(st.N.map((v, i) => ['N', i, v]));
  const isSel = (w, i) => !!st.sel && st.sel[0] === w && st.sel[1] === i;
  const add = (a, k) => [a[0] + TAU * k[0], a[1] + TAU * k[1]];
  let L = null, frozen = null, cache = null;
  /* the screen map of a chart window under the lattice map */
  function layout(win) {
    const w = torCv.clientWidth, h = torCv.clientHeight, pad = 16;
    const cs = [[win[0], win[1]], [win[2], win[1]], [win[0], win[3]], [win[2], win[3]]].map(c => Tor.toPlane(c, st.tau));
    const xs = cs.map(c => c[0]), ys = cs.map(c => c[1]);
    const minx = Math.min(...xs), maxx = Math.max(...xs), miny = Math.min(...ys), maxy = Math.max(...ys);
    const sc = Math.min((w - 2 * pad) / (maxx - minx), (h - 2 * pad) / (maxy - miny));
    return { sc, ox: w / 2 - sc * (maxx + minx) / 2, oy: h / 2 + sc * (maxy + miny) / 2, win };
  }
  const S = v => { const z = Tor.toPlane(v, st.tau); return [L.ox + L.sc * z[0], L.oy - L.sc * z[1]]; };
  const inv = (x, y) => Tor.toChart([(x - L.ox) / L.sc, (L.oy - y) / L.sc], st.tau);
  function paintCopy(img, kx, ky, alpha) {
    const dpr = devicePixelRatio || 1, a = L.sc * TAU / G, [tr, ti] = st.tau;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.setTransform(dpr * a, 0, -dpr * a * tr, dpr * a * ti,
      dpr * (L.sc * TAU * (kx + tr * (1 + ky)) + L.ox), dpr * (L.oy - L.sc * ti * TAU * (1 + ky)));
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(img, 0, 0);
    ctx.restore();
  }
  const cellPath = (kx, ky) => {
    ctx.beginPath();
    [[0, 0], [1, 0], [1, 1], [0, 1]].forEach(([a, b], q) => { const p = S([TAU * (kx + a), TAU * (ky + b)]); q ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); });
    ctx.closePath();
  };
  function seg2(a, b, colour, width, dashed, head) {
    const p = S(a), q = S(b);
    ctx.save();
    ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.lineCap = 'round';
    if (dashed) ctx.setLineDash([6, 5]);
    ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
    ctx.restore();
    const l = Math.hypot(q[0] - p[0], q[1] - p[1]);
    if (head && l > 22) arrowHead(ctx, (p[0] + q[0]) / 2 + 5 * (q[0] - p[0]) / l, (p[1] + q[1]) / 2 + 5 * (q[1] - p[1]) / l, (q[0] - p[0]) / l, (q[1] - p[1]) / l, colour, width);
  }
  function chevrons() { // on the edges of the fundamental domain: one along w1, two along w2
    const e1 = S([1, 0]), o = S([0, 0]), e2 = S([0, 1]);
    const d1 = [e1[0] - o[0], e1[1] - o[1]], d2 = [e2[0] - o[0], e2[1] - o[1]];
    const n1 = Math.hypot(...d1), n2 = Math.hypot(...d2);
    const chev = (p, d, n, k) => {
      const ux = d[0] / n, uy = d[1] / n;
      for (let q = 0; q < k; q++) {
        const cx = p[0] + (q - (k - 1) / 2) * 7 * ux, cy = p[1] + (q - (k - 1) / 2) * 7 * uy;
        ctx.beginPath(); ctx.moveTo(cx - 5 * ux - 4 * uy, cy - 5 * uy + 4 * ux); ctx.lineTo(cx, cy); ctx.lineTo(cx - 5 * ux + 4 * uy, cy - 5 * uy - 4 * ux); ctx.stroke();
      }
    };
    ctx.strokeStyle = pal.ink; ctx.lineWidth = 1.4;
    chev(S([PI, 0]), d1, n1, 1); chev(S([PI, TAU]), d1, n1, 1); chev(S([0, PI]), d2, n2, 2); chev(S([TAU, PI]), d2, n2, 2);
  }
  function compute() {
    const K = [-st.D[1], st.D[0]], F = Tor.makeField(st.P, st.N, st.D[0], st.D[1], st.tau), psi = F.grid(G);
    const sol = Tor.solve(st.P, st.N, K, st.tau), rel = Tor.relaxed(st.P, st.N, st.tau), cut = Tor.wrapAll(sol.segs);
    const phi = st.bg === 'phase' ? Tor.lift(psi, G, cut).phi : null;
    const colour = phi ? shadeOf(phi) : k => hueOf(psi[k]);
    return { K, psi, sol, rel, cut, colour, img: gridImage(G, colour) };
  }
  function draw() {
    const w = torCv.clientWidth, h = torCv.clientHeight, dpr = devicePixelRatio || 1;
    const C = cache || (cache = compute()), { K, sol, rel, cut } = C;
    if (st.view === 'space') {
      V3.draw({ colour: C.colour, phase: null,
        cuts: [{ pieces: Tor.wrapAll(rel.segs), colour: pal.blue, width: 2, dashed: true }, { pieces: cut, colour: pal.acc, width: 3.2 }],
        vortices: st.P.map((v, i) => ({ v, positive: true, label: 'P' + sub(i) })).concat(st.N.map((v, i) => ({ v, positive: false, label: 'N' + sub(i) }))) });
      readout(C);
      return;
    }
    torCv.width = Math.round(w * dpr); torCv.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (st.view === 'fd') {
      L = layout([0, 0, TAU, TAU]);
      paintCopy(C.img, 0, 0, 1);
      ctx.save(); cellPath(0, 0); ctx.clip();
      Tor.wrapAll(rel.segs).forEach(([a, b]) => seg2(a, b, pal.blue, 2, true, false));
      cut.forEach(([a, b]) => seg2(a, b, pal.acc, 3.2, false, true));
      ctx.restore();
      ctx.strokeStyle = pal.ink2; ctx.lineWidth = 1; cellPath(0, 0); ctx.stroke();
      chevrons();
      st.P.forEach((v, i) => { const p = S(v); dotAt(ctx, p[0], p[1], true, 'P' + sub(i), isSel('P', i)); });
      st.N.forEach((v, i) => { const p = S(v); dotAt(ctx, p[0], p[1], false, 'N' + sub(i), isSel('N', i)); });
    } else {
      const ends = [[0, 0], [TAU, TAU]];
      const mine = st.manual ? sol.sigma.map((si, i) => [st.N[si], add(st.P[i], st.manual[i])]) : [];
      sol.segs.concat(rel.segs, mine).forEach(([a, b]) => ends.push(a, b));
      const lo = d => Math.min(-TAU, TAU * Math.floor(Math.min(...ends.map(e => e[d])) / TAU - 0.15));
      const hi = d => Math.max(2 * TAU, TAU * Math.ceil(Math.max(...ends.map(e => e[d])) / TAU + 0.15));
      L = frozen || layout([lo(0), lo(1), hi(0), hi(1)]);
      const [x0, y0, x1, y1] = L.win.map(v => Math.round(v / TAU));
      for (let ky = y0; ky < y1; ky++) for (let kx = x0; kx < x1; kx++) paintCopy(C.img, kx, ky, kx || ky ? 0.45 : 1);
      ctx.strokeStyle = pal.ink2; ctx.lineWidth = 0.8;
      for (let ky = y0; ky < y1; ky++) for (let kx = x0; kx < x1; kx++) { cellPath(kx, ky); ctx.stroke(); }
      ctx.strokeStyle = pal.ink; ctx.lineWidth = 2; cellPath(0, 0); ctx.stroke();
      // the lattice vectors, with a handle at w2
      const o = S([0, 0]), a1 = S([TAU, 0]), a2 = S([0, TAU]);
      for (const [p, lab] of [[a1, 'ω₁'], [a2, 'ω₂']]) {
        const l = Math.hypot(p[0] - o[0], p[1] - o[1]);
        ctx.strokeStyle = pal.ink; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(p[0], p[1]); ctx.stroke();
        arrowHead(ctx, p[0], p[1], (p[0] - o[0]) / l, (p[1] - o[1]) / l, pal.ink, 2);
        ctx.font = 'italic 14px KaTeX_Main, "STIX Two Text", serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
        ctx.lineWidth = 3; ctx.strokeStyle = pal.sheet; ctx.strokeText(lab, p[0] + 5, p[1] + 3); ctx.fillStyle = pal.ink; ctx.fillText(lab, p[0] + 5, p[1] + 3);
      }
      ctx.strokeStyle = pal.acc; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(a2[0], a2[1], 7, 0, TAU); ctx.stroke();
      rel.segs.forEach(([a, b]) => seg2(a, b, pal.blue, 2, true, false));
      sol.segs.forEach(([a, b]) => seg2(a, b, pal.acc, 3.2, false, true));
      mine.forEach(([a, b]) => seg2(a, b, pal.vio, 2.4, false, true));
      for (let ky = y0; ky < y1; ky++) for (let kx = x0; kx < x1; kx++) {
        const home = !kx && !ky;
        st.P.forEach((v, i) => { const p = S(add(v, [kx, ky])); dotAt(ctx, p[0], p[1], true, home ? 'P' + sub(i) : '', home && isSel('P', i), home ? 5.5 : 3.6); });
        st.N.forEach((v, i) => { const p = S(add(v, [kx, ky])); dotAt(ctx, p[0], p[1], false, home ? 'N' + sub(i) : '', home && isSel('N', i), home ? 5.5 : 3.6); });
      }
    }
    readout(C);
  }
  function readout(C) {
    const { K, sol, rel } = C;
    const s = [0, 1].map(d => st.P.reduce((t, v) => t + v[d], 0) - st.N.reduce((t, v) => t + v[d], 0));
    const b = Tor.toPlane(add(s, K), st.tau);
    const arcs = sol.sigma.map((si, i) => `N${sub(si)} → P${sub(i)}` + (sol.ks[i][0] || sol.ks[i][1] ? ` + ${vec(sol.ks[i])}` : '')).join(', ');
    let t = `<i>K</i> = (−<i>D</i>₂, <i>D</i>₁) = ${vec(K)}. Thick cut: ${arcs}; <i>Σ</i>(<i>u</i>) = 2π · ${fmt(sol.len)} = ${fmt(TAU * sol.len)}. `
      + `Dashed minimal connection: <i>Σ</i><sup>′</sup>(<i>u</i>) = ${fmt(TAU * rel.len)}. `
      + `Lower bound |∫<i>j</i>(<i>u</i>)| = 2π|<i>b</i>| = ${fmt(TAU * Math.hypot(b[0], b[1]))}` + (st.m === 1 ? ', attained because there is one pair.' : '.');
    if (st.view === 'plane') {
      if (!st.manual) t += ' Here <i>p<sub>i</sub></i> + (<i>k</i>, <i>l</i>) stands for the copy <i>p<sub>i</sub></i> + <i>k</i>ω₁ + <i>l</i>ω₂. Select copies of the positive vortices to build your own cut system.';
      else {
        const sum = st.manual.reduce((a, k) => [a[0] + k[0], a[1] + k[1]], [0, 0]), ok = sum[0] === K[0] && sum[1] === K[1];
        const len = sol.sigma.reduce((tot, si, i) => tot + Tor.lengthOf(add([st.P[i][0] - st.N[si][0], st.P[i][1] - st.N[si][1]], st.manual[i]), st.tau), 0);
        t += ` <b>Your cut system</b> (violet): vectors ${st.manual.map(k => vec(k)).join(' + ')} = ${vec(sum)}, length ${fmt(len)}. `
          + (ok ? `They add up to <i>K</i>, so it carries the winding, and 2π · ${fmt(len)} = ${fmt(TAU * len)} ≥ <i>Σ</i>(<i>u</i>).`
            : `They do not add up to <i>K</i>, so it does not carry the winding of <i>u</i> (it carries that of <i>u</i><span style="text-decoration:overline">v</span> for a smooth <i>v</i>, Lemma 4.1); still 2π · ${fmt(len)} = ${fmt(TAU * len)} ≥ <i>Σ</i><sup>′</sup>(<i>u</i>).`);
      }
    }
    if (st.view === 'space') t += ' Drag the torus to turn it.';
    out.innerHTML = t;
  }
  const changed = () => { cache = null; draw(); };
  segButtons($('#torusctl'), 'tp', v => { load(+v); changed(); });
  segButtons(fig, 'tb', v => { st.bg = v; changed(); });
  segButtons(fig, 'tv', v => { st.view = v; draw(); });
  segButtons(fig, 'tl', v => { st.tau = LATS[v]; st.manual = null; changed(); });
  $$('.stp', fig).forEach(sp => {
    const d = sp.dataset.stp === 'D1' ? 0 : 1, o = $('output', sp);
    $$('button', sp).forEach(btn => btn.addEventListener('click', () => {
      st.D[d] = Math.max(-3, Math.min(3, st.D[d] + +btn.dataset.s));
      o.textContent = String(st.D[d]).replace('-', '−');
      st.manual = null;
      changed();
    }));
  });
  spin(torCv, V3, () => st.view === 'space', draw);
  /* dragging: a vortex stays inside the domain and at least four cells away from the others */
  const h = TAU / G;
  const tdist = (a, b) => Tor.lengthOf([Tor.wrap(a[0] - b[0]), Tor.wrap(a[1] - b[1])], [0, 1]);
  function tryMove(which, i, to) {
    const v = Tor.snap([Math.min(TAU - 2 * h, Math.max(2 * h, to[0])), Math.min(TAU - 2 * h, Math.max(2 * h, to[1]))], G);
    if (all().some(([w, k, o]) => !(w === which && k === i) && tdist(o, v) < 4 * h)) return false;
    (which === 'P' ? st.P : st.N)[i] = v;
    st.manual = null;
    cache = null;
    return true;
  }
  let drag = null;
  const px = e => { const r = torCv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  function hitTest(p) {
    if (!L) return null;
    let best = null, bd = 13;
    const consider = (d, hit) => { if (d < bd) { bd = d; best = hit; } };
    for (const a of all()) { const q = S(a[2]); consider(Math.hypot(q[0] - p[0], q[1] - p[1]), { kind: 'vortex', a }); }
    if (st.view === 'plane') {
      const q = S([0, TAU]);
      consider(Math.hypot(q[0] - p[0], q[1] - p[1]) - 2, { kind: 'omega' });
      const [x0, y0, x1, y1] = L.win.map(v => Math.round(v / TAU));
      for (let ky = y0; ky < y1; ky++) for (let kx = x0; kx < x1; kx++) if (kx || ky) st.P.forEach((v, i) => {
        const c = S(add(v, [kx, ky]));
        consider(Math.hypot(c[0] - p[0], c[1] - p[1]), { kind: 'copy', i, k: [kx, ky] });
      });
    }
    return best;
  }
  function choose(i, k) {
    const C = cache || (cache = compute());
    st.manual = st.manual || C.sol.ks.map(q => q.slice());
    st.manual[i] = k;
    draw();
  }
  torCv.addEventListener('pointerdown', e => {
    if (st.view === 'space') return;
    const p = px(e), hit = hitTest(p);
    if (!hit) return;
    if (hit.kind === 'copy') { choose(hit.i, hit.k); e.preventDefault(); return; }
    drag = Object.assign(hit, { from: p, moved: false });
    if (hit.kind === 'vortex') st.sel = [hit.a[0], hit.a[1]];
    else frozen = L;
    torCv.setPointerCapture(e.pointerId);
    e.preventDefault();
    draw();
  });
  torCv.addEventListener('pointermove', e => {
    if (st.view === 'space') return;
    const p = px(e);
    if (!drag) { const hit = hitTest(p); torCv.style.cursor = hit ? (hit.kind === 'copy' ? 'pointer' : 'grab') : 'default'; return; }
    if (Math.hypot(p[0] - drag.from[0], p[1] - drag.from[1]) > 3) drag.moved = true;
    if (drag.kind === 'omega') {
      const z = [(p[0] - L.ox) / L.sc / TAU, (L.oy - p[1]) / L.sc / TAU];
      st.tau = [Math.max(-0.6, Math.min(0.6, z[0])), Math.max(0.45, Math.min(1.6, z[1]))];
      $$('[data-tl]', fig).forEach(b => b.setAttribute('aria-pressed', 'false'));
      st.manual = null;
      changed();
    } else if (tryMove(drag.a[0], drag.a[1], inv(p[0], p[1]))) draw();
  });
  const endDrag = () => {
    if (drag && drag.kind === 'vortex' && !drag.moved && st.view === 'plane' && drag.a[0] === 'P') choose(drag.a[1], [0, 0]);
    if (drag && drag.kind === 'omega') { frozen = null; draw(); }
    drag = null;
  };
  torCv.addEventListener('pointerup', endDrag);
  torCv.addEventListener('pointercancel', endDrag);
  /* keyboard: Tab to the figure, n selects the next vortex, the arrow keys move it */
  torCv.addEventListener('keydown', e => {
    if (st.view === 'space') return;
    const list = all();
    if (e.key === 'n' || e.key === 'N' || (!st.sel && e.key.startsWith('Arrow'))) {
      const k = st.sel ? list.findIndex(a => a[0] === st.sel[0] && a[1] === st.sel[1]) : -1;
      const a = list[(k + 1) % list.length];
      st.sel = [a[0], a[1]];
      draw();
      e.preventDefault();
      return;
    }
    const dir = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
    if (!dir || !st.sel) return;
    const v = (st.sel[0] === 'P' ? st.P : st.N)[st.sel[1]];
    if (tryMove(st.sel[0], st.sel[1], [v[0] + 2 * h * dir[0], v[1] + 2 * h * dir[1]])) draw();
    e.preventDefault();
  });
  torCv.addEventListener('blur', () => { if (st.sel && !drag) { st.sel = null; draw(); } });
  redraws.push(() => { cache = null; });
  whenVisible(torCv, draw);
}

/* ---------- Try it: the slice degrees of the flux lemma ---------- */
const sliceCv = $('#slicecv');
if (sliceCv) {
  const Pv = snapAll([[1.2 * PI, 0.55 * PI], [0.55 * PI, 1.35 * PI]]), Nv = snapAll([[0.45 * PI, 0.4 * PI], [1.45 * PI, 1.6 * PI]]);
  const F = Tor.makeField(Pv, Nv, 1, 0), psi = F.grid(G);
  const vs = Pv.map(v => [v, 1]).concat(Nv.map(v => [v, -1]));
  const P = plot(sliceCv, SQ), sy = $('#slicey'), sx = $('#slicex'), out = $('#sliceout');
  const sgn = n => String(n).replace('-', '−');
  function draw() {
    P.resize();
    const y = sy.value / 400 * TAU, x = sx.value / 400 * TAU, { ctx } = P;
    ctx.clearRect(0, 0, P.w, P.h);
    paintGrid(P, G, k => hueOf(psi[k]));
    ctx.lineWidth = 2.5; ctx.strokeStyle = pal.acc;
    ctx.beginPath(); ctx.moveTo(P.X(0), P.Y(y)); ctx.lineTo(P.X(TAU), P.Y(y)); ctx.stroke();
    ctx.strokeStyle = pal.blue;
    ctx.beginPath(); ctx.moveTo(P.X(x), P.Y(0)); ctx.lineTo(P.X(x), P.Y(TAU)); ctx.stroke();
    Pv.forEach(v => drawVortex(P, v, true));
    Nv.forEach(v => drawVortex(P, v, false));
    frame(P, sqLabels);
    const near = (c, d) => vs.some(([v]) => Math.abs(v[d] - c) < 0.04);
    let txt;
    if (near(y, 1)) txt = 'The horizontal slice passes through a vortex, where its degree is not defined. ';
    else {
      const meas = Tor.degreeAlong(t => F.phase(t, y), 2000), below = vs.filter(([v]) => v[1] < y).reduce((t, [, d]) => t + d, 0);
      txt = `Horizontal slice (oxblood) at height ${inPi(y)}: degree ${sgn(meas)}; the formula gives <i>D</i>₁ − Σ<sub><i>y<sub>a</sub></i> &lt; <i>y</i></sub> <i>d<sub>a</sub></i> = 1 − (${sgn(below)}) = ${sgn(1 - below)}. `;
    }
    if (near(x, 0)) txt += 'The vertical slice passes through a vortex.';
    else {
      const meas = Tor.degreeAlong(t => F.phase(x, t), 2000), left = vs.filter(([v]) => v[0] < x).reduce((t, [, d]) => t + d, 0);
      txt += `Vertical slice (blue) at ${inPi(x)}: degree ${sgn(meas)}; the formula gives <i>D</i>₂ + Σ<sub><i>x<sub>a</sub></i> &lt; <i>x</i></sub> <i>d<sub>a</sub></i> = 0 + (${sgn(left)}) = ${sgn(left)}.`;
    }
    out.innerHTML = txt;
  }
  sy.addEventListener('input', draw);
  sx.addEventListener('input', draw);
  whenVisible(sliceCv, draw);
}

/* ---------- Figure: the Klein bottle on its orientation cover ---------- */
const kleinCv = $('#kleincv');
if (kleinCv) {
  const a = -PI / 2, box = [a, a, a + TAU, a + TAU];
  const P = plot(kleinCv, box, { l: 42, r: 22 }), out = $('#kleinout');
  const st = { mode: 'w', p: [0.1 * PI, 0.45 * PI] };
  const into = v => [((v[0] - a) % TAU + TAU) % TAU + a, ((v[1] - a) % TAU + TAU) % TAU + a];
  const tau = v => into([v[0] + PI, -v[1]]);
  const n = G, hh = TAU / n;
  const grids = { w: new Float64Array(n * n), v: new Float64Array(n * n) };
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const x = a + (i + 0.5) * hh, y = a + (j + 0.5) * hh;
    grids.w[j * n + i] = 2 * x;
    grids.v[j * n + i] = 2 * Math.atan2(Math.sin(y), Math.sin(x));
  }
  const vert = c => [[c, a], [c, a + TAU]];
  const cuts = {
    w: [vert(0), vert(PI)],
    v: Tor.wrapAll([[[PI, 0], [TAU, 0]], [[PI, 0], [0, 0]], [[0, PI], [PI, PI]], [[TAU, PI], [PI, PI]]], a, a),
  };
  function draw() {
    P.resize();
    const { ctx } = P;
    ctx.clearRect(0, 0, P.w, P.h);
    paintGrid(P, n, k => hueOf(grids[st.mode][k]));
    ctx.strokeStyle = pal.ink; ctx.setLineDash([3, 4]); ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(P.X(PI / 2), P.Y(a)); ctx.lineTo(P.X(PI / 2), P.Y(a + TAU)); ctx.stroke(); ctx.setLineDash([]);
    drawCut(P, cuts[st.mode], pal.acc, 3.2);
    if (st.mode === 'v') {
      [[0, 0], [PI, PI]].forEach(v => drawVortex(P, v, true, '+2'));
      [[PI, 0], [0, PI]].forEach(v => drawVortex(P, v, false, '−2'));
    }
    const q = tau(st.p);
    for (const [v, c, lab] of [[st.p, pal.acc, 'p'], [q, pal.vio, 'τ(p)']]) {
      ctx.fillStyle = c; ctx.strokeStyle = pal.sheet; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(P.X(v[0]), P.Y(v[1]), 7, 0, TAU); ctx.fill(); ctx.stroke();
      ctx.font = 'italic 14px KaTeX_Main, "STIX Two Text", serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
      ctx.lineWidth = 3; ctx.strokeText(lab, P.X(v[0]) + 9, P.Y(v[1]) - 5);
      ctx.fillStyle = c; ctx.fillText(lab, P.X(v[0]) + 9, P.Y(v[1]) - 5);
    }
    frame(P, { x: ticks(a, a + TAU), y: ticks(a, a + TAU), chevrons: true });
    const where = `The points <i>p</i> = ${vecPi(st.p)} and τ(<i>p</i>) = ${vecPi(q)} are one point of the Klein bottle. `;
    out.innerHTML = where + (st.mode === 'w'
      ? 'The cut consists of two upward vertical circles; τ maps each of them to the other with the opposite orientation, so their sum is anti-invariant. Its mass is 4π, and <i>Σ<sub>M</sub></i>(<i>v</i><sub>1</sub>) = π · 4π = 4π².'
      : 'The four segments of <i>T</i><sub>*</sub> leave the vortices of degree −2 and end at those of degree +2, and τ exchanges them in pairs. Their mass is 4π, so <i>Σ<sub>M</sub></i>(<i>u</i>) = 4π².');
  }
  segButtons($('#kleinctl'), 'kp', v => { st.mode = v; draw(); });
  let drag = false;
  const pos = e => { const r = kleinCv.getBoundingClientRect(); return P.inv(e.clientX - r.left, e.clientY - r.top); };
  const setP = q => { st.p = [Math.min(PI / 2 - 0.02, Math.max(a + 0.02, q[0])), Math.min(a + TAU - 0.02, Math.max(a + 0.02, q[1]))]; draw(); };
  kleinCv.addEventListener('pointerdown', e => {
    const q = pos(e);
    if (q[0] > PI / 2 + 0.3) return; // the left half is the fundamental domain
    drag = true; kleinCv.setPointerCapture(e.pointerId); e.preventDefault(); setP(q);
  });
  kleinCv.addEventListener('pointermove', e => { if (drag) setP(pos(e)); });
  kleinCv.addEventListener('pointerup', () => { drag = false; });
  kleinCv.addEventListener('pointercancel', () => { drag = false; });
  kleinCv.addEventListener('keydown', e => {
    const dir = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
    if (!dir) return;
    setP([st.p[0] + 0.05 * dir[0], st.p[1] + 0.05 * dir[1]]);
    e.preventDefault();
  });
  whenVisible(kleinCv, draw);
}

/* ---------- Figure: cuts on a surface of genus two ---------- */
const genCv = $('#genuscv');
if (genCv && window.Hyper) {
  const Hy = window.Hyper, fig = genCv.closest('figure'), out = $('#genusout'), ctx = genCv.getContext('2d');
  const PAIRK = [0, 1, 0, 1, 2, 3, 2, 3];
  const st = { view: 'oct', h: [1, 0, 0, 0], N: [-0.24, 0.1], P: [0.22, -0.14], sel: null };
  let Grp = null, sol = null, L = null;
  const cols = () => [pal.acc, pal.blue, pal.vio, pal.grn];
  function layout() {
    const w = genCv.clientWidth, h = genCv.clientHeight, R = (Math.min(w, h) / 2 - 8) / (st.view === 'oct' ? Hy.VR * 1.03 : 1);
    return { w, h, R, Z: z => [w / 2 + R * z[0], h / 2 - R * z[1]], inv: (x, y) => [(x - w / 2) / R, (h / 2 - y) / R] };
  }
  const poly = pts => { pts.forEach((z, k) => { const p = L.Z(z); k ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); }); };
  const sideOf = (g, k, n) => Hy.geodesic(Hy.apply(g, Hy.VERTS[(k + 7) % 8]), Hy.apply(g, Hy.VERTS[k]), n);
  function octPath(g, n) {
    ctx.beginPath();
    for (let k = 0; k < 8; k++) sideOf(g, k, n).forEach((z, q) => { const p = L.Z(z); (k || q) ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); });
    ctx.closePath();
  }
  function stroke(pts, colour, width, dashed, head) {
    ctx.save();
    ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    if (dashed) ctx.setLineDash([6, 5]);
    ctx.beginPath(); poly(pts); ctx.stroke();
    ctx.restore();
    if (head && pts.length > 4) {
      const m = Math.floor(pts.length / 2), a = L.Z(pts[m - 1]), b = L.Z(pts[m + 1]), l = Math.hypot(b[0] - a[0], b[1] - a[1]);
      if (l > 0.3) arrowHead(ctx, (a[0] + b[0]) / 2 + 4 * (b[0] - a[0]) / l, (a[1] + b[1]) / 2 + 4 * (b[1] - a[1]) / l, (b[0] - a[0]) / l, (b[1] - a[1]) / l, colour, width);
    }
  }
  const loopPath = l => { const g = Grp.el(l.i), x = Hy.axisPoint(g); return { g, x, pts: Hy.geodesic(x, Hy.apply(g, x), 220) }; };
  function sides(g, width, alpha, marks) {
    const C = cols();
    for (let k = 0; k < 8; k++) {
      const pts = sideOf(g, k, 12);
      ctx.globalAlpha = alpha;
      stroke(pts, C[PAIRK[k]], width, false, false);
      ctx.globalAlpha = 1;
      if (!marks) continue;
      const first = k % 4 < 2, a = L.Z(pts[first ? 5 : 7]), b = L.Z(pts[first ? 7 : 5]), l = Math.hypot(b[0] - a[0], b[1] - a[1]);
      arrowHead(ctx, b[0], b[1], (b[0] - a[0]) / l, (b[1] - a[1]) / l, C[PAIRK[k]], 3);
      const t = k * PI / 4, r = 0.53, p = L.Z([r * Math.cos(t), r * Math.sin(t)]);
      ctx.font = '13px KaTeX_Main, "STIX Two Text", serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillStyle = C[PAIRK[k]]; ctx.fillText(String(PAIRK[k] + 1), p[0], p[1]);
    }
  }
  function draw() {
    const w = genCv.clientWidth, h = genCv.clientHeight, dpr = devicePixelRatio || 1;
    genCv.width = Math.round(w * dpr); genCv.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    L = layout();
    if (!Grp) Grp = Hy.create(12.5);
    sol = Grp.solve(st.N, st.P, st.h);
    const g = Grp.el(sol.arc.i), gr = Grp.el(sol.relaxed.i);
    if (st.view === 'oct') {
      ctx.fillStyle = pal.panel; octPath(Hy.ID, 12); ctx.fill();
      ctx.save(); octPath(Hy.ID, 12); ctx.clip();
      Hy.project(Hy.geodesic(st.N, Hy.apply(gr, st.P), 240)).forEach(pc => stroke(pc, pal.blue, 2, true, false));
      sol.loops.forEach(l => Hy.project(loopPath(l).pts).forEach(pc => stroke(pc, pal.ink, 3, false, pc.length > 30)));
      Hy.project(Hy.geodesic(st.N, Hy.apply(g, st.P), 320)).forEach(pc => stroke(pc, pal.acc, 3.2, false, pc.length > 30));
      ctx.restore();
      sides(Hy.ID, 3, 1, true);
    } else {
      ctx.fillStyle = pal.sheet; ctx.strokeStyle = pal.ink2; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(w / 2, h / 2, L.R, 0, TAU); ctx.fill(); ctx.stroke();
      ctx.fillStyle = pal.panel; octPath(Hy.ID, 12); ctx.fill();
      for (let i = 0; i < Grp.n && Grp.d0(i) < 7.3; i++) sides(Grp.el(i), i ? 1 : 2.4, i ? 0.55 : 1, false);
      for (let i = 1; i < Grp.n && Grp.d0(i) < 6.2; i++) {
        const e = Grp.el(i), q = Hy.apply(e, st.P), n = Hy.apply(e, st.N);
        const sz = z => Math.max(1.1, 4 * (1 - z[0] * z[0] - z[1] * z[1]) / 0.85);
        let p = L.Z(q); dotAt(ctx, p[0], p[1], true, '', false, sz(q));
        p = L.Z(n); dotAt(ctx, p[0], p[1], false, '', false, sz(n));
      }
      stroke(Hy.geodesic(st.N, Hy.apply(gr, st.P), 120), pal.blue, 2, true, false);
      sol.loops.forEach(l => {
        const { g: e, x, pts } = loopPath(l), back = Hy.apply(Hy.inv(e), x), fwd = Hy.apply(e, pts[pts.length - 1]);
        stroke(Hy.geodesic(back, x, 120), pal.ink2, 1.2, false, false);
        stroke(Hy.geodesic(pts[pts.length - 1], fwd, 120), pal.ink2, 1.2, false, false);
        stroke(pts, pal.ink, 3, false, true);
      });
      const end = Hy.apply(g, st.P);
      stroke(Hy.geodesic(st.N, end, 200), pal.acc, 3.2, false, true);
      if (sol.arc.i) { const p = L.Z(end); dotAt(ctx, p[0], p[1], true, 'g p̃₁', false, 4.5); }
    }
    const pn = L.Z(st.N), pp = L.Z(st.P), cover = st.view === 'cover';
    dotAt(ctx, pn[0], pn[1], false, cover ? 'ñ₁' : 'N₁', st.sel === 'N');
    dotAt(ctx, pp[0], pp[1], true, cover ? 'p̃₁' : 'P₁', st.sel === 'P');
    readout();
  }
  const cl = c => '(' + c.map(v => String(v).replace('-', '−')).join(', ') + ')';
  function readout() {
    const f = x => fmt(x, 3), zero = c => c.every(v => !v);
    const parts = [`an arc of length ${f(sol.arc.len)}` + (zero(sol.arc.c) ? ' inside the octagon' : ` of class ${cl(sol.arc.c)}`)];
    sol.loops.forEach(l => parts.push(`a closed geodesic of length ${f(l.len)} and class ${cl(l.c)}`));
    out.innerHTML = `<i>h</i><sub>id</sub> = ${cl(st.h)}. A minimizing cut system: ${parts.join(' and ')}. `
      + `<i>Σ</i>(<i>u</i>) ${sol.certified ? '=' : '≤'} 2π · ${f(sol.len)} = ${fmt(TAU * sol.len)}. `
      + `Without the winding condition, <i>Σ</i><sup>′</sup>(<i>u</i>) = 2π <i>d<sub>M</sub></i>(<i>N</i>₁, <i>P</i>₁) = 2π · ${f(sol.relaxed.len)} = ${fmt(TAU * sol.relaxed.len)}.`
      + (sol.certified ? '' : ' This class needs copies of the octagon beyond the ones searched here, so the value is an upper bound.');
  }
  const outs = $$('.stp output', fig);
  const showH = () => outs.forEach((o, d) => { o.textContent = String(st.h[d]).replace('-', '−'); });
  $$('.stp', fig).forEach((sp, d) => $$('button', sp).forEach(btn => btn.addEventListener('click', () => {
    st.h[d] = Math.max(-3, Math.min(3, st.h[d] + +btn.dataset.s));
    showH(); draw();
  })));
  segButtons(fig, 'gv', v => { st.view = v; draw(); });
  /* dragging a vortex: a point that leaves through a side comes back through the paired side */
  let drag = null;
  const pos = e => { const r = genCv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  function hitTest(p) {
    let best = null, bd = 13;
    for (const [k, z] of [['N', st.N], ['P', st.P]]) { const q = L.Z(z), d = Math.hypot(q[0] - p[0], q[1] - p[1]); if (d < bd) { bd = d; best = { kind: k }; } }
    if (!best && st.view === 'cover') for (let i = 1; i < Grp.n && Grp.d0(i) < 6.2; i++) {
      const q = L.Z(Hy.apply(Grp.el(i), st.P)), d = Math.hypot(q[0] - p[0], q[1] - p[1]);
      if (d < Math.min(bd, 9)) { bd = d; best = { kind: 'copy', i }; }
    }
    return best;
  }
  function moveTo(which, p) {
    let z = L.inv(p[0], p[1]);
    const r = Math.hypot(z[0], z[1]);
    if (r > 0.97) z = [0.97 * z[0] / r, 0.97 * z[1] / r];
    z = Hy.reduce(z);
    if (Hy.dist(z, which === 'N' ? st.P : st.N) < 0.04) return;
    st[which] = z;
    draw();
  }
  genCv.addEventListener('pointerdown', e => {
    if (!L || !Grp) return;
    const p = pos(e), hit = hitTest(p);
    if (!hit) return;
    e.preventDefault();
    if (hit.kind === 'copy') { st.h = Grp.cls(hit.i).map(v => Math.max(-3, Math.min(3, v))); showH(); draw(); return; }
    drag = hit.kind; st.sel = drag;
    genCv.setPointerCapture(e.pointerId);
    draw();
  });
  genCv.addEventListener('pointermove', e => {
    if (!L || !Grp) return;
    const p = pos(e);
    if (!drag) { const hit = hitTest(p); genCv.style.cursor = hit ? (hit.kind === 'copy' ? 'pointer' : 'grab') : 'default'; return; }
    moveTo(drag, p);
  });
  const end = () => { drag = null; };
  genCv.addEventListener('pointerup', end);
  genCv.addEventListener('pointercancel', end);
  genCv.addEventListener('keydown', e => {
    if (e.key === 'n' || e.key === 'N' || (!st.sel && e.key.startsWith('Arrow'))) { st.sel = st.sel === 'N' ? 'P' : 'N'; draw(); e.preventDefault(); return; }
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (!d || !st.sel) return;
    const q = L.Z(st[st.sel]);
    moveTo(st.sel, [q[0] + 5 * d[0], q[1] + 5 * d[1]]);
    e.preventDefault();
  });
  genCv.addEventListener('blur', () => { if (st.sel && !drag) { st.sel = null; draw(); } });
  whenVisible(genCv, draw);
}

/* ---------- Figure: two cut systems of one class on a genus-two surface in space ---------- */
const g3Cv = $('#g3cv');
if (g3Cv) {
  /* the surface: a smooth union of two tori, as in paper/figures/genus2_3d.py */
  const R2 = 1.55, r2 = 0.62, CX = 1.8, KB = 0.3;
  const tsdf = (p, cx) => Math.hypot(Math.hypot(p[0] - cx, p[1]) - R2, p[2]) - r2;
  const sdf = p => { const a = tsdf(p, -CX), b = tsdf(p, CX), h = Math.max(0, Math.min(1, 0.5 + 0.5 * (b - a) / KB)); return b * (1 - h) + a * h - KB * h * (1 - h); };
  const grad = p => {
    const e = 1e-5, g = [0, 1, 2].map(k => { const q = p.slice(), r = p.slice(); q[k] += e; r[k] -= e; return (sdf(q) - sdf(r)) / (2 * e); });
    const l = Math.hypot(...g); return g.map(v => v / l);
  };
  const project = p => { for (let k = 0; k < 6; k++) { const d = sdf(p), g = grad(p); p = p.map((v, m) => v - d * g[m]); } return p; };
  const torusPt = (cx, u, v) => [cx + (R2 + r2 * Math.cos(v)) * Math.cos(u), (R2 + r2 * Math.cos(v)) * Math.sin(u), r2 * Math.sin(v)];
  /* a mesh: each torus keeps its own half, x < 0 or x > 0, projected onto the blended surface */
  const NU = 110, NV = 44, quads = [];
  for (const cx of [-CX, CX]) {
    const P = [];
    for (let i = 0; i <= NU; i++) { P.push([]); for (let j = 0; j <= NV; j++) P[i].push(project(torusPt(cx, i * TAU / NU, j * TAU / NV))); }
    for (let i = 0; i < NU; i++) for (let j = 0; j < NV; j++) {
      const cs = [P[i][j], P[i + 1][j], P[i + 1][j + 1], P[i][j + 1]], c = [0, 1, 2].map(m => cs.reduce((t, q) => t + q[m], 0) / 4);
      if (cx < 0 ? c[0] > 0.12 : c[0] < -0.12) continue; // a small overlap hides the seam
      quads.push({ cs, c, n: grad(c) });
    }
  }
  /* the curves, in coordinates of the left torus: N, P at (u, v) = (3pi/2 -+ 0.42, 0.55) */
  const UN = 1.5 * PI - 0.42, UP = 1.5 * PI + 0.42, V0 = 0.55, UL = 1.05 * PI;
  const curve = (f, n) => Array.from({ length: n + 1 }, (_, k) => project(torusPt(-CX, ...f(k / n))));
  const C = {
    seg: curve(t => [UN + (UP - UN) * t, V0], 60),
    loop: curve(t => [UL, V0 + TAU * t], 160),
    arc: curve(t => [UN + (UP - UN) * t, V0 + TAU * t], 220),
  };
  const ends = [project(torusPt(-CX, UN, V0)), project(torusPt(-CX, UP, V0))];
  const len = pts => pts.slice(1).reduce((t, q, k) => t + Math.hypot(q[0] - pts[k][0], q[1] - pts[k][1], q[2] - pts[k][2]), 0);
  const V = { yaw: -0.25, elev: 0.62 }, ctx = g3Cv.getContext('2d'), out = $('#g3out');
  let mode = 'u';
  V.turn = (dx, dy) => { V.yaw += dx; V.elev = Math.max(0.05, Math.min(1.5, V.elev + dy)); };
  function draw() {
    const w = g3Cv.clientWidth, h = g3Cv.clientHeight, dpr = devicePixelRatio || 1;
    g3Cv.width = Math.round(w * dpr); g3Cv.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const s = 0.94 * Math.min(w / (2 * (CX + R2 + r2)), h / (2 * (R2 + r2) * 1.02)), cx = w / 2, cy = h / 2;
    const cw = Math.cos(V.yaw), sw = Math.sin(V.yaw), ce = Math.cos(V.elev), se = Math.sin(V.elev);
    const rot = p => [cw * p[0] - sw * p[1], sw * p[0] + cw * p[1], p[2]];
    const toward = q => -ce * q[1] + se * q[2], up = q => se * q[1] + ce * q[2];
    const scr = p => { const q = rot(p); return [cx + s * q[0], cy - s * up(q), toward(q)]; };
    const Lx = -0.42, Ly = 0.55, Lz = 0.72;
    const items = [];
    for (const q of quads) {
      const nr = rot(q.n), f = toward(nr);
      if (f < -0.05) continue;
      items.push({ k: 'q', q, d: toward(rot(q.c)), l: Math.max(0, Lx * nr[0] + Ly * up(nr) + Lz * f) });
    }
    const shown = mode === 'u' ? [['seg', pal.acc], ['loop', pal.acc]] : mode === 'w' ? [['arc', pal.acc]] : [['seg', pal.acc], ['loop', pal.acc], ['arc', pal.blue]];
    const lifted = (p, d) => { const g = grad(p); return p.map((v, m) => v + d * g[m]); };
    for (const [name, colour] of shown) {
      const pts = C[name].map(p => lifted(p, 0.025)), n = pts.length - 1;
      for (let k = 0; k < n; k++) items.push({ k: 's', a: pts[k], b: pts[k + 1], colour, head: k === Math.floor(n * (name === 'loop' ? 0.04 : name === 'arc' ? 0.08 : 0.5)), d: toward(rot(pts[k].map((v, m) => (v + pts[k + 1][m]) / 2))) + 0.01 });
    }
    items.sort((a, b) => a.d - b.d);
    const base = pal.shade[70], dark = isDark();
    for (const it of items) {
      if (it.k === 'q') {
        const f = (dark ? 0.75 : 0.72) + 0.38 * it.l;
        const col = `rgb(${Math.min(255, base[0] * f) | 0},${Math.min(255, base[1] * f) | 0},${Math.min(255, base[2] * f) | 0})`;
        ctx.fillStyle = col; ctx.strokeStyle = col; ctx.lineWidth = 0.8;
        ctx.beginPath(); it.q.cs.forEach((c, m) => { const p = scr(c); m ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); }); ctx.closePath(); ctx.fill(); ctx.stroke();
      } else {
        const a = scr(it.a), b = scr(it.b);
        ctx.strokeStyle = it.colour; ctx.lineWidth = 3; ctx.lineCap = 'round';
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
        const l = Math.hypot(b[0] - a[0], b[1] - a[1]);
        if (it.head && l > 0.2) arrowHead(ctx, b[0] + 4 * (b[0] - a[0]) / l, b[1] + 4 * (b[1] - a[1]) / l, (b[0] - a[0]) / l, (b[1] - a[1]) / l, it.colour, 3);
      }
    }
    /* hidden parts: the whole curves again, thin and dashed (over a visible part they disappear in the thick stroke) */
    ctx.save(); ctx.setLineDash([5, 5]); ctx.lineWidth = 1.3; ctx.globalAlpha = 0.8;
    for (const [name, colour] of shown) {
      ctx.strokeStyle = colour; ctx.beginPath();
      C[name].forEach((p, k) => { const q = scr(p); k ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); });
      ctx.stroke();
    }
    ctx.restore();
    /* the vortices last, where their side of the surface faces the viewer */
    ends.forEach((p, k) => {
      if (toward(rot(grad(p))) < 0) return;
      const q = scr(lifted(p, 0.03));
      dotAt(ctx, q[0], q[1], k === 1, k === 1 ? 'P₁' : 'N₁');
    });
    const f = x => fmt(x, 2);
    out.innerHTML = {
      u: `The cut of <i>u</i>: the arc from <i>N</i>₁ to <i>P</i>₁ (length ${f(len(C.seg))} in this picture) and a closed curve around the left handle (length ${f(len(C.loop))}).`,
      w: `The cut of <i>w</i>: one arc from <i>N</i>₁ to <i>P</i>₁ that turns once around the left handle (length ${f(len(C.arc))} in this picture).`,
      both: 'The arc of <i>w</i> (blue), followed by the reversed arc and the reversed closed curve of <i>u</i> (red), is a closed curve that bounds a part of the surface. So both cut systems carry the same winding, and <i>w</i> lies in the class of <i>u</i>.',
    }[mode] + (mode === 'both' ? '' : ' Lengths here are those of the surface in space, not of the hyperbolic metric. Drag to turn the surface.');
  }
  segButtons($('#g3ctl'), 'g3', v => { mode = v; draw(); });
  spin(g3Cv, V, () => true, draw);
  whenVisible(g3Cv, draw);
}

/* ---------- Figure: duality, a calibration of the shortest cut ---------- */
const calCv = $('#calcv');
if (calCv) {
  const fig = calCv.closest('figure'), out = $('#calout');
  const st = { prob: 'S', view: 'fd', D: [1, 0], N: [0.5 * PI, 0.5 * PI], P: [PI, 0.5 * PI], sel: null };
  const P = plot(calCv, SQ), S3 = torusSpace(calCv, 360, 140), step = PI / 4, BANDS = 480;
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
  function data() {
    const K = [-st.D[1], st.D[0]];
    if (st.prob === 'S') {
      const b = [st.P[0] - st.N[0] + TAU * K[0], st.P[1] - st.N[1] + TAU * K[1]], L = Math.hypot(b[0], b[1]);
      const nu = L > 1e-9 ? [b[0] / L, b[1] / L] : [1, 0];
      return { K, b, L, nu, end: [st.N[0] + b[0], st.N[1] + b[1]], pot: (x, y) => nu[0] * (x - st.N[0]) + nu[1] * (y - st.N[1]) };
    }
    const c = sub(st.P, st.N);
    let L = Infinity, end = null;
    for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) {
      const d = Math.hypot(c[0] + TAU * i, c[1] + TAU * j);
      if (d < L) { L = d; end = [st.P[0] + TAU * i, st.P[1] + TAU * j]; }
    }
    const pot = (x, y) => { let m = Infinity; for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) m = Math.min(m, Math.hypot(x - st.N[0] - TAU * i, y - st.N[1] - TAU * j)); return m; };
    return { K, L, end, pot };
  }
  /* bands of the calibrating potential: one band for each length pi/4 along the cut */
  function colours(d) {
    const n = BANDS, h = TAU / n, v = new Float64Array(n * n);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) v[j * n + i] = d.pot((i + 0.5) * h, (j + 0.5) * h);
    return k => { const t = v[k] / step, band = Math.floor(t) & 1; return pal.shade[band ? 105 : 40]; };
  }
  function draw() {
    const d = data(), pieces = Tor.wrapAll([[st.N, d.end]]), colour = colours(d);
    if (st.view === 'space') {
      S3.draw({ colour, G: BANDS, phase: null, cuts: [{ pieces, colour: pal.acc, width: 3.2 }],
        vortices: [{ v: st.N, positive: false, label: 'N₁' }, { v: st.P, positive: true, label: 'P₁' }] });
    } else {
      P.resize();
      P.ctx.clearRect(0, 0, P.w, P.h);
      paintGrid(P, BANDS, colour);
      drawCut(P, pieces, pal.acc, 3.2);
      drawVortex(P, st.N, false, 'N₁', st.sel === 'N');
      drawVortex(P, st.P, true, 'P₁', st.sel === 'P');
      frame(P, sqLabels);
    }
    const f = x => fmt(x, 3);
    out.innerHTML = st.prob === 'S'
      ? `<i>K</i> = ${vec(d.K)}, so the cut runs from <i>N</i>₁ to the copy <i>P</i>₁ + 2π<i>K</i>, with displacement <i>b</i> = ${vec(d.b)}. `
        + `The calibration is the constant harmonic form <i>h</i> = ν₁ d<i>x</i> + ν₂ d<i>y</i> with ν = <i>b</i>/|<i>b</i>| = ${vec(d.nu)}, and <i>f</i> = 0. `
        + `The bands are its levels, π/4 apart; the cut crosses them at unit rate. <i>T<sub>u</sub></i>(<i>h</i>) = |<i>b</i>| = ${f(d.L)}, so <i>Σ</i>(<i>u</i>) = 2π · ${f(d.L)} = ${fmt(TAU * d.L)}.`
      : `The calibration is <i>h</i> = 0 and <i>f</i> = dist(<i>N</i>₁, ·), which is 1-Lipschitz. The bands are its levels, π/4 apart, and the shortest connection crosses them at unit rate. `
        + `<i>f</i>(<i>P</i>₁) − <i>f</i>(<i>N</i>₁) = ${f(d.L)}, so <i>Σ</i>′(<i>u</i>) = 2π · ${f(d.L)} = ${fmt(TAU * d.L)}; the winding (<i>D</i>₁, <i>D</i>₂) plays no role.`;
    if (st.view === 'space') out.innerHTML += ' Drag to turn the torus.';
  }
  segButtons(fig, 'cb', v => { st.prob = v; draw(); });
  segButtons(fig, 'cv', v => { st.view = v; draw(); });
  const outs = $$('.stp output', fig);
  $$('.stp', fig).forEach((sp, k) => $$('button', sp).forEach(btn => btn.addEventListener('click', () => {
    st.D[k] = Math.max(-2, Math.min(2, st.D[k] + +btn.dataset.s));
    outs[k].textContent = String(st.D[k]).replace('-', '−');
    draw();
  })));
  spin(calCv, S3, () => st.view === 'space', draw);
  let drag = null;
  const at = e => { const r = calCv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  const hit = p => ['N', 'P'].find(k => Math.hypot(P.X(st[k][0]) - p[0], P.Y(st[k][1]) - p[1]) < 13);
  const wrapIn = z => z.map(v => Math.min(TAU - 0.02, Math.max(0.02, v)));
  calCv.addEventListener('pointerdown', e => {
    if (st.view !== 'fd') return;
    const k = hit(at(e)); if (!k) return;
    drag = st.sel = k; calCv.setPointerCapture(e.pointerId); e.preventDefault(); draw();
  });
  calCv.addEventListener('pointermove', e => {
    if (st.view !== 'fd') return;
    if (!drag) { calCv.style.cursor = hit(at(e)) ? 'grab' : 'default'; return; }
    const z = wrapIn(P.inv(...at(e)));
    if (Math.hypot(z[0] - st[drag === 'N' ? 'P' : 'N'][0], z[1] - st[drag === 'N' ? 'P' : 'N'][1]) > 0.08) { st[drag] = z; draw(); }
  });
  const end = () => { drag = null; };
  calCv.addEventListener('pointerup', end);
  calCv.addEventListener('pointercancel', end);
  whenVisible(calCv, draw);
}

/* ---------- the Klein bottle in space ----------
   The classical bottle, parametrized by u in [0, pi] along the bottle and v around it; the ends are
   glued by (0, v) ~ (pi, pi - v). A point (x, y) of the orientation cover R/(2 eps Z) x R/(2 pi Z),
   with tau(x, y) = (x + eps, -y), goes to u = pi x / eps, v = pi/2 - y after reduction to 0 <= x < eps. */
function kleinSpace(cv, eps) {
  const ctx = cv.getContext('2d'), V = { yaw: -0.3, elev: -0.3 };
  const bottle = (u, v) => {
    const cu = Math.cos(u), su = Math.sin(u), cv_ = Math.cos(v), sv = Math.sin(v);
    return [
      -2 / 15 * cu * (3 * cv_ - 30 * su + 90 * cu ** 4 * su - 60 * cu ** 6 * su + 5 * cu * cv_ * su),
      -1 / 15 * su * (3 * cv_ - 3 * cu ** 2 * cv_ - 48 * cu ** 4 * cv_ + 48 * cu ** 6 * cv_ - 60 * su + 5 * cu * cv_ * su
        - 5 * cu ** 3 * cv_ * su - 80 * cu ** 5 * cv_ * su + 80 * cu ** 7 * cv_ * su),
      2 / 15 * (3 + 5 * cu * su) * sv];
  };
  const down = (x, y) => {
    let k = Math.floor(x / eps), X = x - k * eps, Y = k % 2 ? -y : y;
    return [PI * X / eps, PI / 2 - Y];
  };
  V.at = (x, y) => bottle(...down(x, y));
  const NU = 120, NV = 44, pts = [], quads = [];
  for (let i = 0; i <= NU; i++) { pts.push([]); for (let j = 0; j <= NV; j++) pts[i].push(bottle(i * PI / NU, j * TAU / NV)); }
  for (let i = 0; i < NU; i++) for (let j = 0; j < NV; j++) {
    const cs = [pts[i][j], pts[i + 1][j], pts[i + 1][j + 1], pts[i][j + 1]];
    const c = [0, 1, 2].map(m => cs.reduce((t, q) => t + q[m], 0) / 4);
    const a = cs[2].map((v, m) => v - cs[0][m]), b = cs[3].map((v, m) => v - cs[1][m]);
    const n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], l = Math.hypot(...n) || 1;
    quads.push({ cs, c, n: n.map(v => v / l) });
  }
  const lo = [0, 1, 2].map(m => Math.min(...quads.map(q => q.c[m]))), hi = [0, 1, 2].map(m => Math.max(...quads.map(q => q.c[m])));
  const mid = lo.map((v, m) => (v + hi[m]) / 2), rad = Math.max(...hi.map((v, m) => v - lo[m])) / 2 * 1.08;
  V.turn = (dx, dy) => { V.yaw += dx; V.elev = Math.max(-1.2, Math.min(1.4, V.elev + dy)); };
  /* o: { curves: [{ pts: [[x, y], ...] upstairs, colour, head }], dots: [{ x, y, label }] } */
  V.draw = o => {
    const w = cv.clientWidth, h = cv.clientHeight, dpr = devicePixelRatio || 1;
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const s = 0.95 * Math.min(w, h) / (2 * rad), cx = w / 2, cy = h / 2;
    const cw = Math.cos(V.yaw), sw = Math.sin(V.yaw), ce = Math.cos(V.elev), se = Math.sin(V.elev);
    /* the bottle stands along its y axis: turn about that axis, then tilt */
    const rot = p => { const q = [p[0] - mid[0], p[1] - mid[1], p[2] - mid[2]]; return [cw * q[0] - sw * q[2], q[1], sw * q[0] + cw * q[2]]; };
    const toward = q => ce * q[2] + se * q[1], up = q => -ce * q[1] + se * q[2]; // the neck at the top
    const scr = p => { const q = rot(p); return [cx + s * q[0], cy - s * up(q), toward(q)]; };
    const items = [];
    for (const q of quads) {
      const nr = rot(q.n.map((v, m) => v + mid[m])), f = toward(nr), l = Math.abs(-0.35 * nr[0] + 0.6 * up(nr) + 0.72 * f);
      items.push({ k: 'q', q, d: toward(rot(q.c)), l: Math.max(Math.abs(f) * 0.5, l) });
    }
    /* curve points lifted off the surface on the side facing the viewer, against z-fighting */
    const lift = (x, y) => {
      const [u, v] = down(x, y), p = bottle(u, v), e = 1e-4;
      const a = bottle(u + e, v).map((t, m) => t - p[m]), b = bottle(u, v + e).map((t, m) => t - p[m]);
      let n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
      const l = Math.hypot(...n) || 1; n = n.map(t => t / l);
      if (toward(rot(n.map((t, m) => t + mid[m]))) < 0) n = n.map(t => -t);
      return p.map((t, m) => t + 0.03 * n[m]);
    };
    const curves = (o.curves || []).map(c => ({ ...c, P: c.pts.map(([x, y]) => lift(x, y)) }));
    for (const c of curves) for (let k = 0; k + 1 < c.P.length; k++) {
      const a = c.P[k], b = c.P[k + 1];
      if (Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) > 0.3) continue;
      items.push({ k: 's', a, b, c, head: c.head && k === Math.floor(c.P.length * c.head), d: toward(rot(a.map((v, m) => (v + b[m]) / 2))) + 0.012 });
    }
    items.sort((a, b) => a.d - b.d);
    const base = pal.shade[70];
    for (const it of items) {
      if (it.k === 'q') {
        const f = 0.72 + 0.38 * it.l;
        const col = `rgb(${Math.min(255, base[0] * f) | 0},${Math.min(255, base[1] * f) | 0},${Math.min(255, base[2] * f) | 0})`;
        ctx.fillStyle = col; ctx.strokeStyle = col; ctx.lineWidth = 0.8;
        ctx.beginPath(); it.q.cs.forEach((c, m) => { const p = scr(c); m ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); }); ctx.closePath(); ctx.fill(); ctx.stroke();
      } else {
        const a = scr(it.a), b = scr(it.b);
        ctx.strokeStyle = it.c.colour; ctx.lineWidth = 3; ctx.lineCap = 'round';
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
        const l = Math.hypot(b[0] - a[0], b[1] - a[1]);
        if (it.head && l > 0.2) arrowHead(ctx, b[0] + 4 * (b[0] - a[0]) / l, b[1] + 4 * (b[1] - a[1]) / l, (b[0] - a[0]) / l, (b[1] - a[1]) / l, it.c.colour, 3);
      }
    }
    ctx.save(); ctx.setLineDash([5, 5]); ctx.lineWidth = 1.3; ctx.globalAlpha = 0.8;
    for (const c of curves) {
      ctx.strokeStyle = c.colour; ctx.beginPath();
      c.P.forEach((p, k) => { const q = scr(p); const jump = k && Math.hypot(p[0] - c.P[k - 1][0], p[1] - c.P[k - 1][1], p[2] - c.P[k - 1][2]) > 0.3; (k && !jump) ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); });
      ctx.stroke();
    }
    ctx.restore();
    for (const d of o.dots || []) { const q = scr(V.at(d.x, d.y)); dotAt(ctx, q[0], q[1], true, d.label); }
  };
  return V;
}
const line = (a, b, n) => Array.from({ length: n + 1 }, (_, k) => [a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n]);
/* the 3D views of the two nonorientable figures */
const kleinCv3 = $('#klein3cv');
if (kleinCv3) {
  const K3 = kleinSpace(kleinCv3, PI), out = $('#klein3out');
  let mode = 'w';
  const scenes = {
    w: { curves: [{ pts: line([0, -PI], [0, PI], 160), colour: pal.acc }], dots: [],
      text: 'The two upward circles <i>x</i> = 0 and <i>x</i> = π of the cover are exchanged by τ, so on the Klein bottle they form one closed curve, here the circle where the neck meets the body. It carries the winding of <i>v</i><sub>1</sub>.' },
    v: { curves: [{ pts: line([0, 0], [PI, 0], 160), colour: pal.acc }, { pts: line([0, PI], [PI, PI], 160), colour: pal.acc }],
      dots: [{ x: 0, y: 0, label: '(0, 0)' }, { x: 0, y: PI, label: '(0, π)' }],
      text: 'The two vortices of <i>u</i>, and the two red rows of the cover: each row projects to a one-sided closed geodesic through a single vortex.' },
  };
  const draw = () => { const sc = scenes[mode]; sc.curves.forEach(c => { c.colour = pal.acc; }); K3.draw(sc); out.innerHTML = sc.text + ' Drag to turn the bottle.'; };
  segButtons(kleinCv3.closest('figure'), 'kp', v => { mode = v; draw(); });
  spin(kleinCv3, K3, () => true, draw);
  whenVisible(kleinCv3, draw);
}
const gapCv3 = $('#gap3cv');
if (gapCv3) {
  const e = PI / 3, K3 = kleinSpace(gapCv3, e), out = $('#gap3out');
  let mode = 'a';
  const scenes = {
    a: { curves: [{ pts: line([0, 0], [e, 0], 160) }, { pts: line([0, PI], [e, PI], 160) }],
      text: 'The shortest matching on the cover joins <i>q</i><sub>1</sub> to τ<i>q</i><sub>1</sub> and <i>q</i><sub>2</sub> to τ<i>q</i><sub>2</sub>. On the Klein bottle each arc closes up through one vortex, and pairing an arc with its partner would use that simple vortex twice.' },
    b: { curves: [{ pts: line([0, 0], [e, PI], 200), head: 0.5 }],
      text: 'The paired diagonals: the diagonal from <i>q</i><sub>1</sub> to τ<i>q</i><sub>2</sub> and its partner project to one arc joining the two vortices, of length √(π² + ε²) on the flat bottle.' },
  };
  const draw = () => { const sc = scenes[mode]; sc.curves.forEach(c => { c.colour = pal.acc; }); K3.draw({ ...sc, dots: [{ x: 0, y: 0, label: 'q₁' }, { x: 0, y: PI, label: 'q₂' }] }); out.innerHTML = sc.text + ' Drag to turn the bottle.'; };
  segButtons(gapCv3.closest('figure'), 'gp', v => { mode = v; draw(); });
  spin(gapCv3, K3, () => true, draw);
  whenVisible(gapCv3, draw);
}

/* ---------- Figure: the annulus and the disc ---------- */
const annCv = $('#annuluscv');
if (annCv) {
  const B = 4.25, P = plot(annCv, [-B, -B, B, B], { l: 8, r: 8, t: 8, b: 8 }), out = $('#annout'), fig = annCv.closest('figure');
  const st = { view: 'ann', bg: 'map', d: 1, R: 2.5 }, slider = $('#annR'), sv = $('#annRv');
  function draw() {
    P.resize();
    const { ctx } = P, r0 = st.view === 'ann' ? 1 : 0, n = 240, bg = pal.sheet.match(/\d+/g).map(Number), d = st.d;
    paintGrid(P, n, k => {
      const x = -B + (k % n + 0.5) * 2 * B / n, y = -B + (Math.floor(k / n) + 0.5) * 2 * B / n, r = Math.hypot(x, y);
      if (r >= st.R || r <= r0) return bg;
      const th = (Math.atan2(y, x) + TAU) % TAU;
      if (st.bg === 'map') return hueOf(d * th);
      return pal.shade[Math.round(255 * (d >= 0 ? th : TAU - th) / TAU)];
    });
    ctx.strokeStyle = pal.ink; ctx.fillStyle = pal.ink; ctx.lineWidth = 1.1;
    const nr = Math.max(2, Math.round((st.R - r0) / 0.55));
    for (let a = 0; a < nr; a++) {
      const r = r0 + (a + 0.5) * (st.R - r0) / nr, na = Math.max(6, Math.round(TAU * r / 0.55));
      for (let q = 0; q < na; q++) { const t = (q + 0.5) * TAU / na; arrow(P, r * Math.cos(t), r * Math.sin(t), d * t, 7); }
    }
    ctx.strokeStyle = pal.ink; ctx.lineWidth = 1.5;
    for (const r of r0 ? [r0, st.R] : [st.R]) { ctx.beginPath(); ctx.arc(P.X(0), P.Y(0), r * P.sx, 0, TAU); ctx.stroke(); }
    if (d) {
      const a = d > 0 ? [st.R, 0] : [r0, 0], b = d > 0 ? [r0, 0] : [st.R, 0];
      arrowSeg(P, a, b, pal.acc, 3.4, true);
      if (Math.abs(d) > 1) {
        ctx.font = '13px KaTeX_Main, "STIX Two Text", serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
        ctx.fillStyle = pal.acc; ctx.fillText('×' + Math.abs(d), P.X((r0 + st.R) / 2), P.Y(0) - 8);
      }
    }
    if (!r0 && d) drawVortex(P, [0, 0], d > 0);
    const ad = Math.abs(d), Rs = fmt(st.R);
    out.innerHTML = r0
      ? `Annulus 1 &lt; |<i>x</i>| &lt; ${Rs}, <i>d</i> = ${String(d).replace('-', '−')}: the cut has length ${Rs} − 1 and multiplicity ${ad}, so <i>Σ</i>(<i>u</i>) = 2π · ${ad} · ${fmt(st.R - 1)} = ${fmt(TAU * ad * (st.R - 1))}, while <i>Σ</i><sup>′</sup>(<i>u</i>) = 0 because <i>u</i> is smooth up to the boundary.`
      : `Disc |<i>x</i>| &lt; ${Rs}, <i>d</i> = ${String(d).replace('-', '−')}: the cut runs from the vortex to the boundary, so <i>Σ</i>(<i>u</i>) = <i>Σ</i><sup>′</sup>(<i>u</i>) = 2π · ${ad} · ${Rs} = ${fmt(TAU * ad * st.R)}.`;
  }
  segButtons(fig, 'av', v => { st.view = v; draw(); });
  segButtons(fig, 'ab', v => { st.bg = v; draw(); });
  const sp = $('.stp', fig), o = $('output', sp);
  $$('button', sp).forEach(btn => btn.addEventListener('click', () => {
    st.d = Math.max(-3, Math.min(3, st.d + +btn.dataset.s));
    o.textContent = String(st.d).replace('-', '−');
    draw();
  }));
  slider.addEventListener('input', () => { st.R = slider.value / 100; sv.textContent = fmt(st.R); draw(); });
  whenVisible(annCv, draw);
}
}
