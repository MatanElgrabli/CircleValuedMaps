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
    sheet: cssColor('--sheet'), vio: cssColor('--vio'), panel: cssColor('--panel') };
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
function whenVisible(el, draw) { // draw now, again on resize and on a change of theme
  const ro = new ResizeObserver(draw);
  ro.observe(el);
  redraws.push(draw);
}
const SQ = [0, 0, TAU, TAU];
const sqLabels = { x: ticks(0, TAU), y: ticks(0, TAU), chevrons: true };
const snapAll = vs => vs.map(v => Tor.snap(v, G));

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
  let cur = 0;
  const P = plot(fieldCv, SQ), out = $('#fieldout'), showCut = $('#fieldcut');
  function draw() {
    P.resize();
    const pr = presets[cur], F = Tor.makeField(pr.P, pr.N, pr.D[0], pr.D[1]), psi = F.grid(G);
    P.ctx.clearRect(0, 0, P.w, P.h);
    paintGrid(P, G, k => hueOf(psi[k]));
    drawArrows(P, F.phase, 12);
    const K = [-pr.D[1], pr.D[0]], sol = Tor.solve(pr.P, pr.N, K), rel = Tor.relaxed(pr.P, pr.N);
    if (showCut.checked) drawCut(P, Tor.wrapAll(sol.segs), pal.acc, 3.2);
    pr.P.forEach(v => drawVortex(P, v, true));
    pr.N.forEach(v => drawVortex(P, v, false));
    frame(P, sqLabels);
    out.innerHTML = `${pr.name}. Shortest cut: length ${fmt(sol.len)}, so <i>Σ</i>(<i>u</i>) = 2π · ${fmt(sol.len)} = ${fmt(TAU * sol.len)}`
      + ` = ${fmt(TAU * sol.len / PI / PI, 3)}π². Without the winding condition: <i>Σ</i><sup>′</sup>(<i>u</i>) = ${fmt(TAU * rel.len)}.`;
  }
  segButtons($('#fieldctl'), 'fp', v => { cur = +v; draw(); });
  showCut.addEventListener('change', draw);
  whenVisible(fieldCv, draw);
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
    out.innerHTML = `This cut is ${c.what}. Its length is ${fmt(c.len)}, and the phase jumps by 2π across it, so the total jump is`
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
  const st = { m: 1, D: [1, 0], bg: 'map', P: [], N: [], sel: null };
  const load = m => { st.m = m; st.P = snapAll(starts[m].P); st.N = snapAll(starts[m].N); st.sel = null; };
  load(1);
  const P = plot(torCv, SQ), out = $('#torusout'), fig = torCv.closest('figure');
  const tdist = (a, b) => Math.hypot(Tor.wrap(a[0] - b[0]), Tor.wrap(a[1] - b[1]));
  const all = () => st.P.map((v, i) => ['P', i, v]).concat(st.N.map((v, i) => ['N', i, v]));
  const sub = i => String.fromCharCode(0x2081 + i);
  const isSel = (w, i) => !!st.sel && st.sel[0] === w && st.sel[1] === i;
  function draw() {
    P.resize();
    const { ctx } = P, K = [-st.D[1], st.D[0]];
    const F = Tor.makeField(st.P, st.N, st.D[0], st.D[1]), psi = F.grid(G);
    const sol = Tor.solve(st.P, st.N, K), rel = Tor.relaxed(st.P, st.N), cut = Tor.wrapAll(sol.segs);
    ctx.clearRect(0, 0, P.w, P.h);
    if (st.bg === 'map') paintGrid(P, G, k => hueOf(psi[k]));
    else paintGrid(P, G, shadeOf(Tor.lift(psi, G, cut).phi));
    drawCut(P, Tor.wrapAll(rel.segs), pal.blue, 2, true);
    drawCut(P, cut, pal.acc, 3.2);
    st.P.forEach((v, i) => drawVortex(P, v, true, 'P' + sub(i), isSel('P', i)));
    st.N.forEach((v, i) => drawVortex(P, v, false, 'N' + sub(i), isSel('N', i)));
    frame(P, sqLabels);
    const s = [0, 1].map(d => st.P.reduce((t, v) => t + v[d], 0) - st.N.reduce((t, v) => t + v[d], 0));
    const b = [s[0] + TAU * K[0], s[1] + TAU * K[1]];
    const arcs = sol.sigma.map((si, i) => `N${sub(si)} → P${sub(i)}` + (sol.ks[i][0] || sol.ks[i][1] ? ` + 2π${vec(sol.ks[i])}` : '')).join(', ');
    out.innerHTML = `<i>K</i> = (−<i>D</i>₂, <i>D</i>₁) = ${vec(K)}. Thick cut: ${arcs}; `
      + `<i>Σ</i>(<i>u</i>) = 2π · ${fmt(sol.len)} = ${fmt(TAU * sol.len)}. `
      + `Dashed minimal connection: <i>Σ</i><sup>′</sup>(<i>u</i>) = ${fmt(TAU * rel.len)}. `
      + `Lower bound |∫<i>j</i>(<i>u</i>)| = 2π|<i>b</i>| = ${fmt(TAU * Math.hypot(b[0], b[1]))}`
      + (st.m === 1 ? ', attained because there is one pair.' : '.');
  }
  segButtons($('#torusctl'), 'tp', v => { load(+v); draw(); });
  segButtons(fig, 'tb', v => { st.bg = v; draw(); });
  $$('.stp', fig).forEach(sp => {
    const d = sp.dataset.stp === 'D1' ? 0 : 1, o = $('output', sp);
    $$('button', sp).forEach(btn => btn.addEventListener('click', () => {
      st.D[d] = Math.max(-3, Math.min(3, st.D[d] + +btn.dataset.s));
      o.textContent = String(st.D[d]).replace('-', '−');
      draw();
    }));
  });
  /* dragging: a vortex stays inside the square and at least four cells away from the others */
  const h = TAU / G;
  function tryMove(which, i, to) {
    const v = Tor.snap([Math.min(TAU - 2 * h, Math.max(2 * h, to[0])), Math.min(TAU - 2 * h, Math.max(2 * h, to[1]))], G);
    if (all().some(([w, k, o]) => !(w === which && k === i) && tdist(o, v) < 4 * h)) return false;
    (which === 'P' ? st.P : st.N)[i] = v;
    return true;
  }
  let drag = null;
  const pos = e => { const r = torCv.getBoundingClientRect(); return P.inv(e.clientX - r.left, e.clientY - r.top); };
  const hitTest = q => {
    let bestD = 18 / P.sx, hit = null;
    for (const a of all()) { const d = Math.hypot(a[2][0] - q[0], a[2][1] - q[1]); if (d < bestD) { bestD = d; hit = a; } }
    return hit;
  };
  torCv.addEventListener('pointerdown', e => {
    const hit = hitTest(pos(e));
    if (!hit) return;
    drag = hit; st.sel = [hit[0], hit[1]];
    torCv.setPointerCapture(e.pointerId);
    e.preventDefault();
    draw();
  });
  torCv.addEventListener('pointermove', e => {
    if (!drag) { torCv.style.cursor = hitTest(pos(e)) ? 'grab' : 'default'; return; }
    if (tryMove(drag[0], drag[1], pos(e))) draw();
  });
  const endDrag = () => { drag = null; };
  torCv.addEventListener('pointerup', endDrag);
  torCv.addEventListener('pointercancel', endDrag);
  /* keyboard: Tab to the figure, n selects the next vortex, the arrow keys move it */
  torCv.addEventListener('keydown', e => {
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
}
