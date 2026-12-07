/* The mathematics behind the interactive figures, without any drawing.
   Everything lives on the flat torus R^2/(2 pi Z)^2, drawn as the square [0, 2 pi]^2.
   Loaded by the page (window.Torus) and by test-torus.js (node). */
(function (root) {
'use strict';
const TAU = 2 * Math.PI;
const wrap = x => x - TAU * Math.round(x / TAU);

/* ---------- a map with prescribed vortices and edge degrees ----------
   For zeros p_i and poles n_i, the product of theta_1((z - p_i)/2 | i) / theta_1((z - n_i)/2 | i)
   is periodic in x and is multiplied by exp(i s) under z -> z + 2 pi i, where s = sum (p_i - n_i).
   Dividing by its modulus and by exp(i Re(s) y / 2 pi) gives a map of the torus to the circle
   with degree +1 at each p_i and -1 at each n_i.  A factor exp(i(a x + b y)) sets the edge degrees. */
const NT = 6;
const QW = [];
for (let n = 0; n < NT; n++) QW.push((n % 2 ? -2 : 2) * Math.exp(-Math.PI * (n + 0.5) * (n + 0.5)));

function thetaArg(x, y) { // the argument of theta_1((x + i y)/2 | i)
  let re = 0, im = 0;
  for (let n = 0; n < NT; n++) {
    const a = (n + 0.5) * x, b = (n + 0.5) * y;
    re += QW[n] * Math.sin(a) * Math.cosh(b);
    im += QW[n] * Math.cos(a) * Math.sinh(b);
  }
  return Math.atan2(im, re);
}

function rawPhase(P, N, x, y) {
  let a = 0, sx = 0;
  for (const p of P) { a += thetaArg(x - p[0], y - p[1]); sx += p[0]; }
  for (const q of N) { a -= thetaArg(x - q[0], y - q[1]); sx -= q[0]; }
  return a - sx * y / TAU;
}

function degreeAlong(f, samples) { // f: [0, 2 pi] -> phase, sampled on a closed circle
  const S = samples || 720;
  let tot = 0, prev = f(0);
  for (let k = 1; k <= S; k++) {
    const cur = f(k === S ? 0 : k * TAU / S);
    tot += wrap(cur - prev);
    prev = cur;
  }
  return Math.round(tot / TAU);
}

function makeField(P, N, D1, D2) {
  const a = D1 - degreeAlong(t => rawPhase(P, N, t, 0));
  const b = D2 - degreeAlong(t => rawPhase(P, N, 0, t));
  const phase = (x, y) => rawPhase(P, N, x, y) + a * x + b * y;
  let sx = 0;
  for (const p of P) sx += p[0];
  for (const q of N) sx -= q[0];
  /* phases at the centres of a G x G grid on the square (ox, oy) + [0, 2 pi]^2;
     the series separates in x and y, so the grid costs little */
  function grid(G, ox, oy) {
    ox = ox || 0; oy = oy || 0;
    const out = new Float64Array(G * G), h = TAU / G;
    const sa = new Float64Array(NT * G), ca = new Float64Array(NT * G), cb = new Float64Array(NT * G), sb = new Float64Array(NT * G);
    const all = P.map(p => [p, 1]).concat(N.map(q => [q, -1]));
    for (const [v, sign] of all) {
      for (let n = 0; n < NT; n++) for (let i = 0; i < G; i++) {
        const u = (n + 0.5) * (ox + (i + 0.5) * h - v[0]), w = (n + 0.5) * (oy + (i + 0.5) * h - v[1]);
        sa[n * G + i] = Math.sin(u); ca[n * G + i] = Math.cos(u);
        cb[n * G + i] = QW[n] * Math.cosh(w); sb[n * G + i] = QW[n] * Math.sinh(w);
      }
      for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
        let re = 0, im = 0;
        for (let n = 0; n < NT; n++) { re += sa[n * G + i] * cb[n * G + j]; im += ca[n * G + i] * sb[n * G + j]; }
        out[j * G + i] += sign * Math.atan2(im, re);
      }
    }
    for (let j = 0; j < G; j++) {
      const y = oy + (j + 0.5) * h;
      for (let i = 0; i < G; i++) out[j * G + i] += (b - sx / TAU) * y + a * (ox + (i + 0.5) * h);
    }
    return out;
  }
  return { phase, grid, a, b };
}

/* ---------- the matching problems of the flat torus theorem ---------- */
function perms(m) {
  const out = [], p = [];
  (function rec(used) {
    if (p.length === m) { out.push(p.slice()); return; }
    for (let i = 0; i < m; i++) if (!(used >> i & 1)) { p.push(i); rec(used | 1 << i); p.pop(); }
  })(0);
  return out;
}

/* min over permutations s and k_1 + ... + k_m = K of sum |p_i - n_s(i) + 2 pi k_i|.
   Exact: every k_i is searched in the disc where one term alone does not exceed the best total so far. */
function solve(P, N, K) {
  const m = P.length;
  if (!m) {
    const len = TAU * Math.hypot(K[0], K[1]);
    const c = [Math.PI + 0.1234, Math.PI + 0.0457]; // a generic point of the closed geodesic
    const segs = len ? [[[c[0] - Math.PI * K[0], c[1] - Math.PI * K[1]], [c[0] + Math.PI * K[0], c[1] + Math.PI * K[1]]]] : [];
    return { len, sigma: [], ks: [], segs };
  }
  let best = null;
  const cost = (c, k) => Math.hypot(c[0] + TAU * k[0], c[1] + TAU * k[1]);
  for (const s of perms(m)) {
    const c = P.map((p, i) => [p[0] - N[s[i]][0], p[1] - N[s[i]][1]]);
    if (!best) { // a first candidate: the whole of K on the first arc
      const ks = c.map((_, i) => (i ? [0, 0] : K.slice()));
      best = { len: c.reduce((t, ci, i) => t + cost(ci, ks[i]), 0), sigma: s.slice(), ks };
    }
    const ks = [];
    (function rec(i, used, kx, ky) {
      if (i === m - 1) {
        const k = [K[0] - kx, K[1] - ky], tot = used + cost(c[i], k);
        if (tot < best.len - 1e-12) best = { len: tot, sigma: s.slice(), ks: ks.concat([k]) };
        return;
      }
      const r = best.len - used;
      for (let x = Math.ceil((-c[i][0] - r) / TAU); x <= (-c[i][0] + r) / TAU; x++)
        for (let y = Math.ceil((-c[i][1] - r) / TAU); y <= (-c[i][1] + r) / TAU; y++) {
          const d = cost(c[i], [x, y]);
          if (used + d >= best.len) continue;
          ks.push([x, y]);
          rec(i + 1, used + d, kx + x, ky + y);
          ks.pop();
        }
    })(0, 0, 0, 0);
  }
  best.segs = best.sigma.map((si, i) => [N[si], [P[i][0] + TAU * best.ks[i][0], P[i][1] + TAU * best.ks[i][1]]]);
  return best;
}

/* the same without the constraint: a minimal connection */
function relaxed(P, N) {
  const m = P.length;
  let best = { len: m ? Infinity : 0, sigma: [], ks: [], segs: [] };
  for (const s of perms(m)) {
    let tot = 0;
    const ks = [];
    for (let i = 0; i < m; i++) {
      let bd = Infinity, bk = null;
      for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) {
        const d = Math.hypot(P[i][0] - N[s[i]][0] + TAU * x, P[i][1] - N[s[i]][1] + TAU * y);
        if (d < bd) { bd = d; bk = [x, y]; }
      }
      tot += bd; ks.push(bk);
    }
    if (m && tot < best.len - 1e-12) best = { len: tot, sigma: s.slice(), ks };
  }
  best.segs = best.sigma.map((si, i) => [N[si], [P[i][0] + TAU * best.ks[i][0], P[i][1] + TAU * best.ks[i][1]]]);
  return best;
}

/* ---------- curves on the torus ---------- */
/* the pieces of the plane segment AB inside the square (ox, oy) + [0, 2 pi]^2, in order */
function wrapSegment(A, B, ox, oy) {
  ox = ox || 0; oy = oy || 0;
  const a = [A[0] - ox, A[1] - oy], b = [B[0] - ox, B[1] - oy], ts = [0, 1];
  for (let d = 0; d < 2; d++) {
    if (a[d] === b[d]) continue;
    const lo = Math.min(a[d], b[d]), hi = Math.max(a[d], b[d]);
    for (let k = Math.ceil(lo / TAU); k * TAU <= hi; k++) {
      const t = (k * TAU - a[d]) / (b[d] - a[d]);
      if (t > 1e-12 && t < 1 - 1e-12) ts.push(t);
    }
  }
  ts.sort((x, y) => x - y);
  const at = t => [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])], out = [];
  for (let i = 0; i + 1 < ts.length; i++) {
    if (ts[i + 1] - ts[i] < 1e-12) continue;
    const mid = at((ts[i] + ts[i + 1]) / 2);
    const sx = ox - Math.floor(mid[0] / TAU) * TAU, sy = oy - Math.floor(mid[1] / TAU) * TAU;
    const p = at(ts[i]), q = at(ts[i + 1]);
    out.push([[p[0] + sx, p[1] + sy], [q[0] + sx, q[1] + sy]]);
  }
  return out;
}
const wrapAll = (segs, ox, oy) => segs.flatMap(s => wrapSegment(s[0], s[1], ox, oy));

/* ---------- the phase that jumps exactly across a cut ----------
   psi: the phases of u at the centres of a G x G grid; pieces: oriented segments inside the square.
   Going from one cell to the next, the phase follows u continuously, and it gains 2 pi each time
   the step crosses a piece from its right to its left (the larger value lies on the left of the cut).
   The result is independent of the path exactly when the cut has the boundary and the winding of u;
   `bad` counts the steps where it is not. */
function lift(psi, G, pieces, ox, oy) {
  ox = ox || 0; oy = oy || 0;
  const h = TAU / G, cx = new Int8Array(G * G), cy = new Int8Array(G * G);
  const cell = v => (((Math.ceil(v / h - 0.5) - 1) % G) + G) % G;
  for (const [A, B] of pieces) {
    const a = [A[0] - ox, A[1] - oy], b = [B[0] - ox, B[1] - oy];
    for (let j = 0; j < G; j++) { // steps to the right, on the line y = y_j
      const y = (j + 0.5) * h;
      if ((a[1] <= y) === (b[1] <= y)) continue;
      const x = a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0]);
      cx[j * G + cell(x)] += b[1] > a[1] ? -1 : 1;
    }
    for (let i = 0; i < G; i++) { // steps up, on the line x = x_i
      const x = (i + 0.5) * h;
      if ((a[0] <= x) === (b[0] <= x)) continue;
      const y = a[1] + (x - a[0]) / (b[0] - a[0]) * (b[1] - a[1]);
      cy[cell(y) * G + i] += b[0] > a[0] ? 1 : -1;
    }
  }
  const phi = new Float64Array(G * G), seen = new Uint8Array(G * G), queue = new Int32Array(G * G);
  let head = 0, tail = 0;
  phi[0] = psi[0]; seen[0] = 1; queue[tail++] = 0;
  const visit = (from, to, jump) => {
    if (seen[to]) return;
    seen[to] = 1;
    phi[to] = phi[from] + wrap(psi[to] - psi[from]) + TAU * jump;
    queue[tail++] = to;
  };
  while (head < tail) {
    const c = queue[head++], i = c % G, j = (c - i) / G;
    const r = j * G + (i + 1) % G, l = j * G + (i + G - 1) % G, u = ((j + 1) % G) * G + i, d = ((j + G - 1) % G) * G + i;
    visit(c, r, cx[c]); visit(c, l, -cx[l]); visit(c, u, cy[c]); visit(c, d, -cy[d]);
  }
  let bad = 0;
  for (let c = 0; c < G * G; c++) {
    const i = c % G, j = (c - i) / G, r = j * G + (i + 1) % G, u = ((j + 1) % G) * G + i;
    if (Math.abs(phi[r] - phi[c] - wrap(psi[r] - psi[c]) - TAU * cx[c]) > 1e-6) bad++;
    if (Math.abs(phi[u] - phi[c] - wrap(psi[u] - psi[c]) - TAU * cy[c]) > 1e-6) bad++;
  }
  return { phi, bad };
}

/* the point nearest to v among the corners of the G x G cells, moved off them by a small generic
   offset: there the four neighbouring samples of the phase are about a quarter turn apart, and a cut
   that ends at v does not pass through the centre of a cell, so the lifting above is reliable */
function snap(v, G) {
  const h = TAU / G, k = i => Math.min(G - 1, Math.max(1, Math.round(v[i] / h)));
  return [k(0) * h + 0.0137 * h, k(1) * h + 0.0208 * h];
}

/* a circle as a closed polygon, counterclockwise */
function circle(c, r, n) {
  const out = [];
  for (let k = 0; k < n; k++) {
    const s = k * TAU / n, t = (k + 1) * TAU / n;
    out.push([[c[0] + r * Math.cos(s), c[1] + r * Math.sin(s)], [c[0] + r * Math.cos(t), c[1] + r * Math.sin(t)]]);
  }
  return out;
}

const api = { TAU, wrap, makeField, degreeAlong, solve, relaxed, wrapSegment, wrapAll, lift, circle, snap, rawPhase };
if (typeof module !== 'undefined' && module.exports) module.exports = api;
else root.Torus = api;
})(typeof window !== 'undefined' ? window : globalThis);
