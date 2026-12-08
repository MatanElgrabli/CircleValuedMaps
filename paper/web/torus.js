/* The mathematics behind the interactive figures, without any drawing.
   Everything lives on the flat torus R^2/(2 pi Z)^2, drawn as the square [0, 2 pi]^2.
   Loaded by the page (window.Torus) and by test-torus.js (node). */
(function (root) {
'use strict';
const TAU = 2 * Math.PI;
const wrap = x => x - TAU * Math.round(x / TAU);

/* ---------- coordinates ----------
   The torus is R^2 / Lambda with Lambda spanned by w1 = (2 pi, 0) and w2 = 2 pi tau, tau = (tr, ti), ti > 0.
   Points are given in chart coordinates xi in [0, 2 pi]^2, with plane point x = xi1 + tr xi2, y = ti xi2;
   translating by a lattice vector adds 2 pi k to xi.  The square torus is tau = (0, 1). */
const SQUARE = [0, 1];
const toPlane = (v, tau) => { tau = tau || SQUARE; return [v[0] + tau[0] * v[1], tau[1] * v[1]]; };
const toChart = (z, tau) => { tau = tau || SQUARE; return [z[0] - tau[0] / tau[1] * z[1], z[1] / tau[1]]; };

/* ---------- a map with prescribed vortices and edge degrees ----------
   With q = exp(i pi tau) and theta_1(w) = 2 sum (-1)^n q^((n+1/2)^2) sin((2n+1) w), the product of
   theta_1((z - p_i)/2) / theta_1((z - n_i)/2) is periodic under z -> z + 2 pi and is multiplied by exp(i s),
   s = sum (p_i - n_i), under z -> z + 2 pi tau.  Its argument, minus Re(s) xi2 / (2 pi), is the phase of a map
   of the torus to the circle with degree +1 at each p_i and -1 at each n_i; adding a xi1 + b xi2 with integers
   a, b sets the degrees D1, D2 on the edges xi2 = 0 and xi1 = 0. */
const NT = 6;
function coefficients(tau) {
  const C = [];
  for (let n = 0; n < NT; n++) {
    const e = (n + 0.5) * (n + 0.5), mag = (n % 2 ? -2 : 2) * Math.exp(-Math.PI * tau[1] * e), ang = Math.PI * tau[0] * e;
    C.push([mag * Math.cos(ang), mag * Math.sin(ang)]);
  }
  return C;
}
function thetaArg(C, al, be) { // the argument of theta_1(al + i be)
  let re = 0, im = 0;
  for (let n = 0; n < NT; n++) {
    const k = 2 * n + 1, X = Math.sin(k * al) * Math.cosh(k * be), Y = Math.cos(k * al) * Math.sinh(k * be);
    re += C[n][0] * X - C[n][1] * Y; im += C[n][0] * Y + C[n][1] * X;
  }
  return Math.atan2(im, re);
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

function makeField(P, N, D1, D2, tau) {
  tau = tau || SQUARE;
  const [tr, ti] = tau, C = coefficients(tau);
  const vz = P.map(v => [v, 1]).concat(N.map(v => [v, -1])).map(([v, s]) => [v[0] + tr * v[1], ti * v[1], s]);
  const sRe = vz.reduce((t, [vr, , s]) => t + s * vr, 0);
  const raw = (x, y) => {
    const zr = x + tr * y, zi = ti * y;
    let a = 0;
    for (const [vr, vi, s] of vz) a += s * thetaArg(C, (zr - vr) / 2, (zi - vi) / 2);
    return a - sRe * y / TAU;
  };
  const a = D1 - degreeAlong(t => raw(t, 0)), b = D2 - degreeAlong(t => raw(0, t));
  const phase = (x, y) => raw(x, y) + a * x + b * y;
  /* phases at the centres of a G x G grid on the chart square; the real part of the argument of sin is a
     sum of a term in the column and a term in the row, so the addition formulas separate the work */
  function grid(G) {
    const out = new Float64Array(G * G), h = TAU / G;
    const sA = new Float64Array(NT * G), cA = new Float64Array(NT * G), sB = new Float64Array(NT * G), cB = new Float64Array(NT * G);
    const ch = new Float64Array(NT * G), sh = new Float64Array(NT * G);
    for (const [vr, vi, s] of vz) {
      for (let n = 0; n < NT; n++) {
        const k = 2 * n + 1;
        for (let i = 0; i < G; i++) {
          const t = (i + 0.5) * h, A = k * (t - vr) / 2, B = k * tr * t / 2, be = k * (ti * t - vi) / 2;
          sA[n * G + i] = Math.sin(A); cA[n * G + i] = Math.cos(A);
          sB[n * G + i] = Math.sin(B); cB[n * G + i] = Math.cos(B);
          ch[n * G + i] = Math.cosh(be); sh[n * G + i] = Math.sinh(be);
        }
      }
      for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
        let re = 0, im = 0;
        for (let n = 0; n < NT; n++) {
          const ii = n * G + i, jj = n * G + j;
          const sk = sA[ii] * cB[jj] + cA[ii] * sB[jj], ck = cA[ii] * cB[jj] - sA[ii] * sB[jj];
          const X = sk * ch[jj], Y = ck * sh[jj];
          re += C[n][0] * X - C[n][1] * Y; im += C[n][0] * Y + C[n][1] * X;
        }
        out[j * G + i] += s * Math.atan2(im, re);
      }
    }
    for (let j = 0; j < G; j++) {
      const y = (j + 0.5) * h;
      for (let i = 0; i < G; i++) out[j * G + i] += (b - sRe / TAU) * y + a * (i + 0.5) * h;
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

/* min over permutations s and k_1 + ... + k_m = K of sum |p_i - n_s(i) + 2 pi k_i|, lengths measured in the
   plane (chart coordinates in, chart coordinates out).  Exact: every k_i is searched in the region where one
   term alone does not exceed the best total found so far. */
function lengthOf(c, tau) { const z = toPlane(c, tau); return Math.hypot(z[0], z[1]); }
function searchBox(c, r, tau) { // the integer k with |M(c + 2 pi k)| <= r lie in this box
  tau = tau || SQUARE;
  const rho = [Math.hypot(1, tau[0] / tau[1]) * r, r / tau[1]];
  return [0, 1].map(d => [Math.ceil((-c[d] - rho[d]) / TAU), Math.floor((-c[d] + rho[d]) / TAU)]);
}
function solve(P, N, K, tau) {
  const m = P.length;
  const cost = (c, k) => lengthOf([c[0] + TAU * k[0], c[1] + TAU * k[1]], tau);
  if (!m) {
    const c = [Math.PI + 0.1234, Math.PI + 0.0457]; // a generic point of the closed geodesic
    const segs = K[0] || K[1] ? [[[c[0] - Math.PI * K[0], c[1] - Math.PI * K[1]], [c[0] + Math.PI * K[0], c[1] + Math.PI * K[1]]]] : [];
    return { len: cost([0, 0], K), sigma: [], ks: [], segs };
  }
  let best = null;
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
      const [bx, by] = searchBox(c[i], best.len - used, tau);
      for (let x = bx[0]; x <= bx[1]; x++) for (let y = by[0]; y <= by[1]; y++) {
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
function nearest(c, tau) { // the k minimizing |c + 2 pi k|
  let bd = lengthOf(c, tau), bk = [0, 0];
  const [bx, by] = searchBox(c, bd, tau);
  for (let x = bx[0]; x <= bx[1]; x++) for (let y = by[0]; y <= by[1]; y++) {
    const d = lengthOf([c[0] + TAU * x, c[1] + TAU * y], tau);
    if (d < bd - 1e-12) { bd = d; bk = [x, y]; }
  }
  return [bd, bk];
}
function relaxed(P, N, tau) {
  const m = P.length;
  let best = { len: m ? Infinity : 0, sigma: [], ks: [], segs: [] };
  for (const s of perms(m)) {
    let tot = 0;
    const ks = [];
    for (let i = 0; i < m; i++) {
      const [d, k] = nearest([P[i][0] - N[s[i]][0], P[i][1] - N[s[i]][1]], tau);
      tot += d; ks.push(k);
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

const api = { TAU, wrap, makeField, degreeAlong, solve, relaxed, wrapSegment, wrapAll, lift, circle, snap, toPlane, toChart, lengthOf };
if (typeof module !== 'undefined' && module.exports) module.exports = api;
else root.Torus = api;
})(typeof window !== 'undefined' ? window : globalThis);
