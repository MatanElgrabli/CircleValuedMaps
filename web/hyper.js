/* The surface of genus two of Example ex:genus2: the regular octagon O with interior angles pi/4 in the Poincare disc,
   with side k + 2 glued to side k for k = 0, 1, 4, 5.  An isometry z -> (a z + b) / (conj(b) z + conj(a)), |a|^2 - |b|^2 = 1,
   is stored as [Re a, Im a, Re b, Im b].  Used by the web version and by test-hyper.js. */
(function (root) {
'use strict';
const TAU = 2 * Math.PI, SQ2 = Math.SQRT2;
const RHO = Math.acosh(1 + SQ2);        // inradius: cosh = cot(pi/8)
const RCIRC = Math.acosh(3 + 2 * SQ2);  // circumradius: cosh = cot(pi/8)^2
const VR = Math.tanh(RCIRC / 2);        // Euclidean radius of the vertices, 2^(-1/4)
const ID = [1, 0, 0, 0];

function mul(g, h) {
  const [a1r, a1i, b1r, b1i] = g, [a2r, a2i, b2r, b2i] = h;
  return [a1r * a2r - a1i * a2i + b1r * b2r + b1i * b2i, a1r * a2i + a1i * a2r + b1i * b2r - b1r * b2i,
    a1r * b2r - a1i * b2i + b1r * a2r + b1i * a2i, a1r * b2i + a1i * b2r + b1i * a2r - b1r * a2i];
}
const inv = g => [g[0], -g[1], -g[2], -g[3]];
function apply(g, z) {
  const [ar, ai, br, bi] = g, [x, y] = z;
  const nr = ar * x - ai * y + br, ni = ar * y + ai * x + bi; // a z + b
  const dr = br * x + bi * y + ar, di = br * y - bi * x - ai; // conj(b) z + conj(a)
  const q = dr * dr + di * di;
  return [(nr * dr + ni * di) / q, (ni * dr - nr * di) / q];
}
const rot = al => [Math.cos(al / 2), Math.sin(al / 2), 0, 0];
const trans = (phi, d) => [Math.cosh(d / 2), 0, Math.sinh(d / 2) * Math.cos(phi), Math.sinh(d / 2) * Math.sin(phi)];
function dist(z, w) {
  const dx = z[0] - w[0], dy = z[1] - w[1];
  const er = 1 - (w[0] * z[0] + w[1] * z[1]), ei = -(w[0] * z[1] - w[1] * z[0]); // 1 - conj(w) z
  return 2 * Math.atanh(Math.min(1 - 1e-16, Math.hypot(dx, dy) / Math.hypot(er, ei)));
}
const d0 = g => Math.acosh(Math.max(1, g[0] * g[0] + g[1] * g[1] + g[2] * g[2] + g[3] * g[3])); // d(0, g 0)
const transLength = g => 2 * Math.acosh(Math.max(1, Math.abs(g[0])));                           // 2 cosh(l/2) = |tr g|

/* the side pairings: S[k] maps O onto the octagon across side k (side k has its midpoint at angle k pi/4) */
const theta = k => k * Math.PI / 4;
const PAIR = { 0: 0, 1: 1, 4: 2, 5: 3 };
const S = [], CL = [];
for (const k of [0, 1, 4, 5]) {
  S[k] = mul(trans(theta(k), 2 * RHO), rot(Math.PI / 2)); // side k + 2 to side k: rotate by theta_k - theta_(k+2) + pi, then translate
  S[k + 2] = inv(S[k]);
  CL[k] = [0, 0, 0, 0]; CL[k][PAIR[k]] = 1;
  CL[k + 2] = [0, 0, 0, 0]; CL[k + 2][PAIR[k]] = -1;
}
const CENTRES = S.map(g => apply(g, [0, 0]));
const vertex = k => [VR * Math.cos(theta(k) + Math.PI / 8), VR * Math.sin(theta(k) + Math.PI / 8)]; // between sides k and k + 1
const VERTS = Array.from({ length: 8 }, (_, k) => vertex(k));

/* the side of O beyond which z lies, or -1: O is the Dirichlet domain of 0 */
function beyond(z) {
  const d = dist(z, [0, 0]);
  let best = -1, bd = d - 1e-12;
  for (let k = 0; k < 8; k++) { const e = dist(z, CENTRES[k]); if (e < bd) { bd = e; best = k; } }
  return best;
}
function reduce(z) { // the point of O that represents z
  for (let n = 0; n < 60; n++) { const k = beyond(z); if (k < 0) return z; z = apply(S[k + (k % 4 < 2 ? 2 : -2)], z); }
  return z;
}

/* points of the geodesic from z to w */
function geodesic(z, w, n) {
  const to = q => { // (q - z) / (1 - conj(z) q)
    const nr = q[0] - z[0], ni = q[1] - z[1], dr = 1 - (z[0] * q[0] + z[1] * q[1]), di = -(z[0] * q[1] - z[1] * q[0]), s = dr * dr + di * di;
    return [(nr * dr + ni * di) / s, (ni * dr - nr * di) / s];
  };
  const back = q => { // (q + z) / (1 + conj(z) q)
    const nr = q[0] + z[0], ni = q[1] + z[1], dr = 1 + (z[0] * q[0] + z[1] * q[1]), di = z[0] * q[1] - z[1] * q[0], s = dr * dr + di * di;
    return [(nr * dr + ni * di) / s, (ni * dr - nr * di) / s];
  };
  const v = to(w), r = Math.hypot(v[0], v[1]), out = [];
  if (r < 1e-15) return [z, w];
  const D = 2 * Math.atanh(Math.min(1 - 1e-16, r));
  for (let t = 0; t <= n; t++) { const s = Math.tanh(t / n * D / 2) / r; out.push(back([v[0] * s, v[1] * s])); }
  return out;
}
/* a path in the disc, starting in O, cut into pieces inside O (each piece may overshoot the sides a little) */
function project(points) {
  const pieces = [];
  let T = ID, z0 = points[0];
  for (let n = 0, k = beyond(z0); n < 60 && k >= 0; n++, k = beyond(z0)) { T = mul(T, S[k]); z0 = apply(S[k + (k % 4 < 2 ? 2 : -2)], z0); }
  let cur = [z0], prev = z0;
  for (let i = 1; i < points.length; i++) {
    let z = apply(inv(T), points[i]), k = beyond(z);
    if (k < 0) { cur.push(z); prev = z; continue; }
    cur.push(z);
    pieces.push(cur);
    let p = prev;
    for (let n = 0; n < 8 && k >= 0; n++) { // usually one step; near a vertex possibly more
      T = mul(T, S[k]);
      const back = S[k + (k % 4 < 2 ? 2 : -2)];
      z = apply(back, z); p = apply(back, p);
      k = beyond(z);
    }
    cur = [p, z]; prev = z;
  }
  pieces.push(cur);
  return pieces;
}
/* the point of the axis of a hyperbolic g closest to 0 */
function axisPoint(g) {
  const [ar, ai, br, bi] = g, s = Math.sqrt(Math.max(0, ar * ar - 1)), q = br * br + bi * bi;
  const fix = sg => { const nr = sg * s, ni = ai; return [(nr * br - ni * bi) / q, (ni * br + nr * bi) / q]; }; // (i Im a +- s) / conj(b)
  const e1 = fix(1), e2 = fix(-1), m = [e1[0] + e2[0], e1[1] + e2[1]], ml = Math.hypot(m[0], m[1]);
  if (ml < 1e-12) return [0, 0];
  const ca = ml / 2, sa = Math.sqrt(Math.max(0, 1 - ca * ca)), r = (1 - sa) / ca;
  return [r * m[0] / ml, r * m[1] / ml];
}

/* ---------- the group elements g with d(0, g 0) <= R, found by walking from tile to tile ---------- */
const OFF = 8, W = 2 * OFF + 1, NK = W * W * W * W;
const keyOf = c => (((c[0] + OFF) * W + c[1] + OFF) * W + c[2] + OFF) * W + c[3] + OFF;
function classOf(key) { const c = []; for (let d = 3; d >= 0; d--) { c[d] = key % W - OFF; key = Math.floor(key / W); } return c; }

function create(R) {
  const els = [ID], cls = [[0, 0, 0, 0]], dd = [0], seen = new Map([['0,0', 0]]);
  for (let q = 0; q < els.length; q++) {
    for (let k = 0; k < 8; k++) {
      const h = mul(els[q], S[k]), dh = d0(h);
      if (dh > R) continue;
      const key = Math.round(2 * (h[0] * h[2] - h[1] * h[3]) * 1e3) + ',' + Math.round(2 * (h[0] * h[3] + h[1] * h[2]) * 1e3); // 2 a b
      if (seen.has(key)) continue;
      const c = cls[q].map((v, i) => v + CL[k][i]);
      if (c.some(v => Math.abs(v) > OFF)) continue;
      seen.set(key, els.length); els.push(h); cls.push(c); dd.push(dh);
    }
  }
  const n = els.length, M = new Float64Array(4 * n), K = new Int32Array(n), D = new Float64Array(n);
  els.forEach((g, i) => { M.set(g, 4 * i); K[i] = keyOf(cls[i]); D[i] = dd[i]; });
  const T1 = R - 2 * RCIRC; // values up to T1 are certified: the candidates for them were all enumerated
  /* closed geodesics: the least translation length in each class, attained by an element whose axis is near 0 */
  const L = new Map();
  for (let i = 1; i < n; i++) {
    const g = els[i], l = transLength(g);
    if (l > T1) continue;
    const o = L.get(K[i]);
    if (!o || l < o.len - 1e-9 || (l < o.len + 1e-9 && D[i] < D[o.i])) L.set(K[i], { len: l, i });
  }
  /* least total length of at most two closed geodesics in each class, as a sparse table */
  const C = new Map([[keyOf([0, 0, 0, 0]), { len: 0, loops: [] }]]);
  const Ls = [...L.entries()].map(([k, o]) => ({ c: classOf(k), len: o.len, i: o.i }));
  for (let round = 0; round < 2; round++) {
    for (const [k, o] of [...C.entries()]) {
      if (o.loops.length !== round) continue;
      const c = classOf(k);
      for (const l of Ls) {
        const tot = o.len + l.len;
        if (tot > T1) continue;
        const c2 = c.map((v, d) => v + l.c[d]);
        if (c2.some(v => Math.abs(v) > OFF)) continue;
        const k2 = keyOf(c2), e = C.get(k2);
        if (!e || tot < e.len - 1e-12) C.set(k2, { len: tot, loops: o.loops.concat([l]) });
      }
    }
  }
  const A = new Float64Array(NK), Ai = new Int32Array(NK);
  /* the minimum of (cover) for one pair of vortices and the class h */
  function solve(zN, zP, h) {
    A.fill(Infinity);
    let sp = Infinity, spi = 0;
    for (let i = 0; i < n; i++) {
      const g = [M[4 * i], M[4 * i + 1], M[4 * i + 2], M[4 * i + 3]], d = dist(zN, apply(g, zP));
      if (d < A[K[i]]) { A[K[i]] = d; Ai[K[i]] = i; }
      if (d < sp) { sp = d; spi = i; }
    }
    let best = { len: Infinity };
    for (const [k, o] of C) {
      const c0 = classOf(k).map((v, d) => h[d] - v);
      if (c0.some(v => Math.abs(v) > OFF)) continue;
      const k0 = keyOf(c0), a = A[k0];
      if (a + o.len < best.len - 1e-12) best = { len: a + o.len, arc: { i: Ai[k0], len: a, c: c0 }, loops: o.loops };
    }
    if (!isFinite(best.len)) { // no candidate in the table: report the arc alone, uncertified
      const k0 = keyOf(h.map(v => Math.max(-OFF, Math.min(OFF, v))));
      best = { len: A[k0], arc: { i: Ai[k0], len: A[k0], c: h.slice() }, loops: [] };
    }
    best.certified = best.len <= T1;
    best.relaxed = { len: sp, i: spi, c: classOf(K[spi]) };
    return best;
  }
  const el = i => [M[4 * i], M[4 * i + 1], M[4 * i + 2], M[4 * i + 3]];
  return { n, T1, solve, el, cls: i => classOf(K[i]), d0: i => D[i], L: Ls };
}

const api = { TAU, RHO, RCIRC, VR, ID, S, CL, VERTS, CENTRES, mul, inv, apply, dist, d0, transLength, beyond, reduce, geodesic, project, axisPoint, create };
if (typeof module !== 'undefined' && module.exports) module.exports = api;
else root.Hyper = api;
})(this);
