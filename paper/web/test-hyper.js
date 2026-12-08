const H = require('./hyper.js');
let fails = 0;
const ok = (c, msg) => { if (!c) { fails++; console.log('FAIL', msg); } else console.log('ok  ', msg); };
const near = (a, b, e = 1e-9) => Math.abs(a - b) < e;
// the side pairings: S[k] 0 at distance 2 rho in direction k pi/4, S[k+2] = S[k]^-1, side k+2 onto side k
for (let k = 0; k < 8; k++) {
  const c = H.CENTRES[k];
  ok(near(H.dist([0, 0], c), 2 * H.RHO) && near(Math.atan2(c[1], c[0]), Math.atan2(Math.sin(k * Math.PI / 4), Math.cos(k * Math.PI / 4))), `S[${k}] moves 0 across side ${k}`);
}
for (const k of [0, 1, 4, 5]) {
  const m = H.mul(H.S[k], H.S[k + 2]);
  ok(near(m[0] * m[0] + m[1] * m[1], 1) && near(m[2], 0) && near(m[3], 0), `S[${k + 2}] = S[${k}]^-1`);
  // the vertices of side k+2 go to the vertices of side k, reversed
  const v = H.VERTS, a = H.apply(H.S[k], v[(k + 2) % 8]), b = H.apply(H.S[k], v[(k + 1) % 8]);
  ok(Math.hypot(a[0] - v[(k + 7) % 8][0], a[1] - v[(k + 7) % 8][1]) < 1e-9 && Math.hypot(b[0] - v[k][0], b[1] - v[k][1]) < 1e-9, `side ${k + 2} onto side ${k}, reversed`);
}
// tiling: distinct tiles have centres at least 2 rho apart; eight tiles meet at a vertex
const t0 = Date.now(), G = H.create(10);
console.log('enumerated', G.n, 'elements within 10 in', Date.now() - t0, 'ms');
let minsep = Infinity;
const cs = [];
for (let i = 0; i < G.n; i++) if (G.d0(i) < 6) cs.push(H.apply(G.el(i), [0, 0]));
for (let i = 0; i < cs.length; i++) for (let j = i + 1; j < cs.length; j++) minsep = Math.min(minsep, H.dist(cs[i], cs[j]));
ok(Math.abs(minsep - 2 * H.RHO) < 1e-6, `tile centres at least 2 rho apart (min ${minsep.toFixed(6)}, ${cs.length} tiles)`);
const v0 = H.VERTS[0];
let around = 0;
for (let i = 0; i < G.n; i++) if (G.d0(i) < 6) { const g = G.el(i); if (H.VERTS.some(v => { const w = H.apply(g, v); return Math.hypot(w[0] - v0[0], w[1] - v0[1]) < 1e-9; })) around++; }
ok(around === 8, `eight tiles at a vertex (${around})`);
// completeness of the walk: walking to R + RCIRC finds nothing new within R
const G2 = H.create(10 + H.RCIRC);
let inner = 0;
for (let i = 0; i < G2.n; i++) if (G2.d0(i) <= 10) inner++;
ok(inner === G.n, `walk complete within 10 (${inner} vs ${G.n})`);
// area: the number of tiles within R is about the area of the disc divided by 4 pi
console.log('tiles within 10:', G.n, 'area estimate', (2 * Math.PI * (Math.cosh(10) - 1) / (4 * Math.PI)).toFixed(0));
// the class map is a homomorphism: theta(g h) = theta(g) + theta(h) for g, h near the identity
// translation lengths: S[0] and the systole
const l0 = H.transLength(H.S[0]);
ok(near(l0, 2 * Math.acosh(Math.cosh(H.RHO) / Math.SQRT2)), `translation length of S[0]: ${l0.toFixed(6)}`);
const sys = Math.min(...G.L.map(l => l.len));
console.log('shortest closed geodesic', sys.toFixed(6), 'classes with loops <=T1:', G.L.length, 'T1', G.T1.toFixed(3));
// axis point: d(x, g x) = l(g)
for (const l of G.L.slice(0, 20)) { const g = G.el(l.i), x = H.axisPoint(g); if (!near(H.dist(x, H.apply(g, x)), l.len, 1e-7)) { fails++; console.log('FAIL axis', l.len, H.dist(x, H.apply(g, x))); } }
ok(true, 'axis points realize the translation length (20 classes)');
// reduce and beyond
for (let t = 0; t < 200; t++) {
  const z = [(Math.random() * 2 - 1) * 0.9, (Math.random() * 2 - 1) * 0.9];
  if (Math.hypot(...z) > 0.95) continue;
  const r = H.reduce(z);
  if (H.beyond(r) >= 0) { fails++; console.log('FAIL reduce'); break; }
}
ok(true, 'reduce lands in O');
// solve: the relaxed value is the distance on M; with the class of the relaxed arc, Sigma = Sigma'
const GS = H.create(12.5);
console.log('R = 12.5:', GS.n, 'elements; certified up to', GS.T1.toFixed(3));
const zN = [-0.2, 0.05], zP = [0.25, -0.1];
let t1 = Date.now();
const r0 = GS.solve(zN, zP, [0, 0, 0, 0]);
console.log('solve time', Date.now() - t1, 'ms');
ok(near(r0.len, H.dist(zN, zP)) && r0.loops.length === 0, `class 0: the straight arc (${r0.len.toFixed(4)})`);
ok(near(r0.relaxed.len, H.dist(zN, zP)), 'relaxed = straight arc for nearby points');
for (const h of [[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [2, 0, 0, 0], [1, -1, 1, -1], [0, 0, 2, 1]]) {
  const r = GS.solve(zN, zP, h);
  const tot = r.arc.c.map((v, d) => v + r.loops.reduce((t, l) => t + l.c[d], 0));
  ok(tot.every((v, d) => v === h[d]) && near(r.len, r.arc.len + r.loops.reduce((t, l) => t + l.len, 0)),
    `class ${h}: ${r.len.toFixed(4)} = arc ${r.arc.len.toFixed(4)} + ${r.loops.length} loop(s) ${r.certified ? '' : '(uncertified)'}`);
}
// a case where a closed geodesic is needed: N and P very close
{
  const a = [0.31, 0.12], b = [0.312, 0.121];
  const r = GS.solve(a, b, [1, 0, 0, 0]);
  console.log('close pair, class e1:', r.len.toFixed(4), 'arc', r.arc.len.toFixed(4), 'loops', r.loops.map(l => l.len.toFixed(4)));
}
console.log(fails ? `${fails} FAILURES` : 'all passed');
