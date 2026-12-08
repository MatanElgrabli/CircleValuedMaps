const T = require('./torus.js');
const TAU = T.TAU, PI = Math.PI;
let fails = 0;
const ok = (c, msg) => { if (!c) { fails++; console.log('FAIL', msg); } else console.log('ok  ', msg); };
const near = (a, b, e = 1e-6) => Math.abs(a - b) < e;

// 1. field: periodic, degrees
const P = [[1.3 * PI, PI]], N = [[0.7 * PI, PI]];
for (const [D1, D2] of [[0, 0], [1, 0], [0, 1], [-2, 3]]) {
  const f = T.makeField(P, N, D1, D2);
  ok(T.degreeAlong(t => f.phase(t, 0)) === D1 && T.degreeAlong(t => f.phase(0, t)) === D2, `edge degrees ${D1},${D2}`);
  // periodicity of u: phase(x+2pi,y)-phase(x,y) in 2piZ
  let maxe = 0;
  for (let k = 0; k < 50; k++) {
    const x = Math.random() * TAU, y = Math.random() * TAU;
    const dx = f.phase(x + TAU, y) - f.phase(x, y), dy = f.phase(x, y + TAU) - f.phase(x, y);
    maxe = Math.max(maxe, Math.abs(T.wrap(dx)), Math.abs(T.wrap(dy)));
  }
  ok(maxe < 1e-9, `periodic (err ${maxe.toExponential(2)})`);
  // degree around vortices
  const circ = (c, r) => T.degreeAlong(t => f.phase(c[0] + r * Math.cos(t), c[1] + r * Math.sin(t)));
  ok(circ(P[0], 0.2) === 1 && circ(N[0], 0.2) === -1 && circ([0.3, 0.3], 0.2) === 0, 'vortex degrees');
  // grid agrees with phase
  const G = 16, g = f.grid(G, 0, 0);
  let ge = 0;
  for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) ge = Math.max(ge, Math.abs(T.wrap(g[j * G + i] - f.phase((i + .5) * TAU / G, (j + .5) * TAU / G))));
  ok(ge < 1e-9, 'grid matches phase');
}
// 2. three pairs field degrees
{
  const P3 = [[1, 1], [4, 2], [2, 5]], N3 = [[5, 5], [3, 3.5], [0.5, 4]];
  const f = T.makeField(P3, N3, 1, -1);
  ok(T.degreeAlong(t => f.phase(t, 0)) === 1 && T.degreeAlong(t => f.phase(0, t)) === -1, '3 pairs edge degrees');
  const circ = (c, r) => T.degreeAlong(t => f.phase(c[0] + r * Math.cos(t), c[1] + r * Math.sin(t)));
  ok(P3.every(p => circ(p, .15) === 1) && N3.every(q => circ(q, .15) === -1), '3 pairs vortex degrees');
}
// 3. solver values
{
  const n = [PI / 2, PI / 2], p = [PI, PI / 2];
  const s = T.solve([p], [n], [0, 1]);
  ok(near(TAU * s.len, PI * PI * Math.sqrt(17)), `one pair Sigma = pi^2 sqrt17 (${(TAU * s.len / PI / PI).toFixed(6)} pi^2)`);
  const r = T.relaxed([p], [n]);
  ok(near(TAU * r.len, PI * PI), 'one pair Sigma\' = pi^2');
  const w = T.solve([], [], [-2, 1]);
  ok(near(TAU * w.len, 4 * PI * PI * Math.sqrt(5)), 'plane wave x+2y: 4 pi^2 sqrt5');
}
// 4. flux lemma numerically: b = s + 2pi K, with b = (1/2pi) int (-j2, j1)
{
  const P3 = [[1, 1], [4, 2]], N3 = [[5, 5], [3, 3.5]];
  for (const [D1, D2] of [[0, 0], [1, 2], [-1, 0]]) {
    const f = T.makeField(P3, N3, D1, D2);
    const G = 400, h = TAU / G;
    let J1 = 0, J2 = 0;
    for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
      const x = (i + .5) * h, y = (j + .5) * h, e = 1e-5;
      J1 += T.wrap(f.phase(x + e, y) - f.phase(x - e, y)) / (2 * e);
      J2 += T.wrap(f.phase(x, y + e) - f.phase(x, y - e)) / (2 * e);
    }
    J1 *= h * h; J2 *= h * h;
    const b = [-J2 / TAU, J1 / TAU];
    const s = [P3[0][0] + P3[1][0] - N3[0][0] - N3[1][0], P3[0][1] + P3[1][1] - N3[0][1] - N3[1][1]];
    const pred = [s[0] + TAU * -D2, s[1] + TAU * D1];
    ok(Math.hypot(b[0] - pred[0], b[1] - pred[1]) < 0.05, `flux lemma D=(${D1},${D2}): b=(${b.map(v => v.toFixed(3))}) pred=(${pred.map(v => v.toFixed(3))})`);
  }
}
// 5. lifting consistency: the optimal cut gives a consistent phase; a wrong one does not
{
  const P1 = [[1.3 * PI, PI]], N1 = [[0.7 * PI, PI]];
  for (const [D1, D2] of [[0, 0], [1, 0], [0, 1], [1, -1]]) {
    const f = T.makeField(P1, N1, D1, D2);
    const K = [-D2, D1];
    const sol = T.solve(P1, N1, K);
    const G = 96, psi = f.grid(G, 0, 0);
    const L = T.lift(psi, G, T.wrapAll(sol.segs, 0, 0), 0, 0);
    ok(L.bad === 0, `lift consistent for optimal cut D=(${D1},${D2}) bad=${L.bad}`);
    const R = T.relaxed(P1, N1);
    const L2 = T.lift(psi, G, T.wrapAll(R.segs, 0, 0), 0, 0);
    ok((D1 === 0 && D2 === 0) ? L2.bad === 0 : L2.bad > 0, `relaxed cut consistent iff no winding (bad=${L2.bad})`);
    // reversed orientation must fail when there are vortices
    const rev = T.wrapAll(sol.segs.map(([a, b]) => [b, a]), 0, 0);
    ok(T.lift(psi, G, rev, 0, 0).bad > 0, 'reversed cut inconsistent');
  }
  // three pairs
  const G = 128;
  const P3 = [[1, 1], [4, 2], [2, 5]].map(v => T.snap(v, G)), N3 = [[5, 5], [3, 3.5], [0.5, 4]].map(v => T.snap(v, G));
  const f = T.makeField(P3, N3, 1, 2);
  const sol = T.solve(P3, N3, [-2, 1]);
  const psi = f.grid(G, 0, 0);
  ok(T.lift(psi, G, T.wrapAll(sol.segs, 0, 0), 0, 0).bad === 0, '3 pairs lift consistent');
  // plane wave no vortices
  const f0 = T.makeField([], [], 1, 2), s0 = T.solve([], [], [-2, 1]);
  ok(T.lift(f0.grid(64, 0, 0), 64, T.wrapAll(s0.segs, 0, 0), 0, 0).bad === 0, 'plane wave lift consistent');
  // adding a CCW circle is still consistent (jump +2pi inside)
  const f1 = T.makeField([[1.3 * PI, PI]], [[0.7 * PI, PI]], 1, 0);
  const s1 = T.solve([[1.3 * PI, PI]], [[0.7 * PI, PI]], [0, 1]);
  const pcs = T.wrapAll(s1.segs, 0, 0).concat(T.circle([PI / 2, 1.5 * PI], 0.8, 48));
  ok(T.lift(f1.grid(96, 0, 0), 96, pcs, 0, 0).bad === 0, 'cut plus circle consistent');
}
// 6. solver: brute force cross-check random
{
  let worst = 0;
  for (let t = 0; t < 200; t++) {
    const m = 1 + (t % 3);
    const rnd = () => [Math.random() * TAU, Math.random() * TAU];
    const P = Array.from({ length: m }, rnd), N = Array.from({ length: m }, rnd);
    const K = [Math.floor(Math.random() * 5) - 2, Math.floor(Math.random() * 5) - 2];
    const s = T.solve(P, N, K);
    // brute: window
    let best = Infinity;
    const W = 4;
    const rec = (perm, i, used, kx, ky) => {
      if (i === m - 1) {
        const k = [K[0] - kx, K[1] - ky];
        best = Math.min(best, used + Math.hypot(P[i][0] - N[perm[i]][0] + TAU * k[0], P[i][1] - N[perm[i]][1] + TAU * k[1]));
        return;
      }
      for (let x = -W; x <= W; x++) for (let y = -W; y <= W; y++)
        rec(perm, i + 1, used + Math.hypot(P[i][0] - N[perm[i]][0] + TAU * x, P[i][1] - N[perm[i]][1] + TAU * y), kx + x, ky + y);
    };
    const ps = m === 1 ? [[0]] : m === 2 ? [[0, 1], [1, 0]] : [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    for (const p of ps) rec(p, 0, 0, 0, 0);
    worst = Math.max(worst, s.len - best);
    const ksum = s.ks.reduce((a, k) => [a[0] + k[0], a[1] + k[1]], [0, 0]);
    if (ksum[0] !== K[0] || ksum[1] !== K[1]) { fails++; console.log('FAIL ksum'); }
  }
  ok(worst < 1e-9, `solver matches brute force (worst excess ${worst.toExponential(2)})`);
}
// 7. wrapSegment total length
{
  const A = [1, 1], B = [1 + 3 * TAU, 1 + 2 * TAU];
  const pcs = T.wrapSegment(A, B, 0, 0);
  const L = pcs.reduce((t, [a, b]) => t + Math.hypot(b[0] - a[0], b[1] - a[1]), 0);
  ok(near(L, Math.hypot(3 * TAU, 2 * TAU)), 'wrapSegment preserves length');
  ok(pcs.every(([a, b]) => [a, b].every(p => p[0] >= -1e-9 && p[0] <= TAU + 1e-9 && p[1] >= -1e-9 && p[1] <= TAU + 1e-9)), 'pieces inside square');
}
// 8. other lattices: tau = (0.5, sqrt3/2) and a skew one
for (const tau of [[0.5, Math.sqrt(3) / 2], [0.31, 0.72], [-0.4, 1.3]]) {
  const P3 = [[1, 1], [4, 2]], N3 = [[5, 5], [3, 3.5]];
  for (const [D1, D2] of [[0, 0], [1, -1]]) {
    const f = T.makeField(P3, N3, D1, D2, tau);
    let maxe = 0;
    for (let k = 0; k < 50; k++) {
      const x = Math.random() * TAU, y = Math.random() * TAU;
      maxe = Math.max(maxe, Math.abs(T.wrap(f.phase(x + TAU, y) - f.phase(x, y))), Math.abs(T.wrap(f.phase(x, y + TAU) - f.phase(x, y))));
    }
    const circ = (c, r) => T.degreeAlong(t => f.phase(c[0] + r * Math.cos(t), c[1] + r * Math.sin(t)));
    ok(maxe < 1e-9 && T.degreeAlong(t => f.phase(t, 0)) === D1 && T.degreeAlong(t => f.phase(0, t)) === D2
      && P3.every(p => circ(p, .15) === 1) && N3.every(q => circ(q, .15) === -1), `tau=(${tau}) D=(${D1},${D2}) periodic, degrees`);
    const G = 24, g = f.grid(G);
    let ge = 0;
    for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) ge = Math.max(ge, Math.abs(T.wrap(g[j * G + i] - f.phase((i + .5) * TAU / G, (j + .5) * TAU / G))));
    ok(ge < 1e-9, `tau=(${tau}) grid matches phase`);
    const K = [-D2, D1], sol = T.solve(P3.map(v => T.snap(v, 128)), N3.map(v => T.snap(v, 128)), K, tau);
    const fs = T.makeField(P3.map(v => T.snap(v, 128)), N3.map(v => T.snap(v, 128)), D1, D2, tau);
    ok(T.lift(fs.grid(128), 128, T.wrapAll(sol.segs, 0, 0), 0, 0).bad === 0, `tau=(${tau}) optimal cut lifts consistently`);
  }
  // brute force
  let worst = 0;
  for (let t = 0; t < 60; t++) {
    const m = 1 + (t % 3), rnd = () => [Math.random() * TAU, Math.random() * TAU];
    const P = Array.from({ length: m }, rnd), N = Array.from({ length: m }, rnd);
    const K = [Math.floor(Math.random() * 5) - 2, Math.floor(Math.random() * 5) - 2];
    const s = T.solve(P, N, K, tau);
    let best = Infinity;
    const W = 5, L = (c, k) => T.lengthOf([c[0] + TAU * k[0], c[1] + TAU * k[1]], tau);
    const rec = (perm, i, used, kx, ky) => {
      const c = [P[i][0] - N[perm[i]][0], P[i][1] - N[perm[i]][1]];
      if (i === m - 1) { best = Math.min(best, used + L(c, [K[0] - kx, K[1] - ky])); return; }
      for (let x = -W; x <= W; x++) for (let y = -W; y <= W; y++) rec(perm, i + 1, used + L(c, [x, y]), kx + x, ky + y);
    };
    const ps = m === 1 ? [[0]] : m === 2 ? [[0, 1], [1, 0]] : [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    for (const p of ps) rec(p, 0, 0, 0, 0);
    worst = Math.max(worst, s.len - best);
  }
  ok(worst < 1e-9, `tau=(${tau}) solver matches brute force (${worst.toExponential(2)})`);
  // the flux lemma on this lattice: b - s = -D2 w1 + D1 w2 (plane coordinates)
  const f = T.makeField(P3, N3, 1, 2, tau), G = 300, h = TAU / G;
  let J = [0, 0];
  for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
    const x = (i + .5) * h, y = (j + .5) * h, e = 1e-5;
    const gx = T.wrap(f.phase(x + e, y) - f.phase(x - e, y)) / (2 * e), gy = T.wrap(f.phase(x, y + e) - f.phase(x, y - e)) / (2 * e);
    // plane gradient: d/dX = d/dxi1, d/dY = (d/dxi2 - tr d/dxi1)/ti; area element ti
    J[0] += gx * tau[1]; J[1] += (gy - tau[0] * gx);
  }
  J = J.map(v => v * h * h);
  const b = [-J[1] / TAU, J[0] / TAU];
  const sp = T.toPlane([P3[0][0] + P3[1][0] - N3[0][0] - N3[1][0], P3[0][1] + P3[1][1] - N3[0][1] - N3[1][1]], tau);
  const w2 = T.toPlane([0, TAU], tau), pred = [sp[0] - 2 * TAU + 1 * w2[0], sp[1] + w2[1]];
  ok(Math.hypot(b[0] - pred[0], b[1] - pred[1]) < 0.05, `tau=(${tau}) flux: b=(${b.map(v => v.toFixed(3))}) pred=(${pred.map(v => v.toFixed(3))})`);
}
console.log(fails ? `${fails} FAILURES` : 'all passed');
