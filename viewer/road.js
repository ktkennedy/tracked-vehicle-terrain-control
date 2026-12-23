// 도로 계산: 제어점 -> 촘촘한 도로, 추진력, 맵 파일. 화면과 무관한 함수만 둔다.
const TAU = Math.PI * 2, clamp = (v, a, b) => Math.min(b, Math.max(a, v)), mod = (a, n) => ((a % n) + n) % n;

// 주기 3차 스플라인 (C2). t: 오름차순 마디, T: 주기
function spline(t, y, T) {
  const n = t.length, h = t.map((v, i) => (i < n - 1 ? t[i + 1] : t[0] + T) - v), d = y.map((v, i) => (y[(i + 1) % n] - v) / h[i]);
  const A = [], b = [];
  for (let i = 0; i < n; i++) { const p = (i + n - 1) % n, r = new Float64Array(n); r[p] += h[p]; r[i] += 2 * (h[p] + h[i]); r[(i + 1) % n] += h[i]; A.push(r); b.push(6 * (d[i] - d[p])); }
  for (let c = 0; c < n; c++) for (let r = c + 1; r < n; r++) { const f = A[r][c] / A[c][c]; if (!f) continue; for (let k = c; k < n; k++) A[r][k] -= f * A[c][k]; b[r] -= f * b[c]; }
  const M = new Float64Array(n);
  for (let r = n - 1; r >= 0; r--) { let v = b[r]; for (let k = r + 1; k < n; k++) v -= A[r][k] * M[k]; M[r] = v / A[r][r]; }
  return q => { q = mod(q - t[0], T) + t[0]; let i = 0, j = n; while (j - i > 1) { const m = (i + j) >> 1; t[m] <= q ? i = m : j = m; }
    const u = q - t[i], e = h[i] - u, k = (i + 1) % n;
    return (M[i] * e * e * e + M[k] * u * u * u) / (6 * h[i]) + (y[i] / h[i] - M[i] * h[i] / 6) * e + (y[k] / h[i] - M[k] * h[i] / 6) * u; };
}
// 넘침 없는 주기 보간 (뱅크, 폭)
function pchip(t, y, T) {
  const n = t.length, h = t.map((v, i) => (i < n - 1 ? t[i + 1] : t[0] + T) - v), d = y.map((v, i) => (y[(i + 1) % n] - v) / h[i]);
  const m = d.map((v, i) => { const p = (i + n - 1) % n; if (d[p] * v <= 0) return 0; const a = 2 * h[i] + h[p], b = h[i] + 2 * h[p]; return (a + b) / (a / d[p] + b / v); });
  return q => { q = mod(q - t[0], T) + t[0]; let i = 0, j = n; while (j - i > 1) { const c = (i + j) >> 1; t[c] <= q ? i = c : j = c; }
    const u = (q - t[i]) / h[i], k = (i + 1) % n, u2 = u * u, u3 = u2 * u;
    return (2 * u3 - 3 * u2 + 1) * y[i] + (u3 - 2 * u2 + u) * h[i] * m[i] + (3 * u2 - 2 * u3) * y[k] + (u3 - u2) * h[i] * m[k]; };
}

function finish(R) {            // psi, kappa, grade 를 채운다
  const { n, ds, x, y, z } = R; R.psi = []; R.kappa = []; R.grade = [];
  for (let i = 0; i < n; i++) {
    const a = (i + n - 1) % n, b = (i + 1) % n, dx = (x[b] - x[a]) / (2 * ds), dy = (y[b] - y[a]) / (2 * ds);
    const ax = (x[b] - 2 * x[i] + x[a]) / ds ** 2, ay = (y[b] - 2 * y[i] + y[a]) / ds ** 2;
    R.psi.push(Math.atan2(dy, dx)); R.kappa.push((dx * ay - dy * ax) / Math.max((dx * dx + dy * dy) ** 1.5, 1e-9)); R.grade.push((z[b] - z[a]) / (2 * ds));
  }
  return R;
}
// 제어점 {x,y,z,bank[deg],w} -> 도로
function fromPoints(P) {
  const n = P.length, t = [0]; for (let i = 0; i < n; i++) t.push(t[i] + Math.max(.01, Math.hypot(P[(i + 1) % n].x - P[i].x, P[(i + 1) % n].y - P[i].y)));
  const T = t.pop(), fx = spline(t, P.map(p => p.x), T), fy = spline(t, P.map(p => p.y), T), K = 4000, X = [], Y = [], S = [0];
  for (let i = 0; i <= K; i++) { X.push(fx(i * T / K)); Y.push(fy(i * T / K)); if (i) S.push(S[i - 1] + Math.hypot(X[i] - X[i - 1], Y[i] - Y[i - 1])); }
  const L = S[K], N = clamp(Math.round(L / .5), 200, 1600), ds = L / N;
  const at = v => { const f = v * K / T, i = Math.min(K - 1, Math.floor(f)); return S[i] + (S[i + 1] - S[i]) * (f - i); };
  const sk = t.map(at), fz = spline(sk, P.map(p => p.z), L), fb = pchip(sk, P.map(p => p.bank), L), fw = pchip(sk, P.map(p => p.w), L);
  const R = { n: N, ds, L, sk, x: [], y: [], z: [], bank: [], hw: [] };
  for (let i = 0, j = 0; i < N; i++) { const s = i * ds; while (j < K - 1 && S[j + 1] < s) j++; const u = (j + (s - S[j]) / (S[j + 1] - S[j])) * T / K;
    R.x.push(fx(u)); R.y.push(fy(u)); R.z.push(fz(s)); R.bank.push(fb(s) * Math.PI / 180); R.hw.push(fw(s) / 2); }
  return finish(R);
}
function fromDense(D) { const n = D.x.length; return finish({ n, L: D.L, ds: D.L / n, sk: [], x: D.x, y: D.y, z: D.z, bank: D.bank, hw: D.hw }); }
function val(R, k, s) { const f = mod(s, R.L) / R.ds, i = Math.floor(f) % R.n, u = f - Math.floor(f), a = R[k]; return a[i] + (a[(i + 1) % R.n] - a[i]) * u; }
function toPoints(R, m) { const o = [], q = v => Math.round(v * 1000) / 1000; for (let i = 0; i < m; i++) { const s = i * R.L / m; o.push({ x: q(val(R, 'x', s)), y: q(val(R, 'y', s)), z: q(val(R, 'z', s)), bank: q(val(R, 'bank', s) * 180 / Math.PI), w: q(2 * val(R, 'hw', s)) }); } return o; }

// 궤도 차량(vsim/tracked/params.py 의 tracked_medium, 흙 real, 가정값)이 속도 v 로 버틸 때 더 힘든 궤도의 추진력 비율
const CAR = { m: 15000, g: 9.81, B: 2.6, L: 3.4, b: .5, c: 8e3, phi: 16 * Math.PI / 180, mu: .55, fr: .06, vlat: .1, seg: 6 };
function thrust(v, kappa, grade) {
  const c = CAR, th = Math.atan(grade), W = c.m * c.g, N = W * Math.cos(th), F = c.b * c.L * c.c + N / 2 * Math.tan(c.phi); let M = 0;
  for (let i = 0; i < c.seg; i++) { const xk = -c.L / 2 + (i + .5) * c.L / c.seg; M += c.mu * N / c.seg * xk * Math.tanh(v * kappa * xk / c.vlat); }
  const base = (N * c.fr + W * Math.sin(th)) / 2, t = M / c.B; return Math.max(Math.abs(base + t), Math.abs(base - t)) / F;
}

function checks(R, v) {
  const o = [], n = R.n, use = R.kappa.map((k, i) => thrust(v, k, R.grade[i])), iu = use.indexOf(Math.max(...use));
  o.push([use[iu] <= .8, use[iu] <= .8 ? `추진력은 가장 힘든 곳(${(iu * R.ds).toFixed(0)} m)에서 ${(use[iu] * 100).toFixed(0)} %로 여유가 있습니다.` : use[iu] <= 1 ? `추진력을 ${(iu * R.ds).toFixed(0)} m 지점에서 ${(use[iu] * 100).toFixed(0)} %까지 씁니다. 여유가 적습니다.` : `${(iu * R.ds).toFixed(0)} m 지점은 ${v} m/s로 버티는 데 추진력 ${(use[iu] * 100).toFixed(0)} %가 필요합니다. 속도가 떨어지거나 길에서 밀려날 수 있습니다.`]);
  let worst = 9, wi = 0; R.kappa.forEach((k, i) => { const q = 1 / Math.max(Math.abs(k), 1e-6) / R.hw[i]; if (q < worst) worst = q, wi = i; });
  const Rm = 1 / Math.max(Math.abs(R.kappa[wi]), 1e-6);
  o.push([worst > 1.3, worst > 1.3 ? `가장 급한 커브의 반지름은 ${(1 / Math.max(...R.kappa.map(Math.abs))).toFixed(1)} m입니다.` : `${(wi * R.ds).toFixed(0)} m 지점 커브가 반지름 ${Rm.toFixed(1)} m로 폭에 비해 너무 급합니다. 안쪽 가장자리가 접힙니다.`]);
  const w = 2 * Math.min(...R.hw); o.push([w >= 4.5, w >= 4.5 ? `가장 좁은 곳의 폭은 ${w.toFixed(1)} m입니다. 차 폭은 3.2 m입니다.` : `가장 좁은 곳이 ${w.toFixed(1)} m라서 폭 3.2 m인 차가 지나기 어렵습니다.`]);
  let hit = -1; const q = Math.max(1, Math.round(n / 400));
  for (let i = 0; i < n && hit < 0; i += q) for (let j = i + q; j < n; j += q) { const a = Math.min(j - i, n - j + i) * R.ds, c = R.hw[i] + R.hw[j]; if (a > 2.5 * c && Math.hypot(R.x[i] - R.x[j], R.y[i] - R.y[j]) < c) { hit = i; break; } }
  o.push([hit < 0, hit < 0 ? '길이 서로 겹치지 않습니다.' : `${(hit * R.ds).toFixed(0)} m 지점에서 길이 다른 구간과 겹칩니다. 시뮬레이터가 위치를 헷갈립니다.`]);
  return o;
}

function randomPoints() {
  const n = 14, r0 = 40 + Math.random() * 30, a = [2, 3, 4].map(k => [k, (.2 / k) * Math.random() + .03, Math.random() * TAU]), hz = [1, 2, 3].map(k => [k, r0 * .055 / k * (.5 + Math.random()), Math.random() * TAU]), hb = [2, 4].map(k => [k, 4 * Math.random(), Math.random() * TAU]);
  const sum = (H, t) => H.reduce((v, [k, m, p]) => v + m * Math.sin(k * t + p), 0), q = v => Math.round(v * 100) / 100;
  return Array.from({ length: n }, (_, i) => { const t = i * TAU / n, r = r0 * (1 + sum(a, t)); return { x: q(r * Math.cos(t)), y: q(r * Math.sin(t)), z: q(sum(hz, t)), bank: q(sum(hb, t)), w: q(7.5 + 1.5 * Math.sin(3 * t + hb[0][2])) }; });
}

// ---- 맵 파일 (vsim Track.load 형식)
function mapFiles(R, name, edit) {
  const f = v => v.toFixed(6), wall = sg => R.x.map((x, i) => f(x - sg * R.hw[i] * Math.sin(R.psi[i])) + ',' + f(R.y[i] + sg * R.hw[i] * Math.cos(R.psi[i]))).join('\n') + '\n', d = `maps/${name}/`;
  const g = Math.max(...R.grade.map(Math.abs)) * 100, b = Math.max(...R.bank.map(Math.abs)) * 180 / Math.PI;
  return { [d + 'Traj/centerline.txt']: R.x.map((x, i) => f(x) + ',' + f(R.y[i]) + ',0.0').join('\n') + '\n', [d + 'Traj/innerwall.txt']: wall(-1), [d + 'Traj/outerwall.txt']: wall(1),
    [d + 'Traj/road3d.txt']: '# s,z,bank,grade\n' + R.x.map((_, i) => [f(i * R.ds), f(R.z[i]), f(R.bank[i]), f(Math.atan(R.grade[i]))].join(',')).join('\n') + '\n',
    [d + 'meta.yaml']: `description: "hand-made road from the 3D road maker. ASSUMED shape, not a measured road."\nwidth: null\nunits: "m, rad"\nsmooth: 0.0\ngenerator:\n  kind: road_maker\nroad3d:\n  assumed: true\n  grade_max_pct: ${g.toFixed(2)}\n  bank_max_deg: ${b.toFixed(2)}\nlength: ${R.L.toFixed(4)}\n`,
    [d + 'road_edit.json']: JSON.stringify(edit), 'drive_road.py': DRIVE_PY, 'learn_road.py': LEARN_PY, 'bo_road.py': BO_PY };
}
function zip(files) {           // 압축 없는 zip
  const tab = Array.from({ length: 256 }, (_, i) => { for (let k = 0; k < 8; k++) i = i & 1 ? 0xEDB88320 ^ (i >>> 1) : i >>> 1; return i >>> 0; }), enc = new TextEncoder(), out = [], dir = []; let off = 0, cnt = 0, dl = 0;
  const now = new Date(), tm = now.getHours() << 11 | now.getMinutes() << 5, dt = (now.getFullYear() - 1980) << 9 | (now.getMonth() + 1) << 5 | now.getDate();
  for (const [name, text] of Object.entries(files)) {
    const N = enc.encode(name), D = enc.encode(text); let c = ~0; for (const b of D) c = tab[(c ^ b) & 255] ^ (c >>> 8); c = ~c >>> 0;
    const head = (sig, central) => { const v = new DataView(new ArrayBuffer(central ? 46 : 30)); let p = 0; const w2 = x => { v.setUint16(p, x, true); p += 2; }, w4 = x => { v.setUint32(p, x, true); p += 4; };
      w4(sig); if (central) w2(20); w2(20); w2(0x800); w2(0); w2(tm); w2(dt); w4(c); w4(D.length); w4(D.length); w2(N.length); w2(0); if (central) { w2(0); w2(0); w2(0); w4(0); w4(off); } return new Uint8Array(v.buffer); };
    const h = head(0x04034b50, false), e = head(0x02014b50, true); dir.push(e, N); dl += e.length + N.length; out.push(h, N, D); off += h.length + N.length + D.length; cnt++;
  }
  const v = new DataView(new ArrayBuffer(22)); v.setUint32(0, 0x06054b50, true); v.setUint16(8, cnt, true); v.setUint16(10, cnt, true); v.setUint32(12, dl, true); v.setUint32(16, off, true);
  return new Blob([...out, ...dir, v], { type: 'application/zip' });
}
function fromTxt(T) {           // {이름: 글} -> dense
  const rd = t => t.split('\n').filter(l => l.trim() && l[0] !== '#').map(l => l.split(/[,\s]+/).map(Number)).filter(r => r.length > 1 && r.every(Number.isFinite));
  const get = k => { const e = Object.keys(T).find(n => n.toLowerCase().endsWith(k)); return e ? rd(T[e]) : null; };
  let c = get('centerline.txt'); const r3 = get('road3d.txt'), wa = [get('innerwall.txt'), get('outerwall.txt')].filter(Boolean);
  if (!c || c.length < 8) throw Error('centerline.txt가 없거나 점이 너무 적습니다.');
  c = c.filter((p, i) => !i || Math.hypot(p[0] - c[i - 1][0], p[1] - c[i - 1][1]) > 1e-6); if (Math.hypot(c[0][0] - c.at(-1)[0], c[0][1] - c.at(-1)[1]) < 1e-6) c.pop();
  const S = [0]; c.forEach((p, i) => { const q = c[(i + 1) % c.length]; S.push(S[i] + Math.hypot(q[0] - p[0], q[1] - p[1])); });
  const L = S.at(-1), n = clamp(Math.round(L), 200, 1000), D = { L, x: [], y: [], z: [], bank: [], hw: [] }; let j = 0, k = 0;
  for (let i = 0; i < n; i++) {
    const s = i * L / n; while (S[j + 1] < s) j++; const u = (s - S[j]) / (S[j + 1] - S[j]), a = c[j], b = c[(j + 1) % c.length], x = a[0] + (b[0] - a[0]) * u, y = a[1] + (b[1] - a[1]) * u;
    D.x.push(x); D.y.push(y);
    if (r3) { while (k < r3.length - 1 && r3[k + 1][0] <= s) k++; const p = r3[k], q = r3[(k + 1) % r3.length], h = mod(q[0] - p[0], L) || 1, f = clamp((s - p[0]) / h, 0, 1); D.z.push(p[1] + (q[1] - p[1]) * f); D.bank.push((p[2] || 0) + ((q[2] || 0) - (p[2] || 0)) * f); } else { D.z.push(0); D.bank.push(0); }
    let hw = wa.length ? Infinity : 4; for (const w of wa) { let m = Infinity; for (const p of w) m = Math.min(m, (p[0] - x) ** 2 + (p[1] - y) ** 2); hw = Math.min(hw, Math.sqrt(m)); } D.hw.push(hw);
  }
  return D;
}
