{
const $ = i => document.getElementById(i), NS = 'http://www.w3.org/2000/svg', q2 = v => Math.round(v * 100) / 100, REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;
// ---- 상태
let doc = { base: 'offroad_loop', pts: null, dense: null }, R = null, sel = 0, undo = [], redo = [], logs = [], s = 15, t = 0, playing = false, cam = 0, drawMode = false, stroke = null, drag = null, k0 = null;
const extra = {};                                         // 불러온 도로와 주행
const preset = id => ROADS.find(r => r.id === id);
const snap = () => JSON.stringify(doc);
let sayT = 0; const say = m => { $('msg').textContent = m; $('msg').hidden = !m; clearTimeout(sayT); sayT = setTimeout(() => $('msg').hidden = true, 9000); };
function push() { undo.push(snap()); if (undo.length > 80) undo.shift(); redo = []; }
function editable() { if (doc.pts) return; const m = R.L > 1200 ? 40 : 24; doc.pts = toPoints(R, m); doc.dense = null; say(`원본을 점 ${m}개로 옮겨 고칩니다. 원래 맵은 그대로 남습니다.`); }
const BOOT = window.ROAD_BOOT; function keep() { try { if (doc.pts || (doc.dense && !BOOT)) localStorage.setItem('road-maker', snap()); } catch (e) { } }

// ---- 3D
const LN = {}, T3 = window.THREE; let G = null;
let soft = location.hash === '#simple';
if (T3) { try { G = start3d(); } catch (e) { soft = true; G = start3d(); } $('wait').hidden = true; softNote(); }
else $('wait').textContent = '3D 라이브러리를 받지 못했습니다. 새로고침해 주세요.';

function softNote() { $('soft').setAttribute('aria-pressed', soft); }
function swap(v) { soft = v; G.rn.domElement.remove(); G.ro.disconnect(); G.rn.dispose?.(); G = start3d(); softNote(); build3d(); fit(); pose(); }
function start3d() {
  T3.ColorManagement.legacyMode = false; const el = $('view'), rn = soft ? new SoftRenderer() : new T3.WebGLRenderer({ antialias: true });
  if (!soft) rn.domElement.addEventListener('webglcontextlost', e => { e.preventDefault(); setTimeout(() => { if (!soft) { swap(true); say('3D 가속이 꺼져서 간단 3D로 바꿨습니다.'); } }, 0); });
  rn.setPixelRatio(Math.min(devicePixelRatio, 2)); rn.outputEncoding = T3.sRGBEncoding; el.prepend(rn.domElement);
  const sc = new T3.Scene(), cm = new T3.PerspectiveCamera(50, 1, .3, 9000); sc.background = new T3.Color('#cdd9de'); sc.fog = new T3.Fog('#cdd9de', 300, 900);
  sc.add(new T3.HemisphereLight('#e8f0f5', '#8d7658', 1.05)); const sun = new T3.DirectionalLight('#fff0d6', 1.35); sun.position.set(-1, .85, .6); sc.add(sun);
  const world = new T3.Group(); sc.add(world);
  // 흙길 무늬: 좌우 바큇자국, 가장자리는 풀빛
  const cv = document.createElement('canvas'); cv.width = 256; cv.height = 512; const g = cv.getContext('2d'); g.fillStyle = '#b08b5e'; g.fillRect(0, 0, 256, 512); let sd = 7; const rnd = () => (sd = sd * 16807 % 2147483647) / 2147483647;
  for (const c of [84, 172]) { g.fillStyle = '#8a6540'; g.fillRect(c - 17, 0, 34, 512); g.fillStyle = '#75532f'; for (let y = 0; y < 512; y += 16) g.fillRect(c - 15, y, 30, 6); }
  for (let i = 0; i < 1500; i++) { const e = rnd(); g.fillStyle = ['#c5a273', '#9b774c', '#7f6443', '#d0b48a'][i % 4]; g.globalAlpha = .35; g.beginPath(); g.ellipse(e * 256, rnd() * 512, 1 + rnd() * 3, 1 + rnd() * 2, 0, 0, 7); g.fill(); }
  g.globalAlpha = .8; for (let i = 0; i < 260; i++) { g.fillStyle = i % 2 ? '#8b8a4e' : '#75783f'; const e = rnd() ** 2 * 26; g.fillRect(i % 4 < 2 ? e : 252 - e, rnd() * 512, 4, 7); }
  const tex = new T3.CanvasTexture(cv); tex.wrapT = T3.RepeatWrapping; tex.encoding = T3.sRGBEncoding; tex.anisotropy = 8;
  const mDirt = new T3.MeshLambertMaterial({ map: tex, side: T3.DoubleSide }), mCol = new T3.MeshLambertMaterial({ vertexColors: true, side: T3.DoubleSide }), mLand = new T3.MeshLambertMaterial({ vertexColors: true });
  const road = new T3.Mesh(new T3.BufferGeometry(), mDirt), land = new T3.Mesh(new T3.BufferGeometry(), mLand), edge = new T3.Mesh(new T3.BufferGeometry(), mCol); road.frustumCulled = land.frustumCulled = edge.frustumCulled = false; world.add(land, road, edge);
  const tree = new T3.InstancedMesh(new T3.ConeGeometry(1.7, 6, 7).translate(0, 4.2, 0), new T3.MeshLambertMaterial({ color: '#4f6136' }), 260), trunk = new T3.InstancedMesh(new T3.CylinderGeometry(.22, .3, 1.8, 5).translate(0, .8, 0), new T3.MeshLambertMaterial({ color: '#5c432b' }), 260), rock = new T3.InstancedMesh(new T3.DodecahedronGeometry(.8), new T3.MeshLambertMaterial({ color: '#958a7b', flatShading: true }), 200);
  for (const m of [tree, trunk, rock]) { m.frustumCulled = false; sc.add(m); }
  // 궤도 차량 6 x 3.2 m
  const car = new T3.Group(), olive = new T3.MeshLambertMaterial({ color: '#66703f' }), dark = new T3.MeshLambertMaterial({ color: '#2c2a25' }), lite = new T3.MeshLambertMaterial({ color: '#7d8850' });
  const box = (a, b, c, x, y, z, m) => { const o = new T3.Mesh(new T3.BoxGeometry(a, b, c), m); o.position.set(x, y, z); car.add(o); return o; };
  for (const z of [-1.3, 1.3]) { box(5.2, .75, .5, 0, .5, z, dark); box(6, .4, .5, .0, .75, z, dark); for (let i = -2; i <= 2; i++) { const w = new T3.Mesh(new T3.CylinderGeometry(.34, .34, .56, 14).rotateX(Math.PI / 2), lite); w.position.set(i * 1.02, .42, z); car.add(w); } box(5.8, .08, .62, 0, 1.0, z, olive); }
  box(5.4, .7, 2.1, 0, .95, 0, olive); box(1.1, .3, 2.1, 2.4, .8, 0, lite); const tur = new T3.Mesh(new T3.CylinderGeometry(.95, 1.2, .65, 8), lite); tur.position.set(-.3, 1.62, 0); car.add(tur);
  const brl = new T3.Mesh(new T3.CylinderGeometry(.09, .11, 3.6, 10).rotateZ(Math.PI / 2), olive); brl.position.set(2.2, 1.7, 0); car.add(brl); sc.add(car);
  const ghost = new T3.Group(), red = new Map([[olive, '#b3401f'], [lite, '#d2603a'], [dark, '#3a2420']].map(([m, c]) => [m, new T3.MeshLambertMaterial({ color: c })])); for (const c of car.children) { const o = c.clone(); o.material = red.get(c.material); ghost.add(o); } ghost.visible = false; sc.add(ghost);
  const ln = (c, top) => { const m = new T3.Mesh(new T3.BufferGeometry(), new T3.MeshBasicMaterial({ color: c, side: T3.DoubleSide, fog: false, depthTest: !top })); m.renderOrder = top ? 5 : 0; m.visible = false; m.frustumCulled = false; world.add(m); return m; }, lPlan = ln('#ffffff'), lPast = ln('#33421c'), lPast2 = ln('#8f2b10'), lHz = ln('#1495ff', 1), lHz2 = ln('#ff8a1f', 1);
  const signs = new T3.Group(); sc.add(signs); const pin = new T3.Mesh(new T3.SphereGeometry(1, 16, 12), new T3.MeshBasicMaterial({ color: '#d13a12' })); sc.add(pin);
  const o = { yaw: -.9, pit: .62, dist: 200, tx: 0, ty: 0, tz: 0 }; let need = true;
  const ptr = new Map(); let pd = 0;
  rn.domElement.addEventListener('pointerdown', e => { ptr.set(e.pointerId, [e.clientX, e.clientY]); rn.domElement.setPointerCapture(e.pointerId); });
  rn.domElement.addEventListener('pointermove', e => { const p = ptr.get(e.pointerId); if (!p) return; const dx = e.clientX - p[0], dy = e.clientY - p[1]; ptr.set(e.pointerId, [e.clientX, e.clientY]); if (cam) return;
    const move = () => { const k = o.dist / el.clientHeight; o.tx -= (Math.cos(o.yaw) * dx + Math.sin(o.yaw) * dy) * k; o.tz -= (-Math.sin(o.yaw) * dx + Math.cos(o.yaw) * dy) * k; };
    if (ptr.size === 2) { const [a, b] = [...ptr.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pd) o.dist = clamp(o.dist * pd / d, 12, 6000); pd = d; move(); } else if (e.shiftKey || e.buttons === 2) move(); else { o.yaw -= dx * .006; o.pit = clamp(o.pit + dy * .005, .06, 1.5); } need = true; });
  const up = e => { ptr.delete(e.pointerId); pd = 0; }; rn.domElement.addEventListener('pointerup', up); rn.domElement.addEventListener('pointercancel', up);
  rn.domElement.addEventListener('contextmenu', e => e.preventDefault());
  rn.domElement.addEventListener('wheel', e => { e.preventDefault(); if (!cam) { o.dist = clamp(o.dist * Math.exp(e.deltaY * .001), 12, 6000); need = true; } }, { passive: false });
  const size = () => { const w = el.clientWidth, h = el.clientHeight; rn.setSize(w, h, false); cm.aspect = w / h; cm.updateProjectionMatrix(); need = true; }; const ro = new ResizeObserver(size); ro.observe(el); size();
  for (const k in LN) delete LN[k]; return { ver: 0, ghost, lPlan, lPast, lPast2, lHz, lHz2, ro, rn, sc, cm, world, road, land, edge, tree, trunk, rock, car, signs, pin, o, mDirt, mCol, hgt: null, dirty: () => need = true, take: () => { const n = need; need = false; return n; } };
}
const noise = (x, y) => { const h = (a, b) => { const v = Math.sin(a * 127.1 + b * 311.7) * 43758.5453; return v - Math.floor(v); }, i = Math.floor(x), j = Math.floor(y), u = x - i, v = y - j, a = u * u * (3 - 2 * u), b = v * v * (3 - 2 * v); return (h(i, j) * (1 - a) + h(i + 1, j) * a) * (1 - b) + (h(i, j + 1) * (1 - a) + h(i + 1, j + 1) * a) * b - .5; };

// 색: 경사·뱅크는 파랑-회색-빨강, 추진력은 한 색이 진해지다가 100 % 를 넘으면 빨강
const mix = (a, b, u) => a.map((v, i) => v + (b[i] - v) * u), hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255), BLUE = hex('#2166ac'), GREY = hex('#d9d6cf'), RED = hex('#c22b1c'), PALE = hex('#f0dcc0'), DEEP = hex('#8a4b16');
const div = u => u < 0 ? mix(GREY, BLUE, Math.min(1, -u)) : mix(GREY, RED, Math.min(1, u)), css = c => `rgb(${c.map(v => Math.round(v * 255))})`;
const lin = c => c.map(v => v ** 2.2);
const paint = { grade: i => div(R.grade[i] / .15), bank: i => div(R.bank[i] / (8 * Math.PI / 180)), use: i => { const u = thrust(+$('v').value, R.kappa[i], R.grade[i]); return u > 1 ? RED : mix(PALE, DEEP, u); } };

function build3d(fast) {
  if (!G) return; G.ver++; const n = R.n, q = Math.max(1, Math.round(n / (soft ? 260 : 900))), I = []; for (let i = 0; i < n; i += q) I.push(i); I.push(0);
  const x0 = Math.min(...R.x), x1 = Math.max(...R.x), y0 = Math.min(...R.y), y1 = Math.max(...R.y), span = Math.max(x1 - x0, y1 - y0), pad = Math.max(35, span * .22), N = soft ? (fast ? 36 : 84) : fast ? 64 : 170, W = span + 2 * pad, cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, cell = W / N, sh = Math.max(2, cell * 1.6);
  // 도로 띠
  const mode = $('col').value, V = [], C = [], U = [], F = [], FS = [], K = [-1, -.6, -.2, .2, .6, 1], M = K.length + 2;
  I.forEach((i, a) => { const c = Math.cos(R.psi[i]), d = Math.sin(R.psi[i]), h = R.hw[i], sl = Math.tan(R.bank[i]), sv = a === I.length - 1 ? R.L : i * R.ds, col = mode === 'dirt' ? [1, 1, 1] : lin(paint[mode](i));
    [-h - sh, ...K.map(k => k * h), h + sh].forEach((e, j) => { const edge = j === 0 || j === M - 1, ec = clamp(e, -h, h); V.push(R.x[i] - e * d, R.z[i] - ec * sl + .06 - (edge ? .45 + cell * .16 : 0), -(R.y[i] + e * c)); C.push(...(edge ? lin(hex('#a98a60')) : col)); U.push(edge ? (j ? .99 : .01) : (ec / h + 1) / 2, sv / 9); }); });
  for (let a = 0; a < I.length - 1; a++) for (let j = 0; j < M - 1; j++) { const p = a * M + j; (j && j < M - 2 ? F : FS).push(p, p + M, p + 1, p + 1, p + M, p + M + 1); }
  const set = (g, k, v, m) => g.setAttribute(k, new T3.Float32BufferAttribute(v, m)); let g = new T3.BufferGeometry(); set(g, 'position', V, 3); set(g, 'color', C, 3); set(g, 'uv', U, 2); g.setIndex([...F, ...FS]); g.computeVertexNormals(); g.setIndex(F); G.road.geometry.dispose(); G.road.geometry = g; const g2 = g.clone(); g2.setIndex(FS); g2.setAttribute('color', new T3.Float32BufferAttribute(new Array(V.length / 3).fill(lin(hex('#a98a60'))).flat(), 3)); G.edge.geometry.dispose(); G.edge.geometry = g2; G.road.material = mode === 'dirt' ? G.mDirt : G.mCol;
  // 도로 밖 땅: 도로 높이를 거리 가중 평균으로 잇고 잡음을 더한 보기용 지형
  const step = Math.max(1, Math.round(n / (fast ? 90 : 200))), J = []; for (let i = 0; i < n; i += step) J.push(i);
  const zr = Math.max(...R.z) - Math.min(...R.z), amp = Math.min(9, 1.5 + zr * .35), fade = Math.max(10, span * .1), H = new Float32Array((N + 1) ** 2), P = [], Q = [];
  for (let b = 0; b <= N; b++) for (let a = 0; a <= N; a++) {
    const x = cx - W / 2 + a * cell, y = cy - W / 2 + b * cell; let sw = 0, sz = 0, bd = 1e18, bi = 0;
    for (const i of J) { const d = (x - R.x[i]) ** 2 + (y - R.y[i]) ** 2; if (d < bd) bd = d, bi = i; const w = 1 / (d * d + 1); sw += w; sz += w * R.z[i]; }
    for (let i = bi - step; i <= bi + step; i++) { const k = mod(i, n), d = (x - R.x[k]) ** 2 + (y - R.y[k]) ** 2; if (d < bd) bd = d, bi = k; }
    const d = Math.sqrt(bd), e = -(x - R.x[bi]) * Math.sin(R.psi[bi]) + (y - R.y[bi]) * Math.cos(R.psi[bi]), h = R.hw[bi], rz = R.z[bi] - clamp(e, -h, h) * Math.tan(R.bank[bi]), u = clamp((d - h - sh * .6) / fade, 0, 1), k = u * u * (3 - 2 * u), nz = noise(x / span * 5, y / span * 5) * 2 + noise(x / span * 13, y / span * 13) * .8 + noise(x / 9, y / 9) * .12;
    const z = rz * (1 - k) + (sz / sw + nz * amp) * k - (.3 + cell * .12) * clamp((h + sh * 1.1 - d) / (sh * .6), 0, 1); H[b * (N + 1) + a] = z; P.push(x, z, -y);
    const gr = noise(x / 14, y / 14) + noise(x / 4, y / 4) * .5, c = mix(hex('#8f8552'), hex('#6f7a44'), clamp(.5 + gr, 0, 1)); Q.push(...lin(mix(hex('#a98a60'), c, clamp((d - h - sh * .7) / 6, 0, 1))));
  }
  const E2 = []; for (let b = 0; b < N; b++) for (let a = 0; a < N; a++) { const p = b * (N + 1) + a; E2.push(p, p + 1, p + N + 1, p + 1, p + N + 2, p + N + 1); }
  g = new T3.BufferGeometry(); set(g, 'position', P, 3); set(g, 'color', Q, 3); g.setIndex(E2); g.computeVertexNormals(); G.land.geometry.dispose(); G.land.geometry = g;
  G.box = { cx, cy, span, W }; G.zmid = (Math.max(...R.z) + Math.min(...R.z)) / 2;
  for (const m of [G.tree, G.trunk, G.rock]) m.visible = !fast; G.signs.visible = !fast;
  if (!fast) { let sd = 11; const rnd = () => (sd = sd * 16807 % 2147483647) / 2147483647, spots = [];
    for (let k = 0; k < 2500 && spots.length < 460; k++) { const i = Math.floor(rnd() * n), e = (rnd() < .5 ? -1 : 1) * (R.hw[i] + 3.5 + rnd() ** 1.6 * Math.min(60, pad)), x = R.x[i] - e * Math.sin(R.psi[i]), y = R.y[i] + e * Math.cos(R.psi[i]); let ok = true; for (const j of J) if ((x - R.x[j]) ** 2 + (y - R.y[j]) ** 2 < (R.hw[j] + 3.2) ** 2) { ok = false; break; } if (!ok) continue;
      const fa = (x - cx + W / 2) / cell, fb = (y - cy + W / 2) / cell, a = Math.floor(fa), b = Math.floor(fb); if (a < 0 || b < 0 || a >= N || b >= N) continue; const u = fa - a, v = fb - b, h = (p, q) => H[(b + q) * (N + 1) + a + p]; spots.push([x, y, (h(0, 0) * (1 - u) + h(1, 0) * u) * (1 - v) + (h(0, 1) * (1 - u) + h(1, 1) * u) * v, .55 + rnd() * .7, rnd() * 6]); }
    G.spots = spots; }
  place(); G.dirty();
}
function place() {              // 높이 과장이 바뀔 때마다 나무와 표지를 다시 놓는다
  if (!G) return; const E = +$('ex').value, m = new T3.Matrix4(), e = new T3.Euler(), qn = new T3.Quaternion(); G.world.scale.y = E; let a = 0, b = 0;
  for (const [x, y, z, k, r] of G.spots || []) { m.compose(new T3.Vector3(x, z * E - .1, -y), qn.setFromEuler(e.set(0, r, 0)), new T3.Vector3(k, k, k)); if ((a + b) % 9 < 5 ? a < 260 : b >= 200) { G.tree.setMatrixAt(a, m); G.trunk.setMatrixAt(a, m); a++; } else if (b < 200) G.rock.setMatrixAt(b++, m); }
  G.tree.count = G.trunk.count = a; G.rock.count = b; for (const o of [G.tree, G.trunk, G.rock]) o.instanceMatrix.needsUpdate = true;
  for (const c of [...G.signs.children]) { c.material.map.dispose(); c.material.dispose(); G.signs.remove(c); }
  const st = R.L > 1500 ? 500 : R.L > 700 ? 100 : 50, sz = G.box.span * .085;
  for (let v = 0; v < R.L - st * .4; v += st) { const c = document.createElement('canvas'); c.width = 192; c.height = 64; const g = c.getContext('2d'); g.fillStyle = v ? '#fffdf8' : '#d13a12'; g.beginPath(); g.roundRect ? g.roundRect(6, 6, 180, 52, 12) : g.rect(6, 6, 180, 52); g.fill(); g.fillStyle = v ? '#231c14' : '#fff'; g.font = '800 34px "Gothic A1","Malgun Gothic",sans-serif'; g.textAlign = 'center'; g.fillText(v ? v + ' m' : '출발', 96, 44); const p = new T3.Sprite(new T3.SpriteMaterial({ map: new T3.CanvasTexture(c), depthTest: false, fog: false })); p.scale.set(sz, sz / 3, 1); p.position.set(val(R, 'x', v), val(R, 'z', v) * E + sz * .45 + 1, -val(R, 'y', v)); G.signs.add(p); }
  G.dirty();
}
function fit() { if (!G) return; const b = G.box; Object.assign(G.o, { tx: b.cx, tz: -b.cy, ty: G.zmid * +$('ex').value, dist: b.span * 1.3 + 15 }); G.dirty(); }

// 주행 기록 l 의 시각 tm 에서의 위치. i: 그때의 제어 주기 번호
function at(l, tm) { const k = clamp(tm, 0, l.t.at(-1)); let i = 0, j = l.t.length - 1; while (j - i > 1) { const m = (i + j) >> 1; l.t[m] <= k ? i = m : j = m; } const u = clamp((k - l.t[i]) / Math.max(l.t[j] - l.t[i], 1e-6), 0, 1), L = a => a[i] + (a[j] - a[i]) * u; let sb = l.s[j]; if (sb < l.s[i] - R.L / 2) sb += R.L; return { s: mod(l.s[i] + (sb - l.s[i]) * u, R.L), ey: L(l.ey), ep: L(l.epsi), v: L(l.vx), i: u > .999 ? j : i }; }
function dir(s) { const f = mod(s, R.L) / R.ds, i = Math.floor(f) % R.n, j = (i + 1) % R.n; return R.psi[i] + Math.atan2(Math.sin(R.psi[j] - R.psi[i]), Math.cos(R.psi[j] - R.psi[i])) * (f - Math.floor(f)); }
function seat(car, s, ey, ep, E) {   // 차를 도로 면에 맞춰 놓는다
  const g = val(R, 'grade', s), hw = val(R, 'hw', s), tb = -Math.tan(val(R, 'bank', s)), ps = dir(s), h = ps + ep;
  const p = new T3.Vector3(val(R, 'x', s) - ey * Math.sin(ps), (val(R, 'z', s) + clamp(ey, -hw, hw) * tb + .06) * E, -(val(R, 'y', s) + ey * Math.cos(ps)));
  const fw = new T3.Vector3(Math.cos(h), E * (g * Math.cos(ep) + tb * Math.sin(ep)), -Math.sin(h)).normalize(), lf = new T3.Vector3(-Math.sin(h), E * (-g * Math.sin(ep) + tb * Math.cos(ep)), -Math.cos(h)), un = new T3.Vector3().crossVectors(lf, fw).multiplyScalar(-1).normalize(), rt = new T3.Vector3().crossVectors(fw, un);
  car.position.copy(p); car.setRotationFromMatrix(new T3.Matrix4().makeBasis(fw, un, rt)); return { p, fw, un, h };
}
// 도로 위에 (s, ey) 를 잇는 띠. dots 가 있으면 마디마다 마름모를 찍는다
// box 가 있으면 끝점에 차 크기(6 x 3.2 m) 테두리를 그린다: 예측 구간 끝에 차가 있을 자리
function band(mesh, S, Y, w, lift, dots, box, ep) {
  mesh.geometry.dispose(); const n = S.length; mesh.visible = n > 1; if (n < 2) return; const V = [], F = [], pt = (s, e) => { const p = dir(s), hw = val(R, 'hw', s); return [val(R, 'x', s) - e * Math.sin(p), val(R, 'z', s) - clamp(e, -hw, hw) * Math.tan(val(R, 'bank', s)) + lift, -(val(R, 'y', s) + e * Math.cos(p))]; }, P = S.map((s, i) => pt(s, Y[i]));
  for (let i = 0; i < n; i++) { const a = P[Math.max(0, i - 1)], b = P[Math.min(n - 1, i + 1)], l = Math.hypot(b[0] - a[0], b[2] - a[2]) || 1, dx = (b[0] - a[0]) / l * w / 2, dz = (b[2] - a[2]) / l * w / 2; V.push(P[i][0] - dz, P[i][1], P[i][2] + dx, P[i][0] + dz, P[i][1], P[i][2] - dx); if (i) { const q = i * 2; F.push(q - 2, q - 1, q, q, q - 1, q + 1); } }
  if (dots) for (let i = 1; i < n; i++) { const r = i === n - 1 ? dots * 1.6 : dots, q = V.length / 3, [x, y, z] = P[i]; V.push(x - r, y + .03, z, x, y + .03, z - r, x + r, y + .03, z, x, y + .03, z + r); F.push(q, q + 1, q + 2, q, q + 2, q + 3); }
  if (box) { const e = S[n - 1], [x, y, z] = P[n - 1], h = dir(e) + (ep || 0), c = Math.cos(h), d = Math.sin(h), g = val(R, 'grade', e), tb = -Math.tan(val(R, 'bank', e)), ce = Math.cos(ep || 0), de = Math.sin(ep || 0), q = V.length / 3;
    const ring = (a, b) => [[a, b], [a, -b], [-a, -b], [-a, b]].map(([u, v]) => { u *= box; v *= box; return [x + u * c - v * d, y + u * (g * ce + tb * de) + v * (tb * ce - g * de) + .05, z - u * d - v * c]; });
    ring(3, 1.6).concat(ring(2.8, 1.4)).forEach(p => V.push(...p)); for (let i = 0; i < 4; i++) { const j = (i + 1) % 4; F.push(q + i, q + j, q + 4 + i, q + 4 + i, q + j, q + 4 + j); } }
  const g = new T3.BufferGeometry(); g.setAttribute('position', new T3.Float32BufferAttribute(V, 3)); g.setIndex(F); mesh.geometry = g;
}
                       // 마지막으로 그린 것 (같으면 다시 그리지 않는다)
function lines(lg, k, gl, gk) {
  const on = $('hz').checked, big = cam ? 1 : Math.max(1, G.box.span / 200), key = (n, v, f) => { const q = v.join(); if (LN[n] !== q) { LN[n] = q; f(); } }, id = l => l ? logs.indexOf(l) : -1;
  const pred = (l, i) => { const h = l?.horizon, m = h && Math.min(h.s.length - 1, Math.floor(i / (h.every || 1))); return h && on ? [h.s[m], h.ey[m], h.ep_end?.[m]] : [[], []]; };
  key('plan', [G.ver, id(lg), on, big], () => { const p = on && lg?.plan; band(G.lPlan, p ? [...p.s, p.s[0]] : [], p ? [...p.ey, p.ey[0]] : [], .16 * big, .1); });
  key('hz', [G.ver, id(lg), k, on, big], () => { const [a, b, e] = pred(lg, k); band(G.lHz, a, b, .34 * big, .2, .26 * big, big, e); }); key('hz2', [G.ver, id(gl), gk, on, big], () => { const [a, b, e] = pred(gl, gk); band(G.lHz2, a, b, .34 * big, .17, .26 * big, big, e); });
  const past = (l, i) => l && on ? [l.log.s.slice(0, i + 1), l.log.ey.slice(0, i + 1)] : [[], []];
  key('past', [G.ver, id(lg), k, on, big], () => band(G.lPast, ...past(lg, k), .2 * big, .13)); key('past2', [G.ver, id(gl), gk, on, big], () => band(G.lPast2, ...past(gl, gk), .2 * big, .12));
}
function pose() {               // 차와 카메라
  let ey = 0, ep = 0, v = +$('v').value, k = 0; const lg = curLog(), gl = ghostLog(); if (lg) ({ s, ey, ep, v, i: k } = at(lg.log, t)); const gs = gl && at(gl.log, t);
  const g = val(R, 'grade', s), bk = val(R, 'bank', s), kp = val(R, 'kappa', s), u = thrust(Math.max(v, .1), kp, g), hw = val(R, 'hw', s);
  if (G) { const E = +$('ex').value, { p, fw, un, h } = seat(G.car, s, ey, ep, E); G.car.visible = cam !== 2; G.ghost.visible = !!gs; if (gs) seat(G.ghost, gs.s, gs.ey, gs.ep, E);
    lines(lg, k, gl, gs?.i);
    const big = cam ? 1 : Math.max(1, G.box.span / 260); G.car.scale.setScalar(big); G.ghost.scale.setScalar(big);
    const q = doc.pts?.[sel]; G.pin.visible = !cam && !!q; if (q) { G.pin.position.set(q.x, q.z * E + 1, -q.y); G.pin.scale.setScalar(G.box.span / 110); }
    G.signs.visible = !cam && !drag; const c = G.cm;
    if (cam === 0) { const o = G.o, cp = Math.cos(o.pit) * o.dist; c.position.set(o.tx + Math.sin(o.yaw) * cp, o.ty + Math.sin(o.pit) * o.dist, o.tz + Math.cos(o.yaw) * cp); c.up.set(0, 1, 0); c.lookAt(o.tx, o.ty, o.tz); c.fov = 45; }
    else if (cam === 1) { const d = new T3.Vector3(Math.cos(h), 0, -Math.sin(h)); c.position.copy(p).addScaledVector(d, -13).add(new T3.Vector3(0, 6 + Math.max(0, -fw.y * 9), 0)); c.up.set(0, 1, 0); c.lookAt(p.clone().addScaledVector(fw, 7).add(new T3.Vector3(0, 1, 0))); c.fov = 58; }
    else if (cam === 3) { const d = new T3.Vector3(Math.cos(h), 0, -Math.sin(h)), m = p.clone().addScaledVector(d, 4); c.position.copy(m).add(new T3.Vector3(0, 21, 0)); c.up.copy(d); c.lookAt(m); c.fov = 50; }
    else { c.position.copy(p).addScaledVector(un, 2.5).addScaledVector(fw, .6); c.up.copy(un); c.lookAt(p.clone().addScaledVector(un, 2.1).addScaledVector(fw, 12)); c.fov = 70; }
    const D = cam ? 0 : G.o.dist; G.sc.fog.near = D + G.box.span * .55; G.sc.fog.far = D + G.box.span * 1.6 + 250; c.far = G.sc.fog.far + 200; c.near = cam ? .3 : Math.max(.5, D / 300); c.updateProjectionMatrix(); G.rn.render(G.sc, c); }
  const cell = (n, x, b) => `<div${b ? ' class="bad"' : ''}>${n}<b>${x}</b></div>`;
  $('read').innerHTML = (+$('ex').value !== 1 ? cell('높이 과장', $('ex').value + '배') : '') + cell('위치', s.toFixed(0) + ' m') + cell('속도', v.toFixed(1) + ' m/s') + cell('경사', (g * 100).toFixed(1) + ' %') + cell('뱅크', (bk * 180 / Math.PI).toFixed(1) + '°') + cell('곡선 반지름', Math.abs(kp) < .003 ? '직선' : (1 / Math.abs(kp)).toFixed(0) + ' m') + cell('추진력', (u * 100).toFixed(0) + ' %', u > 1) + (gs ? cell('빨간 차보다', (d => (d < 0 ? '뒤 ' : '앞 ') + Math.abs(d).toFixed(0) + ' m')(mod(s - gs.s + R.L / 2, R.L) - R.L / 2)) : '') + (lg ? cell('중심에서', ey.toFixed(1) + ' m', Math.abs(ey) + 1.6 > hw) : '');
  for (const l of document.querySelectorAll('.now')) { const w = l.ownerSVGElement.clientWidth; const X = PL + s / R.L * (w - PL - 8); l.setAttribute('x1', X); l.setAttribute('x2', X); }
  const m = $('mapcar'); if (m && MV) { const e = MV(val(R, 'x', s) - ey * Math.sin(val2psi(s)), val(R, 'y', s) + ey * Math.cos(val2psi(s))); m.setAttribute('cx', e[0]); m.setAttribute('cy', e[1]); }
}
const val2psi = v => R.psi[Math.floor(mod(v, R.L) / R.ds) % R.n];

// ---- 그래프
const PL = 46; let MV = null, MI = null;
const nice = v => { const p = 10 ** Math.floor(Math.log10(v)), m = v / p; return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p; };
let axis = {};
function strip(id, f, unit, o = {}) {
  const el = $(id), w = el.clientWidth, h = el.getAttribute('height') * 1, n = R.n, q = Math.max(1, Math.round(n / 500)), v = []; for (let i = 0; i < n; i += q) v.push([i * R.ds, f(i)]); v.push([R.L, f(0)]);
  let a = Math.min(o.lo ?? 1e9, ...v.map(p => p[1])), b = Math.max(o.hi ?? -1e9, ...v.map(p => p[1])); if (b - a < (o.min || 1)) { const c = (a + b) / 2; a = c - (o.min || 1) / 2; b = c + (o.min || 1) / 2; } const pd = (b - a) * .14; if (o.lo !== 0) a -= pd; b += pd;
  if (drag?.strip === id && axis[id]) [a, b] = axis[id]; axis[id] = [a, b];
  const X = s => PL + s / R.L * (w - PL - 8), top = 6, bot = h - 20, Y = y => bot - (y - a) / (b - a) * (bot - top), st = nice((b - a) / 3); let out = '';
  for (let y = Math.ceil(a / st) * st; y <= b; y += st) out += `<line x1="${PL}" x2="${w - 8}" y1="${Y(y)}" y2="${Y(y)}" stroke="var(--line)"/><text x="${PL - 6}" y="${Y(y) + 4}" text-anchor="end">${+y.toFixed(2)}${unit}</text>`;
  const xs = nice(R.L / (w < 500 ? 4 : 8)); for (let x = 0; x < R.L - xs * .3; x += xs) out += `<text x="${X(x)}" y="${h - 4}" text-anchor="middle">${x} m</text>`;
  const line = v.map(p => X(p[0]).toFixed(1) + ',' + Y(p[1]).toFixed(1)).join(' '), base = Y(clamp(0, a, b));
  out += `<polygon points="${X(0)},${o.fillTo === 'floor' ? bot : base} ${line} ${X(R.L)},${o.fillTo === 'floor' ? bot : base}" fill="${o.c}" opacity=".18"/><polyline points="${line}" fill="none" stroke="${o.c}" stroke-width="2"/>`;
  if (o.limit) out += `<line x1="${PL}" x2="${w - 8}" y1="${Y(o.limit)}" y2="${Y(o.limit)}" stroke="var(--hot)" stroke-width="2" stroke-dasharray="6 4"/>`;
  out += `<line class="now" y1="${top}" y2="${bot}" stroke="var(--ink)" stroke-width="1.5"/>`;
  if (o.key) (doc.pts || ghost()).forEach((p, i) => { const x = X(doc.pts ? R.sk[i] : i * R.L / ghost().length), y = Y(clamp(p[o.key], a, b)); out += `<circle class="dot${i === sel && doc.pts ? ' on' : ''}" cx="${x}" cy="${y}" r="5.5"/><circle class="hit" data-i="${i}" cx="${x}" cy="${y}" r="14"/>`; });
  el.innerHTML = out; el._y = py => a + (bot - py) / (bot - top) * (b - a); el._x = px => clamp((px - PL) / (w - PL - 8), 0, .9999) * R.L;
}
let gh = null; const ghost = () => gh || (gh = toPoints(R, R.L > 1200 ? 40 : 24));
function charts() {
  strip('pz', i => R.z[i], '', { c: 'var(--clay)', key: 'z', min: 2, fillTo: 'floor' }); strip('pb', i => R.bank[i] * 180 / Math.PI, '°', { c: 'var(--water)', key: 'bank', min: 6 });
  const v = +$('v').value; strip('pu', i => thrust(v, R.kappa[i], R.grade[i]) * 100, '%', { c: 'var(--clay)', lo: 0, hi: 110, limit: 100 });
}
let box = null;
function plan() {
  const el = $('map'), w = el.clientWidth, h = el.clientHeight; if (!drag || !box) { const a = Math.min(...R.x), b = Math.max(...R.x), c = Math.min(...R.y), d = Math.max(...R.y); box = [(a + b) / 2, (c + d) / 2, Math.min((w - 50) / (b - a), (h - 50) / (d - c))]; }
  const [cx, cy, k] = box; MV = (x, y) => [w / 2 + (x - cx) * k, h / 2 - (y - cy) * k]; MI = (x, y) => [cx + (x - w / 2) / k, cy - (y - h / 2) / k];
  const q = Math.max(1, Math.round(R.n / 400)), A = [], B = []; for (let i = 0; i < R.n; i += q) { const e = Math.max(R.hw[i], 2 / k); A.push(MV(R.x[i] - e * Math.sin(R.psi[i]), R.y[i] + e * Math.cos(R.psi[i]))); B.push(MV(R.x[i] + e * Math.sin(R.psi[i]), R.y[i] - e * Math.cos(R.psi[i]))); }
  const P = a => 'M' + a.map(p => p.map(v => v.toFixed(1)).join(' ')).join('L') + 'Z', a0 = MV(R.x[0], R.y[0]), ps = R.psi[0], st = nice(120 / k / 1.6), bar = st * k;
  let o = `<path d="${P(A)}${P(B)}" fill="var(--clay)" fill-opacity=".45" fill-rule="evenodd" stroke="var(--clay)"/><path d="M0 -6L13 0L0 6Z" fill="var(--hot)" transform="translate(${a0}) rotate(${-ps * 180 / Math.PI}) translate(9 0)"/><path d="M12 ${h - 12}h${bar}" stroke="var(--ink)" stroke-width="2"/><text x="${18 + bar}" y="${h - 8}">${st} m</text>`;
  if (!drawMode) (doc.pts || ghost()).forEach((p, i) => { const e = MV(p.x, p.y); o += `<circle class="dot${i === sel && doc.pts ? ' on' : ''}" cx="${e[0]}" cy="${e[1]}" r="6"/><circle class="hit" data-i="${i}" cx="${e[0]}" cy="${e[1]}" r="15"/>`; });
  el.innerHTML = o + `<circle id="mapcar" r="5" fill="var(--ink)" stroke="var(--bg)" stroke-width="2"/><polyline id="pen" fill="none" stroke="var(--hot)" stroke-width="3"/>`;
}
function fields() {
  const p = (doc.pts || ghost())[sel] || (doc.pts || ghost())[sel = 0]; for (const [i, k] of [['iz', 'z'], ['ib', 'bank'], ['iw', 'w']]) if (document.activeElement !== $(i)) $(i).value = q2(p[k]); $('ii').value = sel + 1; $('ii').max = (doc.pts || ghost()).length;
  $('undo').disabled = !undo.length; $('redo').disabled = !redo.length; $('okz').textContent = '×' + $('kz').value; $('okb').textContent = '×' + $('kb').value; $('okw').textContent = '×' + $('kw').value; $('oex').textContent = $('ex').value + '배'; $('ov').textContent = $('v').value + ' m/s';
  $('chk').innerHTML = checks(R, +$('v').value).map(([ok, m]) => `<li class="${ok ? '' : 'no'}"><b>${ok ? '✓ 괜찮음' : '! 주의'}</b><span>${m}</span></li>`).join('');
  const P = doc.pts || ghost(); $('tab').innerHTML = '<tr><th>점</th><th>거리 m</th><th>높이 m</th><th>뱅크 °</th><th>폭 m</th></tr>' + P.map((p, i) => `<tr><td>${i + 1}</td><td>${(doc.pts ? R.sk[i] : i * R.L / P.length).toFixed(0)}</td><td>${p.z.toFixed(1)}</td><td>${p.bank.toFixed(1)}</td><td>${p.w.toFixed(1)}</td></tr>`).join('');
  const nm = safe(); $('cmd').innerHTML = [['한 바퀴 달리기. zip을 maps 폴더에 풀고 달립니다 (약 20초)', `python drive_road.py ~/Downloads/${nm}.zip`], ['학습 5번 (2~3분)', `python learn_road.py maps/${nm}`], ['학습 5번, 계획은 베이지안 최적화로 고르기 (10~20분). --bo를 붙여야 합니다', `python learn_road.py maps/${nm} --bo`]].map(([what, c]) => `<li>${what}<div><code>${c}</code><button type="button">복사</button></div></li>`).join(''); { const typed = $('name').value.trim(), c = clean(typed); $('rename').hidden = typed === nm; $('rename').textContent = RESERVED.has(c) ? `'${c}'은 기본 맵의 이름이라 ${nm}(으)로 저장합니다.` : `맵 이름에는 영문, 숫자, _ , - 만 쓸 수 있어 ${nm}(으)로 저장합니다.`; } key();
}
function key() { const m = $('col').value, k = $('key'); k.hidden = m === 'dirt'; const G1 = (a, b) => `linear-gradient(90deg,${a.map(css).join(',')})`; const D = { grade: ['내리막 15 %', G1([BLUE, GREY, RED]), '오르막 15 %'], bank: ['오른쪽 낮음 8°', G1([BLUE, GREY, RED]), '왼쪽 낮음 8°'], use: ['0 %', `linear-gradient(90deg,${css(PALE)},${css(DEEP)} 85%,${css(RED)} 85%)`, '100 % 넘으면 빨강'] }[m]; if (D) k.innerHTML = `<span>${D[0]}</span><i style="background:${D[1]}"></i><span>${D[2]}</span>`; }
const RESERVED = new Set([...ROADS.map(r => r.id), 'tracked_course']), clean = v => v.replace(/[^A-Za-z0-9_-]/g, '_').replace(/^_+$/, '') || 'my_road';
$('cmd').onclick = e => {                                      // 복사 단추: 안 되는 환경이면 명령을 선택해 둔다 (Ctrl+C)
  const b = e.target.closest('button'); if (!b) return;
  const code = b.previousElementSibling, done = () => { b.textContent = '복사됨'; setTimeout(() => { b.textContent = '복사'; }, 1500); };
  const pick = () => { const r = document.createRange(); r.selectNodeContents(code); const sel = getSelection(); sel.removeAllRanges(); sel.addRange(r); try { if (document.execCommand('copy')) done(); } catch (_) { /* 선택만 해 둔다 */ } };
  (navigator.clipboard ? navigator.clipboard.writeText(code.textContent) : Promise.reject()).then(done, pick);
};
const safe = () => { const n = clean($('name').value); return RESERVED.has(n) ? 'my_' + n : n; };   // 기본 맵은 덮어쓰지 않게 이름을 바꾼다
function compute() { gh = null; R = doc.pts ? fromPoints(doc.pts) : fromDense(doc.dense || preset(doc.base)); }
function refresh(o = {}) { compute(); build3d(o.fast); if (!o.fast) logList(); charts(); plan(); fields(); if (o.fit) fit(); pose(); if (!o.fast) keep(); }

// ---- 주행 기록
function curLog() { return logs[+$('mode').value - 1] || null; }
function ghostLog() { const l = logs[+$('gh').value - 1]; return l && curLog() && l !== curLog() ? l : null; }
const nameOf = l => l.label || (l.model === 'real' ? '흙을 정확히 알 때' : '흙을 잘못 알 때'), done = l => l.metrics.status === 'completed';
const isFinal = l => /^최종/.test(l.label || '');          // learn_road.py 가 가장 빨랐던 바퀴를 끝에 한 번 더 실은 것
function logList() {
  const was = $('mode').value, wg = $('gh').value, all = [...(!doc.pts && !doc.dense ? preset(doc.base).logs : []), ...(extra.logs || [])].filter(l => Math.abs(l.length - R.L) < R.L * .005), same = all.length === logs.length && all.every((l, i) => l === logs[i]); logs = all;
  $('mode').replaceChildren(new Option('일정한 속도로 가운데를 달리기', 0), ...logs.map((l, i) => new Option('시뮬레이션: ' + nameOf(l), i + 1))); $('gh').replaceChildren(new Option('비교할 차 없음', 0), ...logs.map((l, i) => new Option('함께 달릴 빨간 차: ' + nameOf(l), i + 1)));
  $('mode').value = same && was ? was : '0'; $('gh').value = same && wg ? wg : '0'; $('gh').hidden = logs.length < 2; logNote();
}
function logNote() {
  const l = curLog(), m = l?.metrics, f = (v, d = 1) => Number.isFinite(v) ? v.toFixed(d) : '-'; $('hzkey').hidden = !l?.horizon; $('hzbox').hidden = !l;
  $('lognote').textContent = !l ? '' : (done(l) ? `한 바퀴 ${f(m.lap_time)}초 완주, 계획에서 최대 ${f(m.dev_max)} m 벗어남.` : `도로를 벗어나 ${f(l.log.t.at(-1), 0)}초에 중단. 계획에서 최대 ${f(m.dev_max)} m 벗어남.`) + ' 궤도차량 MPC를 실제로 돌린 기록입니다.' + (l.horizon ? '' : ' 이 기록에는 예측 구간이 없습니다.');
  const V = extra.values, on = logs.some(x => x.label) && V; $('learn').hidden = !on; if (!on) return; const N = logs.filter(x => x.label && !isFinal(x)), best = Number.isInteger(extra.best) && N[extra.best] ? extra.best : -1; converge(N, best, logs.some(isFinal) || best === N.length - 1); const row = (t, c) => { const r = document.createElement('tr'); for (const x of c) { const e = document.createElement(t); e.textContent = x; r.append(e); } return r; };
  $('laps').replaceChildren(row('th', ['바퀴', '한 바퀴', '계획 이탈', '가장자리 여유']), ...N.map((x, i) => row('td', [x.label + (i === best ? ' ★' : ''), done(x) ? f(x.metrics.lap_time) + '초' : '이탈', f(x.metrics.dev_max) + ' m', f(x.metrics.edge_margin_min, 2) + ' m'])));
  $('vals').replaceChildren(row('th', ['모델', '최대 추진력', '옆 저항', '궤도 마모']), ...V.map(x => row('td', [x.name, f(x.F_max) + ' kN', f(x.mu_t, 2), f(100 * x.wear) + ' %'])));
}
const okLog = j => j?.kind === 'vsim_road_drive' && ['t', 's', 'ey', 'epsi', 'vx'].every(k => Array.isArray(j.log?.[k]) && j.log[k].length > 1 && j.log[k].every(Number.isFinite));
// ---- 수렴 그림
const nE = (n, a, x) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); if (x != null) e.textContent = x; return e; };
function niceTicks(a, b, n = 4) { const r = (b - a) / n, m = 10 ** Math.floor(Math.log10(r)), q = [1, 2, 5, 10].map(k => k * m).find(k => k >= r), o = []; for (let v = Math.ceil(a / q) * q; v <= b + 1e-9; v += q) o.push(+v.toFixed(6)); return o; }
function frame(box, title, H, xs, lo, hi, xl) {    // 축과 눈금을 그리고 좌표 함수를 돌려준다
  const W = Math.max(260, box.clientWidth || 340), g = nE('svg', { viewBox: `0 0 ${W} ${H}`, height: H, role: 'img', 'aria-label': title }), h = document.createElement('h3'), tip = document.createElement('div'); h.textContent = title; tip.className = 'tip'; tip.hidden = true;
  const X = v => 40 + (v - xs[0]) / Math.max(xs[1] - xs[0], 1e-9) * (W - 54), Y = v => H - 38 - (v - lo) / (hi - lo) * (H - 52);
  for (const v of niceTicks(lo, hi)) g.append(nE('line', { x1: 40, x2: W - 14, y1: Y(v), y2: Y(v), stroke: 'var(--line)' }), nE('text', { x: 34, y: Y(v) + 4, 'text-anchor': 'end' }, v));
  g.append(nE('text', { x: W - 14, y: H - 4, 'text-anchor': 'end' }, xl)); box.replaceChildren(h, g, tip);
  const hover = (pts, txt) => { g.onpointermove = e => { const r = g.getBoundingClientRect(), x = (e.clientX - r.left) * W / r.width; let b = pts[0]; for (const p of pts) if (Math.abs(X(p.x) - x) < Math.abs(X(b.x) - x)) b = p; tip.textContent = txt(b); tip.hidden = false; tip.style.left = Math.min(Math.max(0, X(b.x) + 10), Math.max(0, W - tip.offsetWidth - 4)) + 'px'; tip.style.top = h.offsetHeight + 6 + 'px'; }; g.onpointerleave = () => tip.hidden = true; };
  return { g, X, Y, W, hover };
}
let boSel = -1;
function converge(L, top = -1, kept = false) {
  const lt = L.map((x, i) => ({ x: i, l: x, y: done(x) ? x.metrics.lap_time : null })), ok = lt.filter(p => p.y != null).map(p => p.y); $('cvl').hidden = !ok.length;
  if (ok.length) {
    const a = Math.min(...ok), b = Math.max(...ok), pad = Math.max(1, (b - a) * .18), f = frame($('cvl'), '학습할수록 한 바퀴 시간 [초]', 170, [-.3, L.length - .7], a - pad, b + pad, '학습 횟수');
    let d = '', pen = false; for (const p of lt) { if (p.y == null) { pen = false; continue; } d += `${pen ? 'L' : 'M'}${f.X(p.x)} ${f.Y(p.y)}`; pen = true; } f.g.append(nE('path', { d, fill: 'none', stroke: 'var(--clay)', 'stroke-width': 2 }));
    for (const p of lt) { f.g.append(nE('text', { x: f.X(p.x), y: 150, 'text-anchor': 'middle' }, p.x ? p.x : '전')); if (p.y == null) f.g.append(nE('text', { x: f.X(p.x), y: 26, 'text-anchor': 'middle', style: 'fill:var(--hot);font-weight:600' }, '✕ 이탈')); else f.g.append(...(p.x === top ? [nE('circle', { cx: f.X(p.x), cy: f.Y(p.y), r: 9, fill: 'none', stroke: 'var(--ink)', 'stroke-width': 1.5 })] : []), nE('circle', { cx: f.X(p.x), cy: f.Y(p.y), r: 4.5, fill: 'var(--clay)', stroke: 'var(--bg)', 'stroke-width': 2 }), nE('text', { x: f.X(p.x), y: f.Y(p.y) - (p.x === top ? 13 : 9), 'text-anchor': 'middle', style: 'fill:var(--ink)' }, p.y.toFixed(1))); }
    f.hover(lt, p => `${p.l.label}${p.x === top ? ' ★ 가장 빠름' : ''}\n${p.y == null ? '도로 이탈' : p.y.toFixed(2) + '초'}\n계획 이탈 최대 ${p.l.metrics.dev_max.toFixed(2)} m`);
    if (top >= 0) { const k = document.createElement('div'); k.className = 'keys'; k.textContent = `★ 동그라미: 도로 안에서 완주한 바퀴 가운데 가장 빠른 바퀴(${L[top].label}).${kept ? ' 이 계획을 최종으로 남기고, 초록 차가 이 바퀴를 달립니다.' : ''}`; $('cvl').append(k); }
  }
  const B = L.map((x, i) => ({ i, x, b: x.bo })).filter(q => q.b?.y?.length); $('bobox').hidden = !B.length; if (!B.length) return;
  if (!B.some(q => q.i === boSel)) boSel = B.at(-1).i;
  $('bok').replaceChildren(...B.map(q => { const e = document.createElement('button'); e.textContent = `학습 ${q.i}`; e.setAttribute('aria-pressed', q.i === boSel); e.onclick = () => { boSel = q.i; converge(L, top, kept); }; return e; }));
  const best = y => { let m = 1 / 0; return y.map(v => m = Math.min(m, v)); }, q = B.find(q => q.i === boSel), y = q.b.y, bh = best(y), n0 = q.b.n_init, real = done(q.x) ? q.x.metrics.lap_time : null;
  const lo = Math.min(...B.map(q => q.b.best), ...(real ? [real] : [])), hi = Math.min(Math.max(...y), lo * 1.3), pd = (hi - lo) * .06, f = frame($('cvb'), `학습 ${q.i}번 후: 가상 주행 점수 [초], 낮을수록 좋음`, 230, [1, y.length], lo - pd, hi + pd, '가상 주행 번호'), cl = v => Math.min(v, hi);
  f.g.append(nE('rect', { x: f.X(1), y: 14, width: f.X(n0 + .5) - f.X(1), height: 178, fill: 'var(--soft)' })); f.g.insertBefore(f.g.lastChild, f.g.firstChild);
  f.g.append(nE('text', { x: f.X(1) + 4, y: 206, }, '1'), nE('text', { x: f.X(n0), y: 206, 'text-anchor': 'middle' }, n0), nE('text', { x: f.X(y.length), y: 206, 'text-anchor': 'end' }, y.length));
  y.forEach((v, i) => f.g.append(v > hi ? nE('path', { d: `M${f.X(i + 1)} ${f.Y(hi) - 5}l4 7h-8z`, fill: 'none', stroke: 'var(--mut)' }) : nE('circle', { cx: f.X(i + 1), cy: f.Y(v), r: 3.2, fill: 'var(--mut)', 'fill-opacity': .65 })));
  f.g.append(nE('path', { d: bh.map((v, i) => i ? `H${f.X(i + 1)}V${f.Y(cl(v))}` : `M${f.X(1)} ${f.Y(cl(v))}`).join(''), fill: 'none', stroke: 'var(--clay)', 'stroke-width': 2.5 }));
  if (real) f.g.append(nE('line', { x1: f.X(1), x2: f.X(y.length), y1: f.Y(real), y2: f.Y(real), stroke: 'var(--water)', 'stroke-width': 2, 'stroke-dasharray': '6 4' }));
  f.hover(y.map((v, i) => ({ x: i + 1, v, i })), p => `${p.x}번째 ${p.i < n0 ? '(고르게 뿌림)' : '(최적화)'}\n점수 ${p.v.toFixed(2)}${q.b.done?.[p.i] === false ? ', 도로 이탈' : ''}\n지금까지 최고 ${bh[p.i].toFixed(2)}`);
  const k = document.createElement('div'); k.className = 'keys'; for (const [c, w] of [['width:18px;height:3px;background:var(--clay)', '지금까지 가장 좋은 점수'], ['width:8px;height:8px;border-radius:50%;background:var(--mut)', '후보 하나 (세모는 그림 위쪽 밖)'], ['width:18px;height:0;border-top:2px dashed var(--water)', '고른 계획의 실제 한 바퀴'], ['width:14px;height:10px;background:var(--soft);outline:1px solid var(--line)', '처음 고르게 뿌린 구간']]) { const s = document.createElement('span'), i = document.createElement('i'); i.style.cssText = c; s.append(i, w); k.append(s); } $('cvb').append(k);
  const tail = Math.ceil(y.length * .25), late = bh[y.length - 1 - tail] - bh.at(-1);
  $('bonote').textContent = `최소 시간 계획의 점수 ${q.b.first.toFixed(1)}에서 ${q.b.best.toFixed(1)}로, 가장 좋은 후보는 ${q.b.best_at}번째에 나왔습니다. 마지막 ${tail}번에서 ${late.toFixed(2)}초 더 줄어 ${late < .005 * q.b.best ? '거의 멈췄습니다' : '아직 줄어드는 중입니다. 횟수를 늘리면 더 좋아질 수 있습니다'}. 점수는 바퀴 시간에 가장자리와 이탈 벌점을 더한 값입니다.`;
}
function takeRun(j) {                // 주행 json 하나 또는 학습 json 을 재생한다
  const L = j.kind === 'vsim_road_learn' ? j.laps : [j]; if (!L?.length || !L.every(okLog)) return false;
  extra.logs = L; extra.values = j.values || null; extra.best = j.kind === 'vsim_road_learn' ? j.best : null; logList(); const i = logs.indexOf(L.at(-1)); if (i < 0) { say(`이 주행은 길이 ${(+j.length).toFixed(0)} m인 다른 도로의 기록입니다. 그 도로를 먼저 불러와 주세요.`); return true; }
  $('mode').value = i + 1; if (L.length > 1) $('gh').value = logs.indexOf(L[0]) + 1; logNote(); t = 0; setCam(1); setPlay(true); say(L.length < 2 ? '주행 기록을 재생합니다.' : isFinal(L.at(-1)) ? `초록 차는 가장 빨랐던 바퀴(${L[j.best]?.label || '학습 후'}), 빨간 차는 학습 전입니다.` : '초록 차는 학습 후, 빨간 차는 학습 전입니다.'); return true;
}

// ---- 조작
function begin() { push(); editable(); }
const loc = (el, e) => { const r = el.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
let raf = 0; const live = () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; if (drag) refresh({ fast: true }); }); };
function release() { if (!drag) return; const moved = drag.moved; drag = null; if (moved) refresh(); else { charts(); plan(); fields(); pose(); } }
for (const [id, k] of [['pz', 'z'], ['pb', 'bank'], ['pu', null]]) { const el = $(id);
  el.addEventListener('pointerdown', e => { const i = e.target.dataset?.i; el.setPointerCapture(e.pointerId); if (i !== undefined && k) { sel = +i; drag = { strip: id, k, moved: false }; } else { drag = { strip: id, seek: 1 }; seek(el._x(loc(el, e)[0])); } });
  el.addEventListener('pointermove', e => { if (drag?.strip !== id) return; const p = loc(el, e); if (drag.seek) return seek(el._x(p[0])); if (!drag.moved) { begin(); drag.moved = true; } const v = el._y(p[1]); doc.pts[sel][k] = q2(k === 'bank' ? clamp(v, -20, 20) : v); live(); });
  el.addEventListener('pointerup', release); el.addEventListener('pointercancel', release); }
function seek(v) { const l = curLog(); if (l) { let b = 0, bd = 1e9; l.log.s.forEach((x, i) => { const d = Math.abs(x - v); if (d < bd) bd = d, b = i; }); t = l.log.t[b]; } s = v; pose(); }
{ const el = $('map');
  el.addEventListener('pointerdown', e => { el.setPointerCapture(e.pointerId); const p = loc(el, e); if (drawMode) { stroke = [p]; return; } const i = e.target.dataset?.i; if (i !== undefined) { sel = +i; drag = { map: 1, moved: false }; } });
  el.addEventListener('pointermove', e => { const p = loc(el, e); if (stroke) { const l = stroke.at(-1); if (Math.hypot(p[0] - l[0], p[1] - l[1]) > 3) { stroke.push(p); $('pen').setAttribute('points', stroke.join(' ')); } return; } if (!drag?.map) return; if (!drag.moved) { begin(); drag.moved = true; } const q = MI(...p); doc.pts[sel].x = q2(q[0]); doc.pts[sel].y = q2(q[1]); live(); });
  const end = () => { if (stroke) { const k = stroke; stroke = null; finishStroke(k); } else release(); }; el.addEventListener('pointerup', end); el.addEventListener('pointercancel', () => { stroke = null; drawMode && $('pen').setAttribute('points', ''); release(); }); }
function finishStroke(p) {
  const D = [0]; p.forEach((a, i) => { const b = p[(i + 1) % p.length]; D.push(D[i] + Math.hypot(b[0] - a[0], b[1] - a[1])); }); const L = D.at(-1);
  if (L < 150) { $('pen').setAttribute('points', ''); return say('너무 짧습니다. 지도 안에서 한 바퀴를 크게 그려 주세요.'); }
  // 손떨림을 줄이려고 고르게 나눈 뒤 이웃과 평균낸다
  const m = 160; let q = [], j = 0; for (let i = 0; i < m; i++) { const v = i * L / m; while (D[j + 1] < v) j++; const u = (v - D[j]) / Math.max(D[j + 1] - D[j], 1e-6), a = p[j], b = p[(j + 1) % p.length]; q.push([a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u]); }
  for (let r = 0; r < 14; r++) q = q.map((a, i) => { const b = q[(i + m - 1) % m], c = q[(i + 1) % m]; return [(b[0] + 2 * a[0] + c[0]) / 4, (b[1] + 2 * a[1] + c[1]) / 4]; });
  const n = clamp(Math.round(L / 45), 10, 24), pts = Array.from({ length: n }, (_, i) => { const [x, y] = MI(...q[Math.round(i * m / n)]), s = i / n * TAU; return { x: q2(x), y: q2(y), z: q2(1.5 * Math.sin(2 * s)), bank: 0, w: 8 }; });
  push(); doc = { base: 'new', pts, dense: null }; sel = 0; s = 0; setDraw(false); roadList(); refresh({ fit: true }); say('새 길을 만들었습니다. 아래 높이 그래프에서 언덕을 만들어 보세요.');
}
function setDraw(v) { drawMode = v; $('draw').setAttribute('aria-pressed', v); $('map').classList.toggle('draw', v); if (R) plan(); if (v) say('지도에서 한 번에 한 바퀴를 그려 주세요.'); }
$('draw').onclick = () => setDraw(!drawMode);
$('add').onclick = () => { begin(); const n = doc.pts.length; if (n >= 60) return say('점은 60개까지입니다.'); const a = R.sk.length ? R.sk[sel] : sel * R.L / n, b = R.sk.length ? (sel + 1 < n ? R.sk[sel + 1] : R.L) : (sel + 1) * R.L / n, m = (a + b) / 2; doc.pts.splice(sel + 1, 0, { x: q2(val(R, 'x', m)), y: q2(val(R, 'y', m)), z: q2(val(R, 'z', m)), bank: q2(val(R, 'bank', m) * 180 / Math.PI), w: q2(2 * val(R, 'hw', m)) }); sel++; refresh(); };
$('del').onclick = () => { if ((doc.pts || ghost()).length <= 5) return say('점은 5개 이상 있어야 합니다.'); begin(); doc.pts.splice(sel, 1); sel = Math.min(sel, doc.pts.length - 1); refresh(); };
for (const [i, k, a, b] of [['iz', 'z', -500, 500], ['ib', 'bank', -20, 20], ['iw', 'w', 3, 20]]) $(i).onchange = e => { const v = parseFloat(e.target.value); if (!Number.isFinite(v)) return fields(); begin(); doc.pts[sel][k] = clamp(v, a, b); e.target.value = doc.pts[sel][k]; refresh(); };
$('ii').onchange = e => { sel = clamp(Math.round(+e.target.value) - 1 || 0, 0, (doc.pts || ghost()).length - 1); charts(); plan(); fields(); pose(); };
for (const [i, k] of [['kz', 'z'], ['kb', 'bank'], ['kw', 'w']]) { const el = $(i);
  el.oninput = () => { if (!k0) { begin(); k0 = doc.pts.map(p => p[k]); drag = { all: 1 }; } const m = +el.value, mean = k === 'z' ? k0.reduce((a, b) => a + b) / k0.length : 0; doc.pts.forEach((p, j) => p[k] = q2(k === 'z' ? mean + (k0[j] - mean) * m : k === 'w' ? clamp(k0[j] * m, 3, 20) : clamp(k0[j] * m, -20, 20))); live(); };
  el.onchange = () => { k0 = null; drag = null; el.value = 1; refresh(); }; }
$('undo').onclick = () => { if (!undo.length) return; redo.push(snap()); doc = JSON.parse(undo.pop()); roadList(); refresh(); say('되돌렸습니다.'); };
$('redo').onclick = () => { if (!redo.length) return; undo.push(snap()); doc = JSON.parse(redo.pop()); roadList(); refresh(); say('다시 적용했습니다.'); };
addEventListener('keydown', e => { if (/INPUT|SELECT/.test(e.target.tagName) && e.target.type !== 'range') return; if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); $(e.shiftKey ? 'redo' : 'undo').click(); } });
$('rnd').onclick = () => { push(); let p; for (let i = 0; i < 30; i++) { p = randomPoints(); if (checks(fromPoints(p), 2).slice(1).every(c => c[0])) break; } doc = { base: 'new', pts: p, dense: null }; sel = 0; s = t = 0; roadList(); refresh({ fit: true }); say('무작위 도로입니다. 마음에 들 때까지 눌러 보세요.'); };
function roadList() { $('road').innerHTML = ROADS.map(r => `<option value="${r.id}">${r.title}</option>`).join('') + (doc.pts || doc.dense ? '<option value="mine">내가 만든 도로</option>' : ''); $('road').value = doc.pts || doc.dense ? 'mine' : doc.base; $('note').textContent = doc.pts || doc.dense ? BOOT && !doc.pts ? '시뮬레이터가 달린 도로입니다.' : '직접 고친 도로입니다. 이 브라우저에 자동으로 저장됩니다.' : preset(doc.base).note; }
$('road').onchange = e => { if (e.target.value === 'mine') return; push(); doc = { base: e.target.value, pts: null, dense: null }; sel = 0; s = t = 0; say(''); roadList(); refresh({ fit: true }); };
$('col').onchange = () => { build3d(); key(); pose(); };
$('ex').oninput = () => { if (G) G.o.ty = G.zmid * +$('ex').value; place(); fields(); pose(); };
$('v').oninput = () => { charts(); fields(); pose(); }; $('v').onchange = () => { if ($('col').value === 'use') build3d(); pose(); };
$('mode').onchange = () => { t = 0; s = 0; logNote(); if (curLog()) setPlay(true); pose(); };
$('gh').onchange = () => { if (ghostLog() && !playing) setPlay(true); logNote(); pose(); }; $('hz').onchange = () => pose();
$('name').oninput = () => fields();
function setCam(c) { cam = c; [0, 1, 2, 3].forEach(i => $('c' + i).setAttribute('aria-pressed', i === c)); if (c && +$('ex').value !== 1) { $('ex').value = 1; place(); fields(); say('차에서 볼 때는 높이 과장을 1배(실제 비율)로 맞췄습니다.'); } pose(); }
for (const i of [0, 1, 2, 3]) $('c' + i).onclick = () => setCam(i);
function setPlay(v) { playing = v; $('play').textContent = v ? '멈추기' : '달리기'; if (v && curLog() && t >= Math.max(curLog().log.t.at(-1), ghostLog()?.log.t.at(-1) || 0)) t = 0; }
$('play').onclick = () => setPlay(!playing);

const saveBlob = (blob, name) => { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 60000); };
$('soft').onclick = () => { if (!G) return; try { swap(!soft); say(soft ? '간단 3D로 바꿨습니다. 화질은 낮지만 어디서나 보입니다.' : '원래 3D로 돌아왔습니다.'); } catch (e) { swap(true); say('이 창에서는 간단 3D만 쓸 수 있습니다.'); } };
$('save').onclick = $('save2').onclick = () => { const typed = $('name').value, nm = safe(); $('name').value = nm; fields(); const bad = checks(R, +$('v').value).slice(1).some(c => !c[0]); saveBlob(zip(mapFiles(R, nm, { kind: 'road_edit', pts: doc.pts || toPoints(R, 40) })), nm + '.zip'); $('cmd').scrollIntoView({ block: 'nearest' }); say((RESERVED.has(clean(typed)) ? `'${clean(typed)}'은 기본 맵의 이름이라 ${nm}(으)로 바꿨습니다. ` : typed.trim() !== nm ? `맵 이름을 ${nm}(으)로 바꿨습니다. ` : '') + `${nm}.zip을 받았습니다. 저장소 폴더에서 '저장' 칸에 적힌 명령을 실행하세요.` + (bad ? ' 다만 주의 항목 때문에 시뮬레이터가 실패할 수 있습니다.' : '')); };
$('file').onchange = async e => {
  const fs = [...e.target.files]; e.target.value = ''; if (!fs.length) return;
  try { const T = {}; for (const f of fs) T[f.name] = await f.text(); const js = fs.find(f => f.name.endsWith('.json'));
    if (js) { const j = JSON.parse(T[js.name]);
      if (j.kind === 'road_edit' && Array.isArray(j.pts) && j.pts.length > 4 && j.pts.every(p => ['x', 'y', 'z', 'bank', 'w'].every(k => Number.isFinite(p[k])))) { push(); doc = { base: 'new', pts: j.pts, dense: null }; s = t = 0; roadList(); refresh({ fit: true }); return say('도로를 불러왔습니다.'); }
      if (takeRun(j)) return;
      throw Error('이 화면에서 만든 json이 아닙니다.'); }
    const D = fromTxt(T); push(); doc = { base: 'new', pts: null, dense: D }; sel = 0; s = t = 0; roadList(); refresh({ fit: true }); say('맵을 불러왔습니다.' + (Object.keys(T).some(k => /road3d/.test(k)) ? '' : ' road3d.txt가 없어 평지로 보입니다.')); }
  catch (x) { say('불러오지 못했습니다. ' + x.message); } };

// ---- 시작
if (!BOOT) setTimeout(() => say('끌면 돌아가고, 휠로 확대합니다. 화면이 비어 있으면 간단 3D를 눌러 주세요.'), 600);
let last = 0;
function tick(now) { const dt = Math.min(.1, (now - last) / 1000); last = now; if (playing && !drag) { const l = curLog(); if (l) { const T = Math.max(l.log.t.at(-1), ghostLog()?.log.t.at(-1) || 0); t += dt * +$('rate').value; if (t >= T) { t = T; setPlay(false); } } else s = mod(s + dt * +$('rate').value * +$('v').value, R.L); pose(); G?.take(); } else if (G?.take()) pose(); requestAnimationFrame(tick); }
function boot() { if (BOOT) { doc = { base: 'new', pts: null, dense: BOOT.road }; $('name').value = BOOT.name; $('name').value = safe(); } else try { const v = JSON.parse(localStorage.getItem('road-maker') || 'null'); if (v && (v.pts?.length > 4 || v.dense)) { doc = v; if (!v.pts && !v.dense.x) throw 0; } } catch (e) { doc = { base: 'offroad_loop', pts: null, dense: null }; }
  roadList(); refresh({ fit: true }); const rs = new ResizeObserver(() => { charts(); plan(); pose(); }); rs.observe($('prof')); rs.observe($('map')); requestAnimationFrame(tick); if (BOOT) { $('first').after($('learn'), $('vw')); takeRun(BOOT.data); }
}
boot();
// 녹화(viewer/record.js)와 바깥 스크립트가 쓰는 손잡이: 시각을 옮기고 카메라를 정한다
window.roadViewer = { get duration() { const l = curLog(); return l ? Math.max(l.log.t.at(-1), ghostLog()?.log.t.at(-1) || 0) : 0; }, get length() { return R.L; },
  seek(tm) { setPlay(false); t = tm; pose(); }, cam: setCam, play: setPlay, lines(v) { $('hz').checked = !!v; pose(); },
  orbit(o) { if (G) { Object.assign(G.o, o); G.dirty(); pose(); } }, get view() { return G ? { ...G.o, ...G.box } : null; } };
}
