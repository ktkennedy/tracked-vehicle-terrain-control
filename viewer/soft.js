// WebGL이 막힌 창에서 쓰는 간단 3D. three.js 장면을 CPU로 그린다 (깊이 버퍼, 색 보간, 무늬 한 장).
class SoftRenderer {
  constructor() { this.domElement = document.createElement('canvas'); this.ctx = this.domElement.getContext('2d', { alpha: false }); this.tex = new Map(); this.gam = new Uint8ClampedArray(1025).map((_, i) => 255 * (i / 1024) ** (1 / 2.2)); this.inv = new Float32Array(256).map((_, i) => (i / 255) ** 2.2); }
  setPixelRatio() { }
  setSize(w, h) { const k = Math.min(1, Math.sqrt(230000 / Math.max(1, w * h))); this.w = Math.max(2, Math.round(w * k)); this.h = Math.max(2, Math.round(h * k)); this.domElement.width = this.w; this.domElement.height = this.h; this.img = this.ctx.createImageData(this.w, this.h); this.zb = new Float32Array(this.w * this.h); }
  texel(m) { let t = this.tex.get(m); if (!t) { const c = m.image, d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; t = { w: c.width, h: c.height, d }; this.tex.set(m, t); } return t; }
  render(sc, cam) {
    const T = THREE, { w, h, zb, gam } = this, D = this.img.data, F = sc.fog, bg = sc.background; if (!this.img) return;
    sc.updateMatrixWorld(); cam.updateMatrixWorld(); const VP = new T.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse), P = new T.Matrix4(), W = new T.Matrix4(), I = new T.Matrix4();
    let sun = null, hem = null; let top = false; const late = [], sprites = [], G = c => gam[Math.min(1024, Math.max(0, c * 1024 | 0))], br = G(bg.r), bgG = G(bg.g), bb = G(bg.b), near = cam.near;
    for (let i = 0, j = 0; i < w * h; i++, j += 4) { D[j] = br; D[j + 1] = bgG; D[j + 2] = bb; D[j + 3] = 255; zb[i] = 0; }
    sc.traverseVisible(o => { if (o.isDirectionalLight) sun = o; if (o.isHemisphereLight) hem = o; }); const L = sun.position.clone().normalize();
    const S = 9;                                          // 꼭짓점: x y w r g b u v (예비)
    const tri = (a, b, c, tx) => {                        // 화면 밖 앞면을 자른 뒤 채운다
      let p = [a, b, c]; if (a[2] < near || b[2] < near || c[2] < near) { const q = []; for (let i = 0; i < p.length; i++) { const s = p[i], e = p[(i + 1) % p.length], si = s[2] >= near; if (si) q.push(s); if (si !== (e[2] >= near)) { const k = (near - s[2]) / (e[2] - s[2]); q.push(s.map((v, m) => v + (e[m] - v) * k)); } } p = q; if (p.length < 3) return; }
      const s = p.map(v => { const k = 1 / v[2]; return [(v[0] * k * .5 + .5) * w, (.5 - v[1] * k * .5) * h, k, v[3] * k, v[4] * k, v[5] * k, v[6] * k, v[7] * k]; });
      for (let i = 1; i < s.length - 1; i++) fill(s[0], s[i], s[i + 1], tx); };
    const fill = (a, b, c, tx) => {
      const ar = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]); if (!ar) return; const x0 = Math.max(0, Math.ceil(Math.min(a[0], b[0], c[0]) - .5)), x1 = Math.min(w - 1, Math.floor(Math.max(a[0], b[0], c[0]) - .5)), y0 = Math.max(0, Math.ceil(Math.min(a[1], b[1], c[1]) - .5)), y1 = Math.min(h - 1, Math.floor(Math.max(a[1], b[1], c[1]) - .5)); if (x0 > x1 || y0 > y1) return;
      const ia = 1 / ar, bx = (c[1] - a[1]) * ia, by = -(c[0] - a[0]) * ia, cx = -(b[1] - a[1]) * ia, cy = (b[0] - a[0]) * ia;
      for (let y = y0; y <= y1; y++) { let u = (x0 + .5 - a[0]) * bx + (y + .5 - a[1]) * by, v = (x0 + .5 - a[0]) * cx + (y + .5 - a[1]) * cy;
        for (let x = x0, i = y * w + x0; x <= x1; x++, i++, u += bx, v += cx) { if (u < -1e-6 || v < -1e-6 || u + v > 1.000001) continue; const t = 1 - u - v, k = a[2] * t + b[2] * u + c[2] * v; if (!top) { if (k <= zb[i]) continue; zb[i] = k; } const z = 1 / k;
          let r = (a[3] * t + b[3] * u + c[3] * v) * z, g = (a[4] * t + b[4] * u + c[4] * v) * z, l = (a[5] * t + b[5] * u + c[5] * v) * z;
          if (tx) { let p = (a[6] * t + b[6] * u + c[6] * v) * z, q = (a[7] * t + b[7] * u + c[7] * v) * z; p -= Math.floor(p); q = 1 - (q - Math.floor(q)); const m = (Math.min(tx.h - 1, q * tx.h | 0) * tx.w + Math.min(tx.w - 1, p * tx.w | 0)) * 4; r *= this.inv[tx.d[m]]; g *= this.inv[tx.d[m + 1]]; l *= this.inv[tx.d[m + 2]]; }
          if (z > F.near) { const f = Math.min(1, (z - F.near) / (F.far - F.near)); r += (F.color.r - r) * f; g += (F.color.g - g) * f; l += (F.color.b - l) * f; }
          const j = i * 4; D[j] = gam[Math.min(1024, r * 1024 | 0)]; D[j + 1] = gam[Math.min(1024, g * 1024 | 0)]; D[j + 2] = gam[Math.min(1024, l * 1024 | 0)]; } } };
    const mesh = (o, M) => {
      const g = o.geometry, A = g.attributes; if (!A.position) return; const p = A.position.array, nr = A.normal?.array, co = o.material.vertexColors && A.color?.array, uv = o.material.map && A.uv?.array, tx = uv && this.texel(o.material.map), c = o.material.color, basic = o.material.isMeshBasicMaterial, e = P.multiplyMatrices(VP, M).elements, N = new T.Matrix3().getNormalMatrix(M).elements, n = p.length / 3, V = new Array(n);
      for (let i = 0, j = 0; i < n; i++, j += 3) { const x = p[j], y = p[j + 1], z = p[j + 2]; let r = c.r, G1 = c.g, b = c.b; if (co) { r *= co[j]; G1 *= co[j + 1]; b *= co[j + 2]; }
        if (!basic && nr) { let a = N[0] * nr[j] + N[3] * nr[j + 1] + N[6] * nr[j + 2], d = N[1] * nr[j] + N[4] * nr[j + 1] + N[7] * nr[j + 2], f = N[2] * nr[j] + N[5] * nr[j + 1] + N[8] * nr[j + 2]; const q = 1 / (Math.hypot(a, d, f) || 1), dl = Math.max(0, (a * L.x + d * L.y + f * L.z) * q) * sun.intensity, k = d * q * .5 + .5, m = hem.intensity;
          r *= (hem.groundColor.r * (1 - k) + hem.color.r * k) * m + sun.color.r * dl; G1 *= (hem.groundColor.g * (1 - k) + hem.color.g * k) * m + sun.color.g * dl; b *= (hem.groundColor.b * (1 - k) + hem.color.b * k) * m + sun.color.b * dl; }
        V[i] = [e[0] * x + e[4] * y + e[8] * z + e[12], e[1] * x + e[5] * y + e[9] * z + e[13], e[3] * x + e[7] * y + e[11] * z + e[15], r, G1, b, uv ? uv[i * 2] : 0, uv ? uv[i * 2 + 1] : 0]; }
      const X = g.index?.array, m = X ? X.length : n; for (let i = 0; i < m; i += 3) { const a = V[X ? X[i] : i], b = V[X ? X[i + 1] : i + 1], q = V[X ? X[i + 2] : i + 2]; if (a[2] < near && b[2] < near && q[2] < near) continue; if (a[2] > near && b[2] > near && q[2] > near && ((a[0] > a[2] && b[0] > b[2] && q[0] > q[2]) || (a[0] < -a[2] && b[0] < -b[2] && q[0] < -q[2]))) continue; tri(a, b, q, tx); } };
    sc.traverseVisible(o => { if (o.isSprite) sprites.push(o); else if (o.isInstancedMesh) for (let i = 0; i < o.count; i++) { o.getMatrixAt(i, I); mesh(o, W.multiplyMatrices(o.matrixWorld, I)); } else if (o.isMesh) o.material.depthTest ? mesh(o, o.matrixWorld) : late.push(o); }); top = true; for (const o of late) mesh(o, o.matrixWorld);
    this.ctx.putImageData(this.img, 0, 0);
    const v = new T.Vector3(), f = h / 2 / Math.tan(cam.fov * Math.PI / 360); for (const o of sprites) { v.setFromMatrixPosition(o.matrixWorld).applyMatrix4(cam.matrixWorldInverse); if (v.z > -near) continue; const k = f / -v.z, a = o.scale.x * k, b = o.scale.y * k; this.ctx.drawImage(o.material.map.image, w / 2 + v.x * k - a / 2, h / 2 - v.y * k - b / 2, a, b); }
  }
}
