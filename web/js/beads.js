"use strict";
// Draws many beads in one call, and unpacks the baked resting places.
(() => {
  const D = (globalThis.Distiller ??= {});
  const T = globalThis.THREE, S = D.shapes, C = D.colours;

  const bytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  function resting(name) {
    const { n, pos, shade, hidden } = D.resting[name], p = new Int16Array(bytes(pos).buffer), s = new Int8Array(bytes(shade).buffer), h = hidden && bytes(hidden);
    return { n, pos: Float32Array.from(p, (v) => v / D.resting.scale), shade: Float32Array.from(s, (v) => v / 100), hidden: (i) => !!h && !!(h[i >> 3] & (1 << (i & 7))) };
  }

  // A bead keeps its own shade of its colour family: routine, hard or wrong.
  const colours = {}, colour = (c) => (colours[c] ??= new T.Color(c));
  const tintOf = (kind, i) => { const family = C[`${kind}Beads`]; return colour(family[(i * 7919) % family.length]); };

  // Balls from rough to round in one list of points, so that changing over costs nothing. Triangles share their corners:
  // each corner is worked out once and not five or six times.
  let balls = null;
  function allBalls() {
    if (balls) return balls;
    const corners = [], index = [], range = [];
    for (let detail = 0; detail <= 6; detail++) {
      const p = new T.IcosahedronGeometry(1, detail).attributes.position.array, seen = new Map(), from = index.length;
      for (let i = 0; i < p.length; i += 3) {
        const spot = [p[i], p[i + 1], p[i + 2]], key = spot.map((v) => Math.round(v * 4096)).join();
        if (!seen.has(key)) { seen.set(key, corners.length / 3); corners.push(...spot); }
        index.push(seen.get(key));
      }
      range.push([from, index.length - from]);
    }
    return (balls = { corners: new T.Float32BufferAttribute(corners, 3), index: new T.BufferAttribute(new Uint16Array(index), 1), range });
  }
  const SHADOW = 1;                                           // a shadow is soft, so a rough ball will do

  class Swarm {
    constructor(capacity, material, depthMaterial) {
      this.bead = new T.InstancedBufferAttribute(new Float32Array(capacity * 4), 4).setUsage(T.DynamicDrawUsage);
      this.tint = new T.InstancedBufferAttribute(new Float32Array(capacity * 3), 3).setUsage(T.DynamicDrawUsage);
      this.shade = new T.InstancedBufferAttribute(new Float32Array(capacity * 4), 4).setUsage(T.DynamicDrawUsage);
      this.geometry = new T.InstancedBufferGeometry();
      const { corners, index } = allBalls();
      this.geometry.setAttribute("position", corners); this.geometry.setAttribute("normal", corners);   // on a ball of size 1 they are the same
      this.geometry.setIndex(index);
      this.geometry.setAttribute("aBead", this.bead);
      this.geometry.setAttribute("aTint", this.tint);
      this.geometry.setAttribute("aShade", this.shade);
      this.mesh = new T.Mesh(this.geometry, material);
      this.mesh.customDepthMaterial = depthMaterial;
      this.mesh.castShadow = this.mesh.receiveShadow = true;
      this.mesh.frustumCulled = false;
      this.mesh.onBeforeShadow = () => this.use(Math.min(SHADOW, this.level));
      this.mesh.onAfterShadow = () => this.use(this.level);
      this.count = 0;
      this.new = [new Float32Array(capacity * 4), new Float32Array(capacity * 3), new Float32Array(capacity * 4)];   // beads as they come in, not in order yet
      this.near = new Float32Array(capacity); this.shelf = new Uint16Array(capacity); this.shelves = new Uint32Array(257);
      this.detail(3);
    }
    use(level) { this.geometry.setDrawRange(...balls.range[level]); }
    detail(level) { if (level !== this.level) this.use((this.level = level)); }
    begin() { this.count = 0; }
    // Adds one bead. shade may be null for a bead with nothing around it.
    add(x, y, z, size, color, shade, k = 0) {
      const n = this.count++, [a, b, c] = this.new;
      a[n * 4] = x; a[n * 4 + 1] = y; a[n * 4 + 2] = z; a[n * 4 + 3] = size;
      b[n * 3] = color.r; b[n * 3 + 1] = color.g; b[n * 3 + 2] = color.b;
      if (shade) { c[n * 4] = shade[k]; c[n * 4 + 1] = shade[k + 1]; c[n * 4 + 2] = shade[k + 2]; c[n * 4 + 3] = shade[k + 3]; }
      else c[n * 4] = c[n * 4 + 1] = c[n * 4 + 2] = c[n * 4 + 3] = 0;
    }
    // Puts the beads in order, front ones first: what they hide is then skipped, not painted over. x, y, z: the direction of the viewer.
    end([x, y, z] = [-0.15, 0.12, 0.98]) {
      const { count, near, shelf, shelves, new: [a, b, c] } = this, A = this.bead.array, B = this.tint.array, C = this.shade.array;
      let low = Infinity, high = -Infinity;
      for (let n = 0, k = 0; n < count; n++, k += 4) { const d = (near[n] = a[k] * x + a[k + 1] * y + a[k + 2] * z); if (d < low) low = d; if (d > high) high = d; }
      const each = 255 / (high - low || 1);
      shelves.fill(0);
      for (let n = 0; n < count; n++) { const s = ((high - near[n]) * each) | 0; shelf[n] = s; shelves[s + 1]++; }
      for (let s = 1; s < 257; s++) shelves[s] += shelves[s - 1];
      for (let n = 0; n < count; n++) {
        const to = shelves[shelf[n]]++, k = n * 4, i = to * 4, m = n * 3, j = to * 3;
        A[i] = a[k]; A[i + 1] = a[k + 1]; A[i + 2] = a[k + 2]; A[i + 3] = a[k + 3];
        B[j] = b[m]; B[j + 1] = b[m + 1]; B[j + 2] = b[m + 2];
        C[i] = c[k]; C[i + 1] = c[k + 1]; C[i + 2] = c[k + 2]; C[i + 3] = c[k + 3];
      }
      this.geometry.instanceCount = count;
      this.bead.needsUpdate = this.tint.needsUpdate = this.shade.needsUpdate = true;
    }
  }

  D.beads = { Swarm, resting, tintOf };
})();
