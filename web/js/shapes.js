"use strict";
// Every shape in the scene: outlines that are spun into pots and bottles, and the paths beads travel.
// Plain numbers only, so the same file also runs in Node when the resting beads are baked.
(() => {
  const D = (globalThis.Distiller ??= {});

  const BEAD = 0.1; // radius of one request

  // ---------- small curve helpers ----------

  // Smooth curve through 2D points (centripetal Catmull-Rom).
  function smooth(points, steps = 12) {
    const out = [];
    const P = (i) => points[Math.max(0, Math.min(points.length - 1, i))];
    for (let i = 0; i < points.length - 1; i++) {
      const p0 = P(i - 1), p1 = P(i), p2 = P(i + 1), p3 = P(i + 2);
      const d = (a, b) => Math.max(1e-4, Math.sqrt(Math.hypot(b[0] - a[0], b[1] - a[1])));
      const t1 = d(p0, p1), t2 = t1 + d(p1, p2), t3 = t2 + d(p2, p3);
      for (let s = 0; s < steps; s++) {
        const t = t1 + ((t2 - t1) * s) / steps;
        const mix = (a, b, ta, tb) => a.map((v, k) => (v * (tb - t) + b[k] * (t - ta)) / (tb - ta));
        const A1 = mix(p0, p1, 0, t1), A2 = mix(p1, p2, t1, t2), A3 = mix(p2, p3, t2, t3);
        out.push(mix(mix(A1, A2, 0, t2), mix(A2, A3, t1, t3), t1, t2));
      }
    }
    out.push([...points.at(-1)]);
    return out;
  }

  // A polyline whose corners are rounded. Points are [r, y, corner radius].
  function rounded(points, arc = 6) {
    const out = [];
    points.forEach((p, i) => {
      const r = p[2] || 0, a = points[i - 1], b = points[i + 1];
      if (!r || !a || !b) return out.push([p[0], p[1]]);
      const u = [a[0] - p[0], a[1] - p[1]], v = [b[0] - p[0], b[1] - p[1]];
      const lu = Math.hypot(...u), lv = Math.hypot(...v);
      const cut = Math.min(r, lu / 2, lv / 2);
      const from = [p[0] + (u[0] / lu) * cut, p[1] + (u[1] / lu) * cut];
      const to = [p[0] + (v[0] / lv) * cut, p[1] + (v[1] / lv) * cut];
      for (let s = 0; s <= arc; s++) {
        const t = s / arc, k = 1 - t;
        out.push([k * k * from[0] + 2 * k * t * p[0] + t * t * to[0], k * k * from[1] + 2 * k * t * p[1] + t * t * to[1]]);
      }
    });
    return out;
  }

  // Move an outline sideways: positive goes towards the axis.
  function inset(profile, by) {
    return profile.map((p, i) => {
      const a = profile[Math.max(0, i - 1)], b = profile[Math.min(profile.length - 1, i + 1)];
      const t = [b[0] - a[0], b[1] - a[1]], l = Math.hypot(...t) || 1;
      return [Math.max(0, p[0] - (t[1] / l) * by), p[1] + (t[0] / l) * by];
    });
  }

  const v3 = {
    add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
    sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
    mul: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
    dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
    cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
    norm: (a) => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; },
  };

  // Smooth 3D curve through points, resampled to even spacing.
  function path3(points, spacing = 0.03) {
    const raw = smooth3(points, 24), out = [raw[0]];
    let left = spacing;
    for (let i = 1; i < raw.length; i++) {
      let a = raw[i - 1], d = v3.sub(raw[i], a), l = Math.hypot(...d);
      while (l >= left) { a = v3.add(a, v3.mul(d, left / l)); out.push(a); d = v3.sub(raw[i], a); l = Math.hypot(...d); left = spacing; }
      left -= l;
    }
    out.push(raw.at(-1));
    return out;
  }
  function smooth3(points, steps) {
    const out = [], P = (i) => points[Math.max(0, Math.min(points.length - 1, i))];
    for (let i = 0; i < points.length - 1; i++) {
      const p0 = P(i - 1), p1 = P(i), p2 = P(i + 1), p3 = P(i + 2);
      const d = (a, b) => Math.max(1e-3, Math.sqrt(Math.hypot(...v3.sub(b, a))));
      const t1 = d(p0, p1), t2 = t1 + d(p1, p2), t3 = t2 + d(p2, p3);
      for (let s = 0; s < steps; s++) {
        const t = t1 + ((t2 - t1) * s) / steps;
        const mix = (a, b, ta, tb) => a.map((v, k) => (v * (tb - t) + b[k] * (t - ta)) / (tb - ta));
        const A1 = mix(p0, p1, 0, t1), A2 = mix(p1, p2, t1, t2), A3 = mix(p2, p3, t2, t3);
        out.push(mix(mix(A1, A2, 0, t2), mix(A2, A3, t1, t3), t1, t2));
      }
    }
    out.push([...points.at(-1)]);
    return out;
  }

  // ---------- the still ----------

  const POT = {
    outer: smooth([[0, 0.34], [0.6, 0.34], [1.05, 0.36], [1.46, 0.5], [1.79, 0.84], [1.97, 1.3], [1.99, 1.66], [1.88, 2.1], [1.6, 2.5], [1.3, 2.75], [1.13, 2.92], [1.1, 3.04]], 8),
    wall: 0.045,
  };

  const STAND = rounded([[0, 0], [1.42, 0, 0.04], [1.42, 0.27, 0.08], [1.2, 0.34, 0.04], [1.1, 0.29, 0.03], [0, 0.29]]);
  const RIM = rounded([[1.06, 2.95], [1.2, 2.95, 0.045], [1.2, 3.08, 0.045], [1.06, 3.08]]);

  // Copper helmet: a flange, an onion bulge, then a throat that becomes the swan neck.
  const HELMET = [
    ...rounded([[1.04, 3.08], [1.23, 3.08, 0.035], [1.23, 3.17, 0.035], [1.03, 3.2, 0.05]]),
    ...smooth([[1.03, 3.23], [1.13, 3.38], [1.15, 3.56], [1.03, 3.78], [0.79, 3.98], [0.55, 4.15], [0.39, 4.35], [0.312, 4.58], [0.285, 4.78]], 8),
  ];

  const COIL = { x: 3.8, z: 0, radius: 0.72, top: 4.7, pitch: 0.47, turns: 3.5, tube: 0.152 };
  const GATE = { x: 3.16, y: 2.5, z: 0.72, radius: 0.42, depth: 0.34 };

  function helix(phi) {
    return [COIL.x + COIL.radius * Math.sin(phi), COIL.top - (COIL.pitch * phi) / (2 * Math.PI), COIL.z - COIL.radius * Math.cos(phi)];
  }

  // Copper arm: out of the helmet, over, and into the back of the coil.
  const ARM = path3([[0, 4.64, 0], [0, 4.92, 0], [0.14, 5.24, -0.03], [0.5, 5.46, -0.1], [1.05, 5.5, -0.21], [1.8, 5.32, -0.35], [2.6, 5.05, -0.5], [3.2, 4.85, -0.62]]);
  const COIL_PATH = path3([
    [3.2, 4.85, -0.62], [3.52, 4.755, -0.7],
    ...Array.from({ length: COIL.turns * 12 + 1 }, (_, i) => helix((i / 12) * 2 * Math.PI)),
    [3.48, 3.01, 0.735], [3.28, 2.965, 0.73], [3.18, 2.91, 0.722], [GATE.x, 2.84, GATE.z],
  ]);
  const armRadius = (t) => 0.285 + (0.172 - 0.285) * Math.min(1, t * 1.15) ** 0.8;

  // Glass pipe that carries unsure requests back to the pot.
  const RETURN = path3([[GATE.x - 0.38, 2.5, GATE.z], [2.5, 2.485, 0.68], [2.15, 2.42, 0.58], [1.8, 2.31, 0.47], [1.48, 2.2, 0.385]]);

  const PLINTH = { x: GATE.x, z: GATE.z, height: 0.34, outline: rounded([[0, 0], [0.62, 0, 0.04], [0.62, 0.34, 0.06], [0, 0.34]]) };
  const BOTTLE = {
    x: GATE.x, z: GATE.z,
    outer: smooth([[0, 0.35], [0.3, 0.35], [0.44, 0.37], [0.5, 0.45], [0.505, 0.7], [0.505, 0.98], [0.48, 1.12], [0.37, 1.25], [0.25, 1.33], [0.215, 1.42], [0.215, 1.52], [0.255, 1.56], [0.25, 1.62], [0.215, 1.635]], 8),
    wall: 0.03,
  };

  // Where beads can sit inside a vessel: the inner wall, moved in by one bead radius.
  function cavity(outer, wall, bead = BEAD) {
    const inner = inset(outer, wall + bead);
    const floor = inner[0][1];
    let top = 0;
    const rows = [];
    for (const [r, y] of inner) if (y >= floor - 1e-6 && y > top) { rows.push([r, y]); top = y; }
    const y0 = rows[0][1], y1 = rows.at(-1)[1], n = 96, table = new Float32Array(n + 1), lean = new Float32Array(n + 1);
    for (let i = 0; i <= n; i++) {
      const y = y0 + ((y1 - y0) * i) / n;
      let k = 1;
      while (k < rows.length - 1 && rows[k][1] < y) k++;
      const [ra, ya] = rows[k - 1], [rb, yb] = rows[k], t = Math.max(0, Math.min(1, (y - ya) / (yb - ya || 1)));
      table[i] = ra + (rb - ra) * t;
    }
    // slope of the wall, so beads are pushed along its normal and not just sideways
    for (let i = 0; i <= n; i++) lean[i] = (table[Math.min(n, i + 1)] - table[Math.max(0, i - 1)]) / (((Math.min(n, i + 1) - Math.max(0, i - 1)) * (y1 - y0)) / n);
    return { y0, y1, table, lean, n };
  }

  // ---------- the rack: 20 tubes of 98 requests, least sure on the left ----------

  const RACK = { x: 20, z: 0, tubes: 20, gap: 0.74, outer: 0.325, wall: 0.022, floor: 0.4, height: 4.3, perTube: 98 };
  RACK.wide = RACK.tubes * RACK.gap + 0.7;               // the board they stand on
  RACK.tubeX = (i) => RACK.x + (i - (RACK.tubes - 1) / 2) * RACK.gap;
  RACK.outline = [
    ...Array.from({ length: 9 }, (_, i) => { const a = (i / 8) * (Math.PI / 2); return [RACK.outer * Math.sin(a), RACK.floor + RACK.outer * (1 - Math.cos(a))]; }),
    [RACK.outer, RACK.floor + RACK.height * 0.5], [RACK.outer, RACK.floor + RACK.height - 0.06],
    [RACK.outer + 0.035, RACK.floor + RACK.height - 0.03], [RACK.outer + 0.035, RACK.floor + RACK.height], [RACK.outer, RACK.floor + RACK.height + 0.01],
  ];

  // ---------- the batch: one big bottle of answered requests, one small jar of returned ones ----------

  const BATCH = {
    x: 40, z: 0,
    bottle: { x: 40, z: 0, wall: 0.05, outer: smooth([[0, 0.02], [0.7, 0.02], [1.22, 0.04], [1.42, 0.14], [1.5, 0.36], [1.5, 1.2], [1.5, 2.3], [1.46, 2.62], [1.26, 2.95], [0.86, 3.2], [0.56, 3.36], [0.44, 3.56], [0.42, 3.9], [0.42, 4.06], [0.49, 4.12], [0.49, 4.26], [0.42, 4.3]], 8) },
    jar: { x: 42.65, z: 0.75, wall: 0.04, outer: smooth([[0, 0.02], [0.4, 0.02], [0.7, 0.05], [0.8, 0.16], [0.82, 0.4], [0.82, 0.8], [0.82, 1.12], [0.84, 1.2], [0.82, 1.25]], 8) },
  };

  D.shapes = {
    BEAD, POT, STAND, RIM, HELMET, COIL, GATE, ARM, COIL_PATH, RETURN, PLINTH, BOTTLE, RACK, BATCH,
    armRadius, helix, cavity, inset, rounded, smooth, path3, v3,
  };
})();
