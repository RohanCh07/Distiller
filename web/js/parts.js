"use strict";
// Turns the outlines in shapes.js into meshes.
(() => {
  const D = (globalThis.Distiller ??= {});
  const T = globalThis.THREE, S = D.shapes, L = D.looks;

  const spin = (outline, segments = 96) => {
    const g = new T.LatheGeometry(outline.map(([r, y]) => new T.Vector2(Math.max(r, 1e-4), y)), segments);
    return g;
  };

  // A tube along evenly spaced points. radius is a number or a function of progress 0..1.
  function tube(points, radius, around = 20, { caps = false } = {}) {
    const { sub, norm, cross, dot, mul, add } = S.v3, n = points.length;
    const at = typeof radius === "function" ? radius : () => radius;
    const pos = [], nor = [], idx = [];
    let tangent = norm(sub(points[1], points[0]));
    let side = norm(cross(tangent, Math.abs(tangent[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0]));
    for (let i = 0; i < n; i++) {
      const t = norm(sub(points[Math.min(n - 1, i + 1)], points[Math.max(0, i - 1)]));
      side = norm(sub(side, mul(t, dot(side, t))));   // carry the frame along without twist
      const up = cross(t, side), r = at(i / (n - 1));
      for (let k = 0; k <= around; k++) {
        const a = (k / around) * Math.PI * 2, d = add(mul(side, Math.cos(a)), mul(up, Math.sin(a)));
        pos.push(points[i][0] + d[0] * r, points[i][1] + d[1] * r, points[i][2] + d[2] * r);
        nor.push(...d);
      }
    }
    const w = around + 1;
    for (let i = 0; i < n - 1; i++) for (let k = 0; k < around; k++) {
      const a = i * w + k, b = a + w;
      idx.push(a, a + 1, b, b, a + 1, b + 1);
    }
    const g = new T.BufferGeometry();
    g.setAttribute("position", new T.Float32BufferAttribute(pos, 3));
    g.setAttribute("normal", new T.Float32BufferAttribute(nor, 3));
    g.setIndex(idx);
    return g;
  }

  // Short ring around a path at index i, used as a pipe coupling.
  function collar(points, i, radius, length, material) {
    const { sub, norm } = S.v3, a = points[Math.max(0, i - 1)], b = points[Math.min(points.length - 1, i + 1)], h = length / 2;
    const m = new T.Mesh(spin(S.rounded([[radius * 0.7, -h], [radius, -h, 0.02], [radius, h, 0.02], [radius * 0.7, h]]), 40), material);
    m.position.set(...points[i]);
    m.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), new T.Vector3(...norm(sub(b, a))));
    m.receiveShadow = true;
    return m;
  }

  // Glass drawn back wall first, then front, each with an outer and inner skin.
  function glass(geometries, options = {}) {
    const g = new T.Group();
    for (const [i, geo] of geometries.entries()) {
      const back = new T.Mesh(geo, L.glassMaterial({ ...options, side: T.BackSide, shine: (options.shine ?? 1) * 0.6 }));
      const front = new T.Mesh(geo, L.glassMaterial({ ...options, side: T.FrontSide, shine: (options.shine ?? 1) * (i ? 0.5 : 1) }));
      back.renderOrder = 1; front.renderOrder = 3 + (i ? 0 : 1);
      g.add(back, front);
    }
    return g;
  }
  const vessel = (outer, wall, options, segments = 128) => glass([spin(outer, segments), spin(S.inset(outer, wall), segments)], options);

  // Table shadows are baked, so solids only receive live ones; the beads cast them.
  function solid(geometry, material) {
    const m = new T.Mesh(geometry, material);
    m.receiveShadow = true;
    return m;
  }

  // A printed patch that hugs a spun shape. angle is where it faces (0 = towards the viewer), span its width.
  function decal(outline, y0, y1, angle, span, canvas, { lift = 0.006, material } = {}) {
    const rows = [], from = S.inset(outline, -lift), n = 28, around = 40;
    for (let i = 0; i <= n; i++) {
      const y = y0 + ((y1 - y0) * i) / n;
      let k = 1;
      while (k < from.length - 1 && from[k][1] < y) k++;
      const [ra, ya] = from[k - 1], [rb, yb] = from[k];
      rows.push([ra + (rb - ra) * Math.max(0, Math.min(1, (y - ya) / (yb - ya || 1))), y]);
    }
    const pos = [], uv = [], nor = [], idx = [];
    rows.forEach(([r, y], i) => {
      const a = rows[Math.max(0, i - 1)], b = rows[Math.min(n, i + 1)], l = Math.hypot(b[0] - a[0], b[1] - a[1]);
      const nr = (b[1] - a[1]) / l, ny = -(b[0] - a[0]) / l;
      for (let k = 0; k <= around; k++) {
        const t = angle + (k / around - 0.5) * span, s = Math.sin(t), c = Math.cos(t);
        pos.push(r * s, y, r * c); nor.push(nr * s, ny, nr * c); uv.push(k / around, i / n);
      }
    });
    for (let i = 0; i < n; i++) for (let k = 0; k < around; k++) { const a = i * (around + 1) + k, b = a + around + 1; idx.push(a, a + 1, b, b, a + 1, b + 1); }
    const g = new T.BufferGeometry();
    g.setAttribute("position", new T.Float32BufferAttribute(pos, 3)); g.setAttribute("normal", new T.Float32BufferAttribute(nor, 3)); g.setAttribute("uv", new T.Float32BufferAttribute(uv, 2));
    g.setIndex(idx);
    const map = print(canvas);
    const m = new T.Mesh(g, material ?? new T.MeshStandardMaterial({ map, roughness: 0.75, side: T.DoubleSide }));
    if (material) material.map = map;
    m.receiveShadow = true;
    return m;
  }
  function print(canvas) {
    const t = new T.CanvasTexture(canvas);
    t.colorSpace = T.SRGBColorSpace; t.anisotropy = 8;
    return t;
  }
  const glassPrint = () => new T.MeshBasicMaterial({ transparent: true, opacity: 0.94, depthWrite: false, side: T.DoubleSide, toneMapped: false });

  // ---------- the still ----------

  function still() {
    const g = new T.Group(), copper = L.copper(), enamel = L.enamel(), white = L.enamel(D.colours.dial);
    copper.side = T.DoubleSide;

    g.add(solid(spin(S.STAND, 128), enamel));
    g.add(vessel(S.POT.outer, S.POT.wall));
    g.add(solid(spin(S.RIM, 96), copper));

    const head = new T.Group();
    head.add(solid(spin(S.HELMET, 128), copper));
    head.add(solid(tube(S.ARM, S.armRadius, 40), copper));
    const last = S.ARM.length - 1;
    head.add(collar(S.ARM, 4, 0.335, 0.12, copper), collar(S.ARM, last - 1, 0.225, 0.2, copper));
    g.add(head);

    // coil and its stand
    const { COIL, GATE, COIL_PATH, RETURN } = S;
    g.add(glass([tube(COIL_PATH, COIL.tube, 18)], { thickness: 0.06, density: 0.5 }));
    const rod = new T.Mesh(new T.CylinderGeometry(0.055, 0.055, 5.1, 24), copper);
    rod.position.set(COIL.x, 2.62, COIL.z);
    const foot = solid(spin(S.rounded([[0, 0], [0.74, 0, 0.03], [0.74, 0.09, 0.06], [0.12, 0.15, 0.04], [0.09, 0.26, 0.02], [0, 0.26]]), 64), enamel);
    foot.position.set(COIL.x, 0, COIL.z);
    const knob = new T.Mesh(new T.SphereGeometry(0.1, 32, 20), copper); knob.position.set(COIL.x, 5.2, COIL.z);
    rod.receiveShadow = true;
    g.add(rod, foot, knob);
    for (const phi of [0.75, 2.75]) {
      const a = phi * Math.PI * 2 - Math.PI / 2, p = S.helix(a), d = new T.Vector3(p[0] - COIL.x, 0, p[2] - COIL.z), len = d.length() - COIL.tube;
      const clamp = new T.Mesh(new T.CylinderGeometry(0.03, 0.03, len, 12), copper);
      clamp.position.set(COIL.x, p[1], COIL.z).addScaledVector(d.normalize(), len / 2);
      clamp.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), d);
      const ring = new T.Mesh(new T.TorusGeometry(COIL.tube + 0.02, 0.022, 12, 32), copper);
      ring.position.set(...p); ring.quaternion.setFromUnitVectors(new T.Vector3(0, 0, 1), new T.Vector3(Math.cos(a), -0.1, Math.sin(a)).normalize());
      g.add(clamp, ring);
    }

    // the gate: a drum with a dial, one way down to the bottle and one way back to the pot
    const gate = new T.Group();
    gate.position.set(GATE.x, GATE.y, GATE.z);
    const h = GATE.depth / 2, R = GATE.radius;
    const drum = solid(spin(S.rounded([[0, -h], [R, -h, 0.05], [R, h, 0.05], [R - 0.05, h, 0.012], [R - 0.06, h - 0.03, 0.01], [0, h - 0.03]]), 96), copper);
    drum.rotation.x = Math.PI / 2;
    gate.add(drum);
    const spout = solid(spin([...S.rounded([[0.13, 0.12], [0.13, -0.08, 0.05], [0.18, -0.13, 0.02], [0.18, -0.16, 0.01], [0.12, -0.16]])], 48), copper);
    spout.position.y = -R + 0.02;
    const inlet = solid(spin(S.rounded([[0.12, 0], [0.2, 0, 0.02], [0.2, 0.13, 0.02], [0.12, 0.13]]), 48), copper);
    inlet.position.y = R - 0.05;
    gate.add(spout, inlet);
    g.add(gate);
    g.add(glass([tube(RETURN, 0.145, 18)], { thickness: 0.06, density: 0.5 }));
    g.add(collar(RETURN, 0, 0.2, 0.16, copper), collar(RETURN, RETURN.length - 5, 0.2, 0.14, copper));

    // dial and needle
    const face = new T.Mesh(new T.CircleGeometry(R - 0.055, 64), new T.MeshStandardMaterial({ map: print(D.labels.dial(D.data.PICK.cutoff)), roughness: 0.5 }));
    face.position.z = h - 0.024;
    const needle = new T.Group();
    const hand = new T.Mesh(new T.BoxGeometry(0.022, 0.27, 0.012), new T.MeshStandardMaterial({ color: D.colours.onDial, roughness: 0.4 }));
    hand.position.y = 0.09;
    const cap = new T.Mesh(new T.SphereGeometry(0.036, 24, 16), copper);
    needle.add(hand, cap); needle.position.z = h + 0.004;
    const crystal = new T.Mesh(new T.SphereGeometry(0.8, 48, 16, 0, Math.PI * 2, 0, Math.asin((R - 0.05) / 0.8)), L.glassMaterial({ thickness: 0.004, density: 0.2 }));
    crystal.rotation.x = Math.PI / 2; crystal.position.z = h - 0.02 - Math.sqrt(0.64 - (R - 0.05) ** 2); crystal.renderOrder = 5;
    face.receiveShadow = true;
    gate.add(face, needle, crystal);

    // bottle on its plinth
    const plinth = solid(spin(S.PLINTH.outline, 96), enamel);
    plinth.position.set(S.PLINTH.x, 0, S.PLINTH.z);
    const bottle = vessel(S.BOTTLE.outer, S.BOTTLE.wall, { thickness: 0.06 }, 96);
    bottle.position.set(S.BOTTLE.x, 0, S.BOTTLE.z);
    bottle.add(decal(S.BOTTLE.outer, 0.56, 0.97, -0.05, 1.9, D.labels.smallLabel()));
    g.add(plinth, bottle);
    return Object.assign(g, { head, gate, needle, bottle, materials: { copper, enamel } });
  }

  // White scale on the pot, once we know how high 500, 1,000 and 1,500 beads reach.
  function potScale(levels) {
    const y0 = 0.62, y1 = 2.2;
    const m = decal(S.POT.outer, y0, y1, -0.62, 1.0, D.labels.potPrint(levels.map(([y, n]) => [(y - y0) / (y1 - y0), n])), { material: glassPrint() });
    m.renderOrder = 6;
    return m;
  }

  // ---------- the rack ----------

  const block = (w, h, d, r = 0.05) => {
    // a box with rounded long edges, spun out of a rounded rectangle
    const shape = [], hw = d / 2, hh = h / 2, n = 5;
    for (const [cx, cy, a0] of [[hw - r, hh - r, 0], [-hw + r, hh - r, 1], [-hw + r, -hh + r, 2], [hw - r, -hh + r, 3]]) for (let i = 0; i <= n; i++) { const a = ((a0 + i / n) * Math.PI) / 2; shape.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r, Math.cos(a), Math.sin(a)]); }
    const pos = [], nor = [], idx = [], m = shape.length;
    for (const x of [-w / 2, w / 2]) for (const [z, y, nz, ny] of shape) { pos.push(x, y, z); nor.push(0, ny, nz); }
    for (let i = 0; i < m; i++) { const j = (i + 1) % m; idx.push(i, i + m, j, j, i + m, j + m); }
    for (const [x, s] of [[-w / 2, -1], [w / 2, 1]]) { const c = pos.length / 3; pos.push(x, 0, 0); nor.push(s, 0, 0); for (const [z, y] of shape) { pos.push(x, y, z); nor.push(s, 0, 0); } for (let i = 0; i < m; i++) { const a = c + 1 + i, b = c + 1 + ((i + 1) % m); idx.push(c, s > 0 ? a : b, s > 0 ? b : a); } }
    const g = new T.BufferGeometry();
    g.setAttribute("position", new T.Float32BufferAttribute(pos, 3)); g.setAttribute("normal", new T.Float32BufferAttribute(nor, 3)); g.setIndex(idx);
    return g;
  };

  function rack() {
    const g = new T.Group(), { RACK } = S, copper = L.copper(), enamel = L.enamel();
    const width = RACK.wide, dummy = new T.Matrix4();
    const ink = L.enamel(D.colours.ink), base = solid(block(width, 0.36, 1.05, 0.08), enamel); base.position.set(RACK.x, 0.18, 0);
    const rail = solid(block(width - 0.2, 0.09, 0.1, 0.03), copper); rail.position.set(RACK.x, 3.95, -RACK.outer - 0.09);
    g.add(base, rail);
    for (const s of [-1, 1]) {
      const post = solid(new T.CylinderGeometry(0.055, 0.055, 4.2, 20), copper); post.position.set(RACK.x + s * (width / 2 - 0.16), 2.3, -RACK.outer - 0.09);
      const ball = solid(new T.SphereGeometry(0.1, 24, 16), copper); ball.position.set(post.position.x, 4.46, post.position.z);
      g.add(post, ball);
    }
    const many = (geometry, material, order = 0) => {
      const m = new T.InstancedMesh(geometry, material, RACK.tubes);
      for (let i = 0; i < RACK.tubes; i++) m.setMatrixAt(i, dummy.makeTranslation(RACK.tubeX(i), 0, 0));
      m.renderOrder = order; m.frustumCulled = false;
      return m;
    };
    const ring = many(new T.TorusGeometry(RACK.outer + 0.02, 0.022, 12, 48).rotateX(Math.PI / 2).translate(0, 3.95, 0), copper);
    const socket = many(spin(S.rounded([[RACK.outer + 0.01, 0.34], [RACK.outer + 0.07, 0.34, 0.01], [RACK.outer + 0.07, 0.44, 0.02], [RACK.outer + 0.01, 0.44]]), 48), copper);
    const tubeGeo = spin(RACK.outline, 48), look = { thickness: 0.05, density: 0.42 };
    g.add(ring, socket, many(tubeGeo, L.glassMaterial({ ...look, side: T.BackSide, shine: 0.5 }), 1), many(tubeGeo, L.glassMaterial(look), 4));

    // the blade: a frame that slides over the tubes, like the cursor on a slide rule
    const blade = new T.Group(), reach = RACK.outer + 0.16, top = RACK.floor + RACK.height + 0.24;
    for (const z of [reach, -reach - 0.12]) { const bar = solid(block(0.075, top - 0.36, 0.05, 0.015), ink); bar.position.set(0, 0.36 + (top - 0.36) / 2, z); blade.add(bar); }
    const bridge = solid(block(0.2, 0.13, reach * 2 + 0.34, 0.04), ink); bridge.position.set(0, top, -0.06);
    const knob = solid(new T.SphereGeometry(0.3, 48, 32), ink); knob.position.set(0, top + 0.33, -0.06);
    blade.add(bridge, knob); blade.position.x = RACK.x;
    g.add(blade);
    return Object.assign(g, { blade, top });
  }

  // ---------- the batch ----------

  function batch() {
    const g = new T.Group(), { bottle, jar } = S.BATCH, copper = L.copper(), enamel = L.enamel();
    const big = vessel(bottle.outer, bottle.wall, { thickness: 0.05 }), small = vessel(jar.outer, jar.wall, { thickness: 0.05 }, 96);
    const stopper = new T.Group();
    stopper.add(solid(spin(S.rounded([[0, 3.92], [0.33, 3.92, 0.02], [0.35, 4.3], [0.53, 4.3, 0.03], [0.53, 4.42, 0.03], [0.2, 4.46, 0.06], [0.14, 4.56, 0.05], [0, 4.56]]), 64), copper));
    const ball = solid(new T.SphereGeometry(0.27, 48, 32), enamel); ball.position.y = 4.8; stopper.add(ball);
    const prints = D.data.BATCHES.map((b) => () => [D.labels.batchLabel(b), D.labels.jarLabel(D.data.TOTAL - b.kept)]), done = [], first = prints[0]();
    const front = decal(bottle.outer, 0.62, 2.14, 0, 1.42, first[0], { lift: 0.012 }), side = decal(jar.outer, 0.3, 0.8, -0.08, 1.35, first[1], { lift: 0.012 });
    done[0] = [front.material.map, side.material.map];
    big.add(front, stopper); small.add(side);
    big.position.set(bottle.x, 0, bottle.z); small.position.set(jar.x, 0, jar.z);
    g.add(big, small);
    // Stick the labels of batch k on.
    const label = (k) => { [front.material.map, side.material.map] = done[k] ??= prints[k]().map(print); };
    return Object.assign(g, { big, small, label });
  }

  D.parts = { spin, tube, collar, glass, vessel, solid, decal, still, potScale, rack, batch };
})();
