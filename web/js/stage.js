"use strict";
// The set: renderer, light, the three scenes on one long table, and a camera that follows the page.
(() => {
  const D = (globalThis.Distiller ??= {});
  const T = globalThis.THREE, S = D.shapes, L = D.looks;
  const RAD = Math.PI / 180, UPRIGHT = matchMedia("(max-aspect-ratio: 95/100)");   // the same rule as in site.css

  // Each shot frames a box of the set (at, size) inside a part of the window: wide for landscape, tall for phones.
  // Windows are [left, top, right, bottom] as shares of the screen. upright: other camera settings for phones.
  // With reach (the far corners of a thing) in place of size, the shot fills its window exactly.
  // fill, heat, coil, gate and bottle are closer looks at the five steps: the still keeps clear of the words you point at.
  const TALL = [0.04, 0.1, 0.96, 0.44];
  const SHOTS = {
    hero: { at: [1.36, 2.85, 0.2], size: [6.7, 5.7], az: 10, el: 5, fov: 21, wide: [0.15, 0.41, 0.85, 0.965], tall: [0.03, 0.52, 0.97, 0.9], low: true },
    how: { at: [1.36, 2.85, 0.2], size: [6.7, 5.7], az: 10, el: 5, fov: 21, wide: [0.27, 0.1, 0.73, 0.88], tall: TALL },
    fill: { at: [0, 1.75, 0], size: [4.1, 3.4], az: -40, el: 13, fov: 24, wide: [0.4, 0.2, 0.98, 0.92], tall: TALL },
    heat: { at: [0, 1.25, 0], size: [4.1, 2.7], az: -14, el: 5, fov: 24, wide: [0.4, 0.2, 0.98, 0.92], tall: TALL },
    coil: { at: [3.75, 3.72, 0], size: [2.1, 2.5], az: 16, el: 8, fov: 26, wide: [0.12, 0.12, 0.62, 0.92], tall: TALL },
    gate: { at: [3.5, 2.32, 0.72], size: [1.05, 1.2], az: -25, el: 4, fov: 26, wide: [0.14, 0.12, 0.58, 0.88], tall: TALL },
    bottle: { at: [3.34, 1.15, 0.72], size: [1.5, 2.05], az: 8, el: 10, fov: 26, wide: [0.16, 0.12, 0.6, 0.9], tall: TALL },
    cut: { at: [S.RACK.x, 2.5, 0], reach: [[-S.RACK.wide / 2, 0, -0.53], [S.RACK.wide / 2, 5.3, 0.53]], az: -22, el: 9, fov: 30, wide: [0.04, 0.4, 0.96, 0.95], tall: [0.04, 0.37, 0.98, 0.65], upright: { az: -52, el: 11, fov: 34 } },
    proof: { at: [S.BATCH.x + 0.05, 2.4, 0], size: [3.1, 5], az: -9, el: 6, fov: 21, wide: [0.33, 0.07, 0.62, 0.97], tall: [0.04, 0.2, 0.96, 0.62], upright: { at: [S.BATCH.x + 0.85, 2.38, 0], size: [5.6, 4.9] } },
    batch: { at: [S.BATCH.x + 0.85, 2.38, 0], size: [5.6, 4.9], az: -9, el: 7, fov: 21, wide: [0.57, 0.1, 0.98, 0.94], tall: [0.06, 0.1, 0.94, 0.6] },
    end: { at: [1.38, 2.82, 0.2], size: [6.7, 5.9], az: -11, el: 8, fov: 21, wide: [0.44, 0.08, 0.985, 0.915], tall: [0.03, 0.42, 0.97, 0.86] },
  };

  const mix = (a, b, t) => a + (b - a) * t;
  const ease = (t) => t * t * (3 - 2 * t);

  class Stage {
    // calm: no motion of its own, and the camera cuts from shot to shot.
    // slow: there is no graphics card, so draw as little as possible.
    constructor(canvas, { calm = false, intro = true, slow = false } = {}) {
      this.canvas = canvas; this.slow = slow; this.calm = calm = calm || slow;
      const r = (this.renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "high-performance" }));
      r.setClearColor(0, 0);
      r.toneMapping = T.NeutralToneMapping;
      r.shadowMap.enabled = true; r.shadowMap.type = T.PCFShadowMap;
      this.scene = new T.Scene();
      this.scene.environment = L.studio(r); this.scene.environmentIntensity = 0.85;
      L.lightGlass(r);
      this.camera = new T.PerspectiveCamera(22, 1, 0.5, 90);

      const key = (this.key = new T.DirectionalLight("#fff3ea", 2.2));
      key.castShadow = true; key.shadow.bias = -0.0004; key.shadow.normalBias = 0.012; key.shadow.radius = 3;
      Object.assign(key.shadow.camera, { left: -4.6, right: 4.6, top: 4.6, bottom: -4.6, near: 4, far: 26 });
      this.scene.add(key, key.target);

      this.beadLook = L.beadMaterial(); this.beadDepth = L.beadDepthMaterial();
      const swarm = (n) => { const s = new D.beads.Swarm(n, this.beadLook, this.beadDepth); return s; };

      // the still
      this.still = D.parts.still();
      this.still.add(D.parts.potScale(D.resting.levels));
      this.flowBeads = swarm(D.data.TOTAL); this.still.add(this.flowBeads.mesh);
      this.flow = new D.Flow(this.still, { pour: !intro || calm ? 0 : UPRIGHT.matches ? 1100 : 1450 });   // few enough to be quick about it
      // the rack
      this.rack = D.parts.rack(); this.rackBeads = swarm(D.data.TOTAL); this.rack.add(this.rackBeads.mesh);
      this.cut = new D.Cut(this.rack, this.rackBeads, this);
      // the batch
      this.batch = D.parts.batch(); this.bigBeads = swarm(D.resting.big.n); this.jarBeads = swarm(D.resting.jar.n);
      this.batch.big.add(this.bigBeads.mesh); this.batch.small.add(this.jarBeads.mesh);
      this.swarms = [this.flowBeads, this.rackBeads, this.bigBeads, this.jarBeads];
      this.fillBatch(0);
      this.sets = { still: this.still, rack: this.rack, batch: this.batch };
      for (const [name, set] of Object.entries(this.sets)) { set.table = L.floor(name); set.add(set.table); this.scene.add(set); }

      this.view = null; this.sway = [0, 0]; this.pointer = [0, 0];
      this.room = {};                                         // tighter windows than in SHOTS, worked out by the page from where its words end
      this.spout = 0;                                         // where on the page the beads pour from, in pixels, or 0 for above it
      this.lift = 0;                                          // moves the picture up with the page, as a share of its height
      this.turn = 0; this.spin = 0; this.spinSpeed = 0; this.held = false;   // the big bottle: turned by scrolling, spun by hand
      this.time = 0; this.debt = 0; this.frames = 0; this.shown = "";
      this.pace = []; this.up = -1.5; this.slowFor = 0; this.smoothFor = 0; this.best = 0;   // see watch
      r.shadowMap.autoUpdate = false;
      const modest = innerWidth < 760 || matchMedia("(pointer: coarse)").matches || (navigator.hardwareConcurrency ?? 8) <= 4;
      this.quality(slow ? 2 : modest ? 1 : 0);
      this.resize();
      this.moveCamera(0);
      this.ready = r.compileAsync(this.scene, this.camera).then(() => this.reflectInCopper());
    }

    // Level 0 is the full look; each step down draws less.
    quality(level) {
      this.level = level;
      const { ratio, shadow, detail } = [{ ratio: 2, shadow: 2048, detail: 6 }, { ratio: 1.6, shadow: 1024, detail: 4 }, { ratio: 1.15, shadow: 1024, detail: 3 }, { ratio: 0.85, shadow: 512, detail: 2 }][level];
      this.finest = detail;
      this.renderer.setPixelRatio(Math.min(devicePixelRatio || 1, ratio));
      const m = this.key.shadow;
      if (m.mapSize.x !== shadow) { m.mapSize.set(shadow, shadow); m.map?.dispose(); m.map = null; }
    }

    resize() {
      this.width = this.canvas.clientWidth || innerWidth; this.height = this.canvas.clientHeight || innerHeight;
      this.renderer.setSize(this.width, this.height, false);
      this.tall = UPRIGHT.matches;
    }

    // Take one picture of the surroundings from inside the helmet, so the copper reflects the real beads and coil.
    reflectInCopper() {
      const { scene, renderer, still } = this, hidden = [still.head, still.table].filter((o) => o.visible);
      for (const o of hidden) o.visible = false;
      this.rack.visible = this.batch.visible = false; this.still.visible = true;
      const before = scene.background, target = new T.WebGLCubeRenderTarget(this.slow ? 64 : 512, { type: T.HalfFloatType, generateMipmaps: false });
      scene.background = scene.environment;
      const cube = new T.CubeCamera(0.3, 60, target); cube.position.set(0.6, 3.7, 0);
      this.flow.draw(this.flowBeads);
      const tone = renderer.toneMapping; renderer.toneMapping = T.NoToneMapping;
      cube.update(renderer, scene);
      renderer.toneMapping = tone;
      const pmrem = new T.PMREMGenerator(renderer);
      still.materials.copper.envMap = pmrem.fromCubemap(target.texture).texture;
      pmrem.dispose(); target.dispose();
      scene.background = before;
      for (const o of hidden) o.visible = true;
    }

    // Show the other batch: the bottle goes round once, and changes its label and beads while its back is turned.
    pourBatch(k) {
      this.next = k; this.round = Math.round(this.spin / (2 * Math.PI)) * 2 * Math.PI;
      if (this.calm) this.fillBatch(k); else this.spinSpeed = 14;
    }

    // A bead for each request of batch k: the answered ones in the bottle, the rest in the jar. Both lie sorted from the bottom up.
    fillBatch(k) {
      const { resting, tintOf } = D.beads, { kept, wrong } = D.data.BATCHES[k];
      const bad = new Set(Array.from({ length: wrong }, (_, i) => Math.floor(((i + 0.5) * kept) / wrong)));
      const fill = (swarm, n, { pos, shade, hidden }, kind) => {
        swarm.begin();
        for (let i = 0; i < n; i++) if (!hidden(i)) swarm.add(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2], S.BEAD, tintOf(kind(i), i), shade, i * 4);
        swarm.end();
      };
      fill(this.bigBeads, kept, resting("big"), (i) => (bad.has(i) ? "wrong" : "routine"));
      fill(this.jarBeads, D.data.TOTAL - kept, resting("jar"), () => "hard");
      this.batch.label(k); this.next = null; this.shadowsOld = true; this.shown = "";
    }

    // Where the camera has to be for a shot, for the current window.
    frame(name) {
      const s = this.tall ? { ...SHOTS[name], ...SHOTS[name].upright } : SHOTS[name], aspect = this.width / this.height, t = Math.tan((s.fov * RAD) / 2);
      const [x0, y0, x1, y1] = Object.assign([...(this.tall ? s.tall : s.wide)], this.room[name]);
      if (s.reach) return this.fill(s, t, aspect, [x0, y0, x1, y1]);
      const d = Math.max(s.size[1] / (2 * t * (y1 - y0)), s.size[0] / (2 * t * aspect * (x1 - x0)));
      const middle = s.low ? y1 - s.size[1] / (4 * t * d) : (y0 + y1) / 2;      // low: stand on the bottom edge of the window
      return [...s.at, s.az, s.el, s.fov, Math.log(d), x0 + x1 - 1, 1 - middle * 2];
    }

    // The nearest place from where all corners of a thing land inside the window.
    fill({ at, reach: [low, high], az, el, fov }, t, aspect, [x0, y0, x1, y1]) {
      const a = az * RAD, e = el * RAD, corners = [];
      for (let i = 0; i < 8; i++) {
        const x = i & 1 ? high[0] : low[0], y = (i & 2 ? high[1] : low[1]) - at[1], z = i & 4 ? high[2] : low[2], out = x * Math.sin(a) + z * Math.cos(a);
        corners.push([x * Math.cos(a) - z * Math.sin(a), y * Math.cos(e) - out * Math.sin(e), y * Math.sin(e) + out * Math.cos(e)]);   // right, up, towards the camera
      }
      const span = (d) => {                                   // the corners on screen, from -1 to 1, seen from d away
        const xs = corners.map(([x, , c]) => x / ((d - c) * t * aspect)), ys = corners.map(([, y, c]) => y / ((d - c) * t));
        return [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
      };
      let near = 8, far = 200;
      for (let i = 0; i < 30; i++) { const d = (near + far) / 2, [l, r, b, u] = span(d); if (r - l > 2 * (x1 - x0) || u - b > 2 * (y1 - y0)) near = d; else far = d; }
      const [l, r, b, u] = span(far);
      return [...at, az, el, fov, Math.log(far), x0 + x1 - 1 - (l + r) / 2, 1 - y0 - y1 - (b + u) / 2];
    }

    // from, to: shot names; t: how far between them
    aim(from, to, t) { this.want = { from, to, t: ease(Math.max(0, Math.min(1, t))) }; }

    moveCamera(dt) {
      const { from, to, t } = this.want ?? { from: "hero", to: "hero", t: 0 };
      const a = this.frame(from), b = this.frame(to), goal = a.map((v, i) => mix(v, b[i], t));
      if (!this.view || this.calm) this.view = goal;
      else { const k = 1 - Math.exp(-dt * 7); this.view = this.view.map((v, i) => mix(v, goal[i], k)); }
      const k = 1 - Math.exp(-dt * 3), still = this.calm || this.flow.pouring;                    // the letters have to stay in line with the page
      this.sway = this.sway.map((v, i) => mix(v, still ? 0 : this.pointer[i], k));
      const [x, y, z, az0, el0, fov, ld, sx, sy] = this.view, drift = still ? 0 : Math.sin(this.time * 0.22) * 1.6;
      const az = (az0 + drift + this.sway[0] * 5) * RAD, el = (el0 + this.sway[1] * 2.5) * RAD, d = Math.exp(ld), c = this.camera;
      c.position.set(x + Math.sin(az) * Math.cos(el) * d, y + Math.sin(el) * d, z + Math.cos(az) * Math.cos(el) * d);
      c.lookAt(x, y, z);
      this.towards = [Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)];        // from the set to the viewer
      c.fov = fov; c.aspect = this.width / this.height; c.near = Math.max(0.5, d - 14); c.far = d + 40; c.updateProjectionMatrix();
      c.projectionMatrix.elements[8] = -sx; c.projectionMatrix.elements[9] = -sy - this.lift * 2;   // slide the picture to its part of the window
      c.projectionMatrixInverse.copy(c.projectionMatrix).invert();
      c.updateMatrixWorld();
      // round enough for their size on screen, and no rounder
      const radius = (S.BEAD * this.height * this.renderer.getPixelRatio()) / (2 * d * Math.tan((fov * RAD) / 2));
      const detail = Math.max(1, Math.min(this.finest, Math.ceil(Math.sqrt(radius * 25) / 5.5 - 1)));
      for (const s of this.swarms) s.detail(detail);
      this.sides ??= new T.Frustum(); this.sides.setFromProjectionMatrix((this.lens ??= new T.Matrix4()).multiplyMatrices(c.projectionMatrix, c.matrixWorldInverse));
      // only draw the part of the table in view, and point the light at it
      const near = (cx) => Math.abs(x - cx) < 15;
      this.still.visible = near(1.4); this.rack.visible = Math.abs(x - S.RACK.x) < 16; this.batch.visible = near(S.BATCH.x + 0.7);
      const lit = this.rack.visible && Math.abs(x - S.RACK.x) < 9 ? "rack" : this.batch.visible && x > 30 ? "batch" : "still";
      if (lit !== this.lit) {
        this.lit = lit;
        const [lx, ly, half] = { still: [1.4, 2.4, 4.6], rack: [S.RACK.x, 2, 8.4], batch: [S.BATCH.x + 0.8, 2, 4.2] }[lit], cam = this.key.shadow.camera;
        this.shadowsOld = true;
        this.key.target.position.set(lx, ly, 0); this.key.position.set(lx, ly, 0).addScaledVector(L.LIGHT, 14); this.key.target.updateMatrixWorld();
        cam.left = -half; cam.right = half; cam.top = half * (lit === "rack" ? 0.6 : 1); cam.bottom = -cam.top; cam.updateProjectionMatrix();
      }
    }

    // Whether a bead at this place can show up in the window.
    inView = (x, y, z) => {
      for (let i = 0; i < 4; i++) { const { normal: n, constant } = this.sides.planes[i]; if (n.x * x + n.y * y + n.z * z + constant < -0.35) return false; }
      return true;
    };

    // World ray under a pointer position given in page pixels.
    ray(px, py) {
      const at = new T.Vector2((px / this.width) * 2 - 1, 1 - (py / this.height) * 2), r = (this.caster ??= new T.Raycaster());
      r.setFromCamera(at, this.camera);
      return r.ray;
    }
    // Where a point of the scene is on the page, in window pixels.
    project(x, y, z) {
      const p = (this.probe ??= new T.Vector3()).set(x, y, z).project(this.camera);
      return [((p.x + 1) / 2) * this.width, ((1 - p.y) / 2) * this.height];
    }
    // How far along the rack a pointer position is.
    alongRack(px, py) {
      const { origin: o, direction: d } = this.ray(px, py);
      return o.x - (o.z / d.z) * d.x;
    }
    // Pointer moves over the pot push beads about.
    touch(px, py, dx, dy) {
      this.pointer = [(px / this.width) * 2 - 1, (py / this.height) * 2 - 1];
      if (!this.still.visible || this.calm) return;
      const ray = this.ray(px, py), pot = (this.potBall ??= new T.Sphere(new T.Vector3(0, 1.5, 0), 1.95));
      if (!ray.intersectsSphere(pot)) return;
      const right = new T.Vector3().setFromMatrixColumn(this.camera.matrixWorld, 0), up = new T.Vector3().setFromMatrixColumn(this.camera.matrixWorld, 1);
      const push = right.multiplyScalar(dx * 0.045).addScaledVector(up, -dy * 0.045).clampLength(0, 1.5).addScaledVector(ray.direction, 0.25);
      this.flow.stir = { origin: ray.origin.clone(), direction: ray.direction.clone(), push };
    }

    // The page covers the whole window: skip whatever was going on.
    rest() { this.view = null; this.flow.settle(); }

    // Moves everything on by dt seconds. Says whether there is anything new to draw.
    update(dt) {
      if (!this.flow.pouring) this.time += dt;
      this.frames++;
      this.moveCamera(dt);
      const f = this.flow;
      if (this.still.visible) {
        if (f.pouring) {
          const height = (py) => { const { origin: o, direction: d } = this.ray(this.project(0, 3, 0)[0], py); return o.y - (o.z / d.z) * d.y; };
          f.top = Math.max(6.2, height(0)); f.sky = this.spout ? height(this.spout) : f.top + 0.9;
        }
        if (!this.calm) { this.debt = Math.min(this.debt + dt, 0.05); while (this.debt >= 1 / 60) { f.step(1 / 60); this.debt -= 1 / 60; } }
        this.still.head.position.y = f.headLift * (f.top - 2.6);
        this.still.needle.rotation.z = -D.labels.dialAngle(Math.max(-0.03, Math.min(1.03, f.needle)));
        f.draw(this.flowBeads, this.inView, this.towards);
        if (f.pouring || this.frames % 2) this.shadowsOld = true;
      } else f.settle();                                      // whoever leaves during the pour finds it done
      if (this.rack.visible) { if (this.cut.fall > 0) this.shadowsOld = true; this.cut.update(dt, this.calm || (Math.abs(this.view[0] - S.RACK.x) < 1.5 && this.lift > -0.4), this.towards); }
      if (this.batch.visible) {
        if (!this.held) {                                     // coast, then ease back until the label faces you
          this.spin += this.spinSpeed * dt; this.spinSpeed *= Math.exp(-dt * 2.2);
          const front = Math.round(this.spin / (2 * Math.PI)) * 2 * Math.PI, calmed = Math.max(0, 1 - Math.abs(this.spinSpeed) / 1.2);
          this.spin += (front - this.spin) * (1 - Math.exp(-dt * 2.4 * calmed));
        }
        if (Math.abs(this.batch.big.rotation.y - this.turn - this.spin) > 1e-3) { this.batch.big.rotation.y = this.turn + this.spin; this.shadowsOld = true; }
        if (this.round !== undefined) { this.batch.small.rotation.y = this.spin - this.round; if (Math.abs(this.spinSpeed) < 0.01) { this.round = undefined; this.batch.small.rotation.y = 0; } }
        if (this.next != null && Math.cos(this.spin) < -0.7) this.fillBatch(this.next);
      }
      if (!this.calm) return true;
      const now = [...this.view, this.lift, this.width, this.height, this.level, this.cut.bladeX, this.cut.dirty, this.batch.big.rotation.y, this.still.table.visible, this.rack.table.visible, this.batch.table.visible].join();
      const news = now !== this.shown || (this.rack.visible && this.cut.dirty);
      this.shown = now;
      return news;
    }
    render() {
      this.renderer.shadowMap.needsUpdate = !!this.shadowsOld; this.shadowsOld = false;
      this.renderer.render(this.scene, this.camera);
    }

    // Draw less if this machine cannot keep up, and in the end hold still between shots. A page that has just opened is
    // busy with other things, so give it a moment, and try the better look once more when all has been smooth for a while.
    watch(dt) {
      if (this.calm || (this.up += dt) < 0) return;
      this.pace.push(dt);
      if (this.pace.length < 45 && this.pace.reduce((a, b) => a + b, 0) < 1.2) return;
      const usual = this.pace.sort((a, b) => a - b)[this.pace.length >> 1], { level } = this;
      this.pace = [];
      if (usual < 1 / 40) {
        this.slowFor = 0;
        if (level > this.best && ++this.smoothFor > 7) { this.best = level; this.change(level - 1); }    // best: do not try twice
        return;
      }
      this.smoothFor = 0;
      if (usual > 1 / 9 || (level === 3 && usual > 1 / 16)) this.holdStill();
      else if (level < 3 && (usual > 1 / 22 || ++this.slowFor > 1)) this.change(Math.min(3, level + (usual > 1 / 22 ? 2 : 1)));
    }
    change(level) { this.slowFor = this.smoothFor = 0; this.quality(level); this.resize(); }
    holdStill() {
      this.calm = true; this.flow.settle(); this.cut.fall = 0; this.cut.dirty = true;
      this.quality(2); this.resize();
    }
  }

  D.Stage = Stage; D.SHOTS = SHOTS;
})();
