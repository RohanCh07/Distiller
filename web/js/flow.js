"use strict";
// The still at work. Beads simmer in the pot, rise into the helmet, run down the coil and get a
// confidence reading at the gate. Sure ones drop into the bottle, unsure ones roll back to the pot.
(() => {
  const D = (globalThis.Distiller ??= {});
  const S = D.shapes, { resting, tintOf } = D.beads;

  const POT = 0, BOTTLE = 1;                                  // vessels
  const LID = 3;                                              // no bead gets above this once the helmet is on
  const SIT = 0, RISE = 1, WAIT = 2, COIL = 3, GATE = 4, BACK = 5, GROW = 6, SHRINK = 7, POUR = 8, SPELL = 9; // what a bead is doing
  const EVERY = 0.95;       // seconds between beads at the gate
  const SPEED = 0.55;       // along the coil, units per second
  const READING = 0.5;      // seconds a bead spends under the dial
  const BOTTLE_FULL = 52;
  const rand = (a, b) => a + Math.random() * (b - a);

  const length = (points) => (points.length - 1) * 0.03;      // paths are sampled every 0.03
  function along(points, s, out) {
    const f = Math.max(0, Math.min(points.length - 1.001, s / 0.03)), i = f | 0, t = f - i, a = points[i], b = points[i + 1];
    out[0] = a[0] + (b[0] - a[0]) * t; out[1] = a[1] + (b[1] - a[1]) * t; out[2] = a[2] + (b[2] - a[2]) * t;
    return out;
  }
  const COIL_LENGTH = length(S.COIL_PATH), BACK_LENGTH = length(S.RETURN);

  class Flow {
    // pour: how many beads fall in from above at the start, 0 for a still already at work
    constructor(still, { pour = 0 } = {}) {
      const { TOTAL, PICK } = D.data;
      this.still = still;
      this.total = TOTAL;
      this.heap = new D.Heap(TOTAL, [
        { x: 0, z: 0, cavity: S.cavity(S.POT.outer, S.POT.wall) },
        { x: S.BOTTLE.x, z: S.BOTTLE.z, cavity: S.cavity(S.BOTTLE.outer, S.BOTTLE.wall) },
      ]);
      this.job = new Uint8Array(TOTAL);
      this.time = new Float32Array(TOTAL);
      this.from = new Float32Array(TOTAL * 3);
      this.scale = new Float32Array(TOTAL).fill(1);
      this.hard = new Uint8Array(TOTAL);
      // the same share of hard requests as in the test: 176 of 1,959, shuffled
      const deck = Array.from({ length: TOTAL }, (_, i) => i);
      let seed = 41; const next = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
      for (let i = TOTAL - 1; i > 0; i--) { const j = Math.floor(next() * (i + 1)); [deck[i], deck[j]] = [deck[j], deck[i]]; }
      for (let i = 0; i < TOTAL - PICK.kept; i++) this.hard[deck[i]] = 1;

      this.clock = 0; this.tick = 0; this.picks = 0; this.rush = 1; this.heat = 0; this.frame = 0;
      this.needle = 0.5; this.needleTo = 0.5; this.needleSpeed = 0;
      this.stir = null; this.strain = 0; this.light = false;
      this.headLift = 0; this.running = true;                 // headLift: 1 = helmet out of sight, 0 = on the pot
      this.sky = this.top = 7;                                // how high the pour starts, and the top edge of the window, where the helmet waits
      this.place(pour);
    }

    place(pour) {
      const { heap, job } = this, bottle = resting("bottle"), pot = resting("pot");
      heap.vessels[POT].lid = pour ? Infinity : LID;
      let i = 0;
      // the bottle only ever holds sure ones
      const sure = [], rest = [];
      for (let k = 0; k < this.total; k++) (sure.length < bottle.n && !this.hard[k] ? sure : rest).push(k);
      for (; i < bottle.n; i++) this.sit(sure[i], BOTTLE, bottle, i, S.BOTTLE.x, S.BOTTLE.z);
      if (pour) {
        const early = Math.max(0, rest.length - pour), low = Array.from({ length: pot.n }, (_, k) => k).sort((a, b) => pot.pos[a * 3 + 1] - pot.pos[b * 3 + 1]);
        for (i = 0; i < early; i++) this.sit(rest[i], POT, pot, low[i], 0, 0);
        this.pouring = rest.slice(early); this.poured = 0; this.running = false; this.headLift = 1;
        for (const k of this.pouring) { job[k] = POUR; this.scale[k] = 0; }
        heap.sort(); heap.crowd(1);
        heap.friction = 0.03; heap.rub = 0.997; heap.leap = 0.8;   // slippery, so they run through the neck, and no splashing back out
        return;
      }
      for (i = 0; i < pot.n; i++) this.sit(rest[i], POT, pot, i, 0, 0);
      // what is left is already on its way down the coil
      const left = rest.slice(pot.n), gap = SPEED * EVERY;
      left.forEach((k, n) => { job[k] = COIL; this.time[k] = COIL_LENGTH - 0.3 - n * gap; if (this.time[k] < 0) { job[k] = WAIT; this.scale[k] = 0; } });
      heap.sort(); heap.crowd(1);
    }
    // The beads that will be poured first spell a word: at holds places for them, nearest first. Then they jump into the pot.
    spell(at) {
      const { pouring, job, time, scale, from } = this, xs = at.map(([x]) => x), x0 = Math.min(...xs), wide = Math.max(...xs) - x0;
      this.high = new Float32Array(this.total);
      pouring.forEach((k, i) => {
        const [x, y, z] = at[i % at.length];
        from[k * 3] = x; from[k * 3 + 1] = y; from[k * 3 + 2] = z;
        job[k] = SPELL; scale[k] = i < at.length ? 1 : 0;       // more beads than places: the rest come out from behind
        this.high[k] = Math.max(rand(4.5, 5.35), y + rand(0.15, 0.6));   // the top of its jump, above the tallest letter
        time[k] = -0.5 - ((x - x0) / wide) * 0.75 - Math.random() * 0.55;                    // seconds until it jumps
      });
      this.spelt = true;
    }
    hurry() { if (this.spelt) for (const k of this.pouring ?? []) if (this.job[k] === SPELL) this.time[k] = Math.max(this.time[k], rand(-0.9, 0)); }   // someone scrolls on: jump now, but not all at once, or they jam in the neck

    sit(k, vessel, baked, i, x, z) {
      const { heap } = this;
      heap.put(k, vessel, baked.pos[i * 3] + x, baked.pos[i * 3 + 1], baked.pos[i * 3 + 2] + z);
      heap.awake[k] = 0; this.job[k] = SIT;
      for (let a = 0; a < 3; a++) heap.rest[k * 3 + a] = heap.pos[k * 3 + a];
    }

    // One step of a sixtieth of a second.
    step(dt) {
      this.clock += dt; this.frame++;
      if (this.pouring) this.pourStep(dt);
      if (this.running) this.runStep(dt);
      this.stirStep();
      if (!this.pouring && !(this.clock < this.busyUntil)) { this.heap.leap = 9; this.heap.step(dt, 4); }
      else if (this.light) this.heap.step(dt);
      else {                                                  // half steps while everything moves, unless this machine is too slow for them
        const began = performance.now();
        this.heap.step(dt / 2); this.heap.step(dt / 2);
        if (performance.now() - began > 7 && ++this.strain > 8) this.light = true;
      }
      this.heap.crowd(0.4, this.heap.busy > 900 ? 3 : 10);
      // the needle is a damped spring
      this.needleSpeed += ((this.needleTo - this.needle) * 190 - this.needleSpeed * 17) * dt;
      this.needle += this.needleSpeed * dt;
    }

    // Out of the letters, over the rim and down through the neck. They only start to push each other once they are in.
    jumpStep(dt) {
      const { heap, pouring, job, time, scale, from, high } = this, p = heap.pos, G = 27, INSIDE = 2.5;
      for (const k of pouring) {
        const i = k * 3;
        if (job[k] !== SPELL) continue;
        const t = (time[k] += dt);
        if (t <= 0) { p[i] = from[i]; p[i + 1] = from[i + 1]; p[i + 2] = from[i + 2]; continue; }
        const up = Math.sqrt(2 * G * (high[k] - from[i + 1])), down = Math.sqrt(2 * G * (high[k] - INSIDE)), far = (up + down) / G;
        const a = k * 2.4, r = Math.sqrt((k * 0.618) % 1) * 0.75, x = Math.cos(a) * r, z = Math.sin(a) * r, on = Math.min(1, t / far), across = Math.min(1, on * 1.14);
        if (on === 1) { heap.put(k, POT, x, INSIDE, z, x * 1.5, -down * 0.7, z * 1.5); job[k] = SIT; scale[k] = 1; this.poured++; continue; }
        p[i] = from[i] + (x - from[i]) * across; p[i + 1] = from[i + 1] + up * t - (G / 2) * t * t; p[i + 2] = from[i + 2] + (z - from[i + 2]) * across;
        scale[k] = Math.max(scale[k], Math.min(1, t * 8));
      }
    }

    pourStep(dt) {
      const { heap, pouring } = this, p = heap.pos, due = this.spelt ? 0 : Math.min(pouring.length, Math.floor((this.clock - 0.1) * 1200));
      if (this.spelt) this.jumpStep(dt);
      for (; this.poured < due; this.poured++) {
        const k = pouring[this.poured], a = Math.random() * 6.283, r = Math.sqrt(Math.random()) * 0.7;
        heap.put(k, POT, Math.cos(a) * r, this.sky + rand(-0.7, 0.7), Math.sin(a) * r, 0, -9, 0);
        this.job[k] = SIT; this.scale[k] = 0.1;
      }
      if (!this.spelt) for (const k of pouring) if (this.scale[k] > 0 && this.scale[k] < 1) this.scale[k] = Math.min(1, this.scale[k] + dt * 12);
      if (!this.lidAt) {                                      // the helmet waits until the last beads are in
        let outside = this.poured < pouring.length ? 99 : 0;
        if (!outside) for (const k of pouring) if (p[k * 3 + 1] > 2.95) outside++;
        if (outside > 6) return;
        this.lidAt = this.clock;
      }
      const t = (this.clock - this.lidAt) / 0.62;
      if (t < 1) { this.headLift = 1 - t * t; return; }
      if (!this.running) {                                    // it lands: everything on top jumps, and the still starts
        this.running = true; this.rush = 7;
        heap.friction = 0.3; heap.rub = 0.93; heap.leap = 1.3; heap.vessels[POT].lid = LID;
        for (const i of pouring) {
          if (p[i * 3 + 1] > LID - 0.25) { heap.take(i); this.job[i] = WAIT; this.scale[i] = 0; }                  // caught under the helmet: on to the coil with it
          else if (heap.home[i] === POT && heap.crowdAbove[i] === 0) { heap.vel[i * 3 + 1] += rand(0.3, 1.3); heap.wake(i); }
        }
      }
      const hop = Math.min(1, (t - 1) / 0.45);
      this.headLift = 0.014 * Math.sin(hop * Math.PI);
      if (hop === 1) { this.pouring = null; this.headLift = 0; this.busyUntil = this.clock + 1.2; }
    }

    runStep(dt) {
      const { heap, job, time, scale } = this, p = heap.pos;
      this.rush += (1 - this.rush) * dt * 0.42;               // starts fast, eases into a slow drip
      const pace = SPEED * this.rush;
      this.simmer(dt);

      this.tick += dt * this.rush;
      if (this.tick >= EVERY) { this.tick -= EVERY; this.release(); this.lift(); }

      let bottled = 0;
      for (let i = 0; i < this.total; i++) {
        const k = i * 3;
        switch (job[i]) {
          case SIT: if (heap.home[i] === BOTTLE) bottled++; break;
          case RISE: {
            time[i] += dt * Math.min(2.2, this.rush) / 1.25;
            const t = Math.min(1, time[i]), up = t * t * (1.6 - 0.6 * t), turn = t * 2.6 + i, wide = 1 - t * t * t;
            p[k] = this.from[k] * wide + Math.cos(turn) * 0.09 * Math.sin(t * 3.14);
            p[k + 1] = this.from[k + 1] + (3.35 - this.from[k + 1]) * up;
            p[k + 2] = this.from[k + 2] * wide + Math.sin(turn) * 0.09 * Math.sin(t * 3.14);
            if (t >= 1) { job[i] = WAIT; scale[i] = 0; }
            break;
          }
          case COIL: {
            time[i] += pace * dt;
            if (time[i] >= COIL_LENGTH) { job[i] = GATE; time[i] = 0; this.read(i); }
            break;
          }
          case GATE: {
            time[i] += dt * Math.min(2, this.rush);
            if (time[i] < READING) break;
            time[i] = 0; scale[i] = 1;
            if (this.hard[i]) job[i] = BACK;
            else { heap.put(i, BOTTLE, S.GATE.x + rand(-0.01, 0.01), S.GATE.y - 0.5, S.GATE.z + rand(-0.01, 0.01), 0, -0.4, 0); job[i] = SIT; }
            break;
          }
          case BACK: {
            time[i] += 1.15 * dt;
            if (time[i] < BACK_LENGTH) break;
            const e = S.RETURN.at(-1), b = S.RETURN.at(-6), d = S.v3.norm(S.v3.sub(e, b));
            heap.put(i, POT, ...e, d[0] * 1.1, d[1] * 1.1, d[2] * 1.1); job[i] = SIT;
            break;
          }
          case GROW: {
            time[i] += dt / 1.8;
            const t = Math.min(1, time[i]);
            heap.size[i] = S.BEAD * t; scale[i] = t; heap.wake(i);
            if (t >= 1) { heap.size[i] = S.BEAD; job[i] = SIT; }
            break;
          }
          case SHRINK: {
            time[i] += dt / 0.9;
            const t = Math.max(0, 1 - time[i]);
            heap.size[i] = S.BEAD * t; scale[i] = t;
            if (this.frame % 6 === 0) heap.wakeNear(i, 0.3);
            if (t <= 0) {                                       // same request, back in the queue
              const a = Math.random() * 6.283, r = rand(0.1, 0.8);
              heap.put(i, POT, Math.cos(a) * r, rand(0.6, 0.95), Math.sin(a) * r); job[i] = GROW; time[i] = 0; heap.size[i] = 0.001;
            }
            break;
          }
        }
      }
      if (bottled > BOTTLE_FULL) this.sink();
    }

    // Beads on top of the heap hop now and then, more when the heat is up.
    simmer(dt) {
      const { heap } = this, hops = dt * (9 + this.heat * 90);
      for (let n = Math.floor(hops) + (Math.random() < hops % 1 ? 1 : 0); n > 0; n--) {
        const i = (Math.random() * this.total) | 0;
        if (heap.home[i] !== POT || this.job[i] !== SIT || heap.crowdAbove[i] > 0) continue;
        heap.vel[i * 3 + 1] = rand(0.5, 1.3 + this.heat * 1.3); heap.vel[i * 3] += rand(-0.25, 0.25); heap.vel[i * 3 + 2] += rand(-0.25, 0.25);
        heap.wake(i);
      }
    }

    // Take one bead off the top of the heap and send it up.
    lift() {
      const { heap } = this, p = heap.pos, wantHard = this.picks++ % 11 === 2;
      let best = -1, score = -1e9;
      for (let n = 0; n < this.total; n++) {
        if (heap.home[n] !== POT || this.job[n] !== SIT || heap.crowdAbove[n] > 0) continue;
        const s = p[n * 3 + 1] - 0.5 * Math.hypot(p[n * 3], p[n * 3 + 2]) + Math.random() * 0.5 + (this.hard[n] === +wantHard ? 2 : 0);
        if (s > score) { score = s; best = n; }
      }
      if (best < 0) return;
      heap.take(best);
      this.job[best] = RISE; this.time[best] = 0;
      for (let a = 0; a < 3; a++) this.from[best * 3 + a] = p[best * 3 + a];
    }
    // The next bead waiting in the arm enters the coil.
    release() {
      const i = this.job.indexOf(WAIT);
      if (i < 0) return;
      this.job[i] = COIL; this.time[i] = 0; this.scale[i] = 1;
    }
    // The bottle never overflows: a hidden bead in the middle melts away.
    sink() {
      const { heap } = this, p = heap.pos;
      let best = -1, near = 1e9;
      for (let i = 0; i < this.total; i++) {
        if (this.job[i] === SHRINK) return;
        if (heap.home[i] !== BOTTLE) continue;
        const d = Math.hypot(p[i * 3] - S.BOTTLE.x, p[i * 3 + 1] - 0.62, p[i * 3 + 2] - S.BOTTLE.z);
        if (d < near) { near = d; best = i; }
      }
      if (best >= 0) { this.job[best] = SHRINK; this.time[best] = 0; }
    }
    // Swing the needle to a confidence drawn from the run's own curve.
    read(i) {
      const { CURVE, PICK, TOTAL } = D.data, cut = PICK.kept / TOTAL, share = this.hard[i] ? rand(cut + 0.004, 0.985) : rand(0.2, cut - 0.004);
      let k = 1;
      while (k < CURVE.length - 1 && CURVE[k][0] < share) k++;
      const [s0, , c0] = CURVE[k - 1], [s1, , c1] = CURVE[k];
      this.needleTo = c0 + ((c1 - c0) * (share - s0)) / (s1 - s0);
      this.lastRead = { hard: !!this.hard[i], value: this.needleTo };
    }

    // stir: { origin, direction, push } in world space, set by the pointer
    stirStep() {
      const s = this.stir;
      if (!s) return;
      this.stir = null;
      const { heap } = this, p = heap.pos, o = s.origin, d = s.direction, reach = 0.42;
      for (let i = 0; i < this.total; i++) {
        if (heap.home[i] !== POT || this.job[i] !== SIT) continue;
        const k = i * 3, x = p[k] - o.x, y = p[k + 1] - o.y, z = p[k + 2] - o.z, t = x * d.x + y * d.y + z * d.z;
        const ex = x - d.x * t, ey = y - d.y * t, ez = z - d.z * t, off = Math.sqrt(ex * ex + ey * ey + ez * ez);
        if (off > reach || p[k] * d.x + p[k + 2] * d.z > 0.4) continue;   // only the side that faces you
        const w = 1 - off / reach;
        heap.vel[k] += s.push.x * w; heap.vel[k + 1] += s.push.y * w + 0.25 * w; heap.vel[k + 2] += s.push.z * w;
        heap.wake(i);
      }
    }

    get filled() { return this.pouring ? this.poured / this.pouring.length : 1; }

    // Drop the pour and show the still at work.
    settle() {
      if (!this.pouring) return;
      this.spelt = false;
      Object.assign(this.heap, { friction: 0.3, rub: 0.93, leap: 9 });
      this.heap.home.fill(-1); this.scale.fill(1); this.time.fill(0);
      this.pouring = null; this.headLift = 0; this.running = true; this.rush = 1;
      this.place(0);
    }

    // Hand every bead that can show up in the window to the swarm.
    draw(swarm, inView = () => true, viewer) {
      const { heap, job, time, scale } = this, p = heap.pos, spot = [0, 0, 0], C = S.COIL;
      swarm.begin();
      for (let i = 0; i < this.total; i++) {
        const s = scale[i] * S.BEAD, k = i * 3;
        if (s < 0.002) continue;
        const color = tintOf(this.hard[i] ? "hard" : "routine", i);
        if (job[i] === COIL) {
          along(S.COIL_PATH, time[i], spot);
          if (!inView(spot[0], spot[1], spot[2])) continue;
          const dx = spot[0] - C.x, dz = spot[2] - C.z, l = Math.hypot(dx, dz) || 1, ride = 0.034;   // rides low and to the outside of the pipe
          swarm.add(spot[0] + (dx / l) * ride * 0.6, spot[1] - ride * 0.8, spot[2] + (dz / l) * ride * 0.6, s, color, null);
        } else if (job[i] === BACK) {
          along(S.RETURN, time[i], spot);
          swarm.add(spot[0], spot[1] - 0.03, spot[2], s, color, null);
        } else if (job[i] !== GATE && inView(p[k], p[k + 1], p[k + 2])) swarm.add(p[k], p[k + 1], p[k + 2], s, color, job[i] === RISE || job[i] === SPELL ? null : heap.shade, i * 4);
      }
      swarm.end(viewer);
    }
  }

  D.Flow = Flow;
})();
