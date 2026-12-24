"use strict";
// Bead physics: spheres that fall, stack and settle inside round vessels.
// Position-based, with sleeping, so a resting heap costs almost nothing. No rendering here.
(() => {
  const D = (globalThis.Distiller ??= {});
  const GRAVITY = 9, CELL = D.shapes.BEAD * 2;

  class Heap {
    // vessels: [{ x, z, cavity }], and a vessel with a lid can get a height for it: { lid }
    constructor(count, vessels) {
      this.count = count;
      this.pos = new Float32Array(count * 3);
      this.old = new Float32Array(count * 3);
      this.vel = new Float32Array(count * 3);
      this.size = new Float32Array(count).fill(D.shapes.BEAD);
      this.home = new Int8Array(count).fill(-1); // vessel index, or -1 when something else moves the bead
      this.rest = new Float32Array(count * 3); // where the bead was when it last really moved
      this.still = new Uint8Array(count); // steps spent near that spot
      this.awake = new Uint8Array(count);
      this.shade = new Float32Array(count * 4).fill(0); // which way neighbours crowd in (xyz) and how much (w)
      this.crowdAbove = new Uint8Array(count);
      this.vessels = vessels.map((v) => {
        const reach = Math.max(...v.cavity.table) + CELL;
        return { ...v, reach, nx: Math.ceil((reach * 2) / CELL) + 1, ny: Math.ceil((v.cavity.y1 + 2.5 - v.cavity.y0) / CELL) + 2 };
      });
      let cells = 0;
      for (const v of this.vessels) { v.base = cells; cells += v.nx * v.nx * v.ny; }
      this.start = new Int32Array(cells + 1);
      this.cellOf = new Int32Array(count).fill(-1);
      this.order = new Int32Array(count);
      this.friction = 0.3;                                    // grip between beads
      this.rub = 0.93;                                        // speed kept per step while touching something
      this.leap = 9;                                          // top speed upwards. Beads packed in a hurry spring apart, and this keeps them in
    }

    put(i, vessel, x, y, z, vx = 0, vy = 0, vz = 0) {
      const k = i * 3;
      this.pos[k] = x; this.pos[k + 1] = y; this.pos[k + 2] = z;
      this.vel[k] = vx; this.vel[k + 1] = vy; this.vel[k + 2] = vz;
      this.home[i] = vessel; this.awake[i] = 1; this.still[i] = 0;
    }
    take(i) { this.home[i] = -1; this.wakeNear(i, 0.3); }
    wake(i) { this.awake[i] = 1; this.still[i] = 0; }
    wakeNear(i, reach) {
      const p = this.pos, x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2], r2 = reach * reach;
      for (let j = 0; j < this.count; j++) {
        if (this.home[j] < 0) continue;
        const dx = p[j * 3] - x, dy = p[j * 3 + 1] - y, dz = p[j * 3 + 2] - z;
        if (dx * dx + dy * dy + dz * dz < r2) this.wake(j);
      }
    }

    // Counting sort of beads into cells, so neighbours are next to each other in memory.
    sort() {
      const { start, cellOf, order, pos, home, count } = this;
      start.fill(0);
      for (let i = 0; i < count; i++) {
        const v = this.vessels[home[i]];
        if (!v) { cellOf[i] = -1; continue; }
        const k = i * 3, n = v.nx;
        const cx = Math.max(0, Math.min(n - 1, ((pos[k] - v.x + v.reach) / CELL) | 0));
        const cy = Math.max(0, Math.min(v.ny - 1, ((pos[k + 1] - v.cavity.y0) / CELL + 1) | 0));
        const cz = Math.max(0, Math.min(n - 1, ((pos[k + 2] - v.z + v.reach) / CELL) | 0));
        const c = v.base + (cy * n + cz) * n + cx;
        cellOf[i] = c; start[c + 1]++;
      }
      for (let c = 0; c < start.length - 1; c++) start[c + 1] += start[c];
      this.fill ??= new Int32Array(start.length);
      this.fill.set(start);
      for (let i = 0; i < count; i++) if (cellOf[i] >= 0) order[this.fill[cellOf[i]]++] = i;
      this.live = start[start.length - 1];
    }

    // Calls fn(i, j) once for every pair of beads in touching cells.
    pairs(fn) {
      const { start, cellOf, order } = this;
      for (let a = 0; a < this.live; a++) {
        const i = order[a], c = cellOf[i], v = this.vessels[this.home[i]], n = v.nx, nn = n * n;
        for (let b = a + 1; b < start[c + 1]; b++) fn(i, order[b]);
        const last = v.base + nn * v.ny;
        for (let s = 0; s < 13; s++) {
          const o = c + (s === 0 ? 1 : s < 4 ? n + s - 2 : nn + ((((s - 4) / 3) | 0) - 1) * n + ((s - 4) % 3) - 1);
          if (o < v.base || o >= last) continue;
          for (let b = start[o]; b < start[o + 1]; b++) fn(i, order[b]);
        }
      }
    }

    // The same, but only for pairs with an awake bead in them. Cheaper when most of the heap is asleep.
    awakePairs(fn) {
      const { start, cellOf, order, awake, home, count } = this;
      for (let i = 0; i < count; i++) {
        if (!awake[i] || cellOf[i] < 0) continue;
        const v = this.vessels[home[i]], n = v.nx, nn = n * n, last = v.base + nn * v.ny, c = cellOf[i];
        for (let y = -nn; y <= nn; y += nn) for (let z = -n; z <= n; z += n) {
          const row = c + y + z - 1;                          // three cells side by side sit next to each other in memory
          if (row + 3 <= v.base || row >= last) continue;
          for (let b = start[Math.max(row, v.base)], end = start[Math.min(row + 3, last)]; b < end; b++) {
            const j = order[b];
            if (j !== i && (!awake[j] || j > i)) fn(i, j);
          }
        }
      }
    }

    walls(i, k) {
      const v = this.vessels[this.home[i]], c = v.cavity, p = this.pos;
      const slack = D.shapes.BEAD - this.size[i];
      if (p[k + 1] < c.y0 - slack) p[k + 1] = c.y0 - slack;
      if (p[k + 1] > v.lid) p[k + 1] = v.lid;
      const f = Math.max(0, Math.min(c.n, ((p[k + 1] - c.y0) / (c.y1 - c.y0)) * c.n)), a = f | 0, b = Math.min(c.n, a + 1), t = f - a;
      const max = c.table[a] * (1 - t) + c.table[b] * t + slack;
      const dx = p[k] - v.x, dz = p[k + 2] - v.z, rho = Math.sqrt(dx * dx + dz * dz);
      if (rho <= max || rho === 0) return false;
      // push along the wall's normal
      const slope = Math.max(-3, Math.min(3, c.lean[a])), over = (rho - max) / (1 + slope * slope);
      p[k] -= (dx / rho) * over; p[k + 2] -= (dz / rho) * over;
      p[k + 1] += slope * over;
      return true;
    }

    step(dt, rounds = 3) {
      const { pos, old, vel, size, awake, still, rest, home, count, friction } = this;
      let busy = 0;
      for (let i = 0; i < count; i++) {
        const k = i * 3;
        if (awake[i]) busy++;
        if (home[i] < 0 || !awake[i]) { if (home[i] >= 0) { old[k] = pos[k]; old[k + 1] = pos[k + 1]; old[k + 2] = pos[k + 2]; } continue; }
        vel[k + 1] -= GRAVITY * dt;
        for (let a = 0; a < 3; a++) {
          vel[k + a] = Math.max(-9, Math.min(a === 1 ? this.leap : 9, vel[k + a] * 0.997));
          old[k + a] = pos[k + a];
          pos[k + a] += vel[k + a] * dt;
        }
      }
      this.sort();
      const touch = (this.touch ??= new Uint8Array(count)).fill(0);
      const solve = (i, j) => {
        const wi = awake[i], wj = awake[j];
        if (!wi && !wj) return;
        const a = i * 3, b = j * 3, dx = pos[a] - pos[b], dy = pos[a + 1] - pos[b + 1], dz = pos[a + 2] - pos[b + 2];
        const gap = size[i] + size[j], d2 = dx * dx + dy * dy + dz * dz;
        if (d2 >= gap * gap || d2 === 0) return;
        const d = Math.sqrt(d2), over = (gap - d) / d;
        touch[i] = touch[j] = 1;
        // a sleeper only wakes for a real push
        if (!wi && over * d > 0.012) this.wake(i);
        if (!wj && over * d > 0.012) this.wake(j);
        const si = awake[i] ? (awake[j] ? 0.5 : 1) : 0, sj = awake[j] ? (awake[i] ? 0.5 : 1) : 0;
        pos[a] += dx * over * si; pos[a + 1] += dy * over * si; pos[a + 2] += dz * over * si;
        pos[b] -= dx * over * sj; pos[b + 1] -= dy * over * sj; pos[b + 2] -= dz * over * sj;
        // friction: cancel part of the sideways slip since the last step
        const sx = pos[a] - old[a] - pos[b] + old[b], sy = pos[a + 1] - old[a + 1] - pos[b + 1] + old[b + 1], sz = pos[a + 2] - old[a + 2] - pos[b + 2] + old[b + 2];
        const into = (sx * dx + sy * dy + sz * dz) / d2, tx = sx - dx * into, ty = sy - dy * into, tz = sz - dz * into;
        const slip = Math.sqrt(tx * tx + ty * ty + tz * tz);
        if (slip < 1e-6) return;
        const grip = Math.min(1, (over * d * friction) / slip);
        pos[a] -= tx * grip * si; pos[a + 1] -= ty * grip * si; pos[a + 2] -= tz * grip * si;
        pos[b] += tx * grip * sj; pos[b + 1] += ty * grip * sj; pos[b + 2] += tz * grip * sj;
      };
      this.busy = busy;
      for (let r = 0; r < rounds; r++) {
        if (busy > count * 0.4) this.pairs(solve); else this.awakePairs(solve);
        for (let i = 0; i < count; i++) if (home[i] >= 0 && awake[i] && this.walls(i, i * 3)) touch[i] = 1;
      }
      for (let i = 0; i < count; i++) {
        if (home[i] < 0 || !awake[i]) continue;
        const k = i * 3, rub = touch[i] ? this.rub : 1;
        let moved = 0;
        for (let a = 0; a < 3; a++) {
          vel[k + a] = ((pos[k + a] - old[k + a]) / dt) * rub;
          const d = pos[k + a] - rest[k + a];
          moved += d * d;
        }
        if (moved > 0.0004 || !touch[i]) { still[i] = 0; rest[k] = pos[k]; rest[k + 1] = pos[k + 1]; rest[k + 2] = pos[k + 2]; }
        else if (++still[i] > 40) { awake[i] = 0; vel[k] = vel[k + 1] = vel[k + 2] = 0; }
      }
    }

    // How enclosed each bead is, and from which side. The shader turns this into soft contact shade.
    // every: spread the work, so that each call handles the awake beads and one in every n of the rest.
    crowd(ease = 1, every = 1) {
      const { count, awake, home } = this, turn = (this.turn = ((this.turn ?? 0) + 1) % every);
      for (let i = 0; i < count; i++) if (home[i] >= 0 && (i % every === turn || (awake[i] && every > 4))) this.crowdAt(i, ease);
    }
    crowdAt(i, ease) {
      const { pos, shade, start, cellOf, order } = this, c = cellOf[i];
      if (c === undefined || c < 0) return;
      const v = this.vessels[this.home[i]], n = v.nx, nn = n * n, last = v.base + nn * v.ny, reach = CELL * 1.42;
      const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
      let sx = 0, sy = 0, sz = 0, sum = 0, above = 0;
      for (let ly = -nn; ly <= nn; ly += nn) for (let lz = -n; lz <= n; lz += n) {
        const row = c + ly + lz - 1;
        if (row + 3 <= v.base || row >= last) continue;
        for (let b = start[Math.max(row, v.base)], end = start[Math.min(row + 3, last)]; b < end; b++) {
          const j = order[b] * 3, dx = pos[j] - x, dy = pos[j + 1] - y, dz = pos[j + 2] - z, d = Math.sqrt(dx * dx + dy * dy + dz * dz);
          if (d >= reach || d === 0) continue;
          const w = d < CELL ? 1 : (reach - d) / (reach - CELL);
          sx += (dx / d) * w; sy += (dy / d) * w; sz += (dz / d) * w; sum += w;
          if (dy > CELL * 0.45) above++;
        }
      }
      const q = i * 4;
      shade[q] += (sx / 12 - shade[q]) * ease; shade[q + 1] += (sy / 12 - shade[q + 1]) * ease;
      shade[q + 2] += (sz / 12 - shade[q + 2]) * ease; shade[q + 3] += (sum / 12 - shade[q + 3]) * ease;
      this.crowdAbove[i] = above;
    }
  }

  D.Heap = Heap;
})();
