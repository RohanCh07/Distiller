"use strict";
// The rack: every test request in line from least to most sure, and a blade to split them.
(() => {
  const D = (globalThis.Distiller ??= {});
  const S = D.shapes, { resting, tintOf } = D.beads;

  class Cut {
    constructor(rack, swarm) {
      Object.assign(this, { rack, swarm });
      const { TOTAL, wrong, pickRank } = D.data, { n, pos, shade } = resting("rack"), R = S.RACK;
      this.n = n;
      this.home = new Float32Array(n * 3);
      this.on = new Float32Array(n);        // 0 = sent to the big model, 1 = answered by the small one
      this.hop = new Float32Array(n);       // seconds left in a colour change
      this.answered = Array.from({ length: n }, (_, i) => tintOf(wrong[i] ? "wrong" : "routine", i));
      this.passed = Array.from({ length: n }, (_, i) => tintOf("hard", i));
      this.shade = shade;
      this.fromY = pos;
      for (let i = 0; i < n; i++) {
        this.home[i * 3] = pos[i * 3] + R.tubeX(Math.floor(i / R.perTube)); this.home[i * 3 + 1] = pos[i * 3 + 1]; this.home[i * 3 + 2] = pos[i * 3 + 2];
        this.on[i] = i >= pickRank ? 1 : 0;
      }
      this.rank = this.shown = pickRank;
      this.color = this.answered[0].clone();
      this.bladeX = this.xOf(pickRank);
      this.fall = 1.6;                      // seconds left of the beads dropping into the tubes, the first time you get here
      this.dirty = true;
    }
    // Rank to a place along the rack and back. The blade moves smoothly through a tube.
    xOf(rank) { const R = S.RACK, f = rank / R.perTube; return R.tubeX(0) + (f - 0.5) * R.gap; }
    rankAt(x) { const R = S.RACK; return D.data.at(((x - R.tubeX(0)) / R.gap + 0.5) * R.perTube).rank; }

    set(rank) { this.rank = rank; this.dirty = true; }

    get landed() { return this.fall <= 0; }

    // here: the camera has arrived
    update(dt, here = true, viewer) {
      const { swarm, home, on, hop, n } = this, k = 1 - Math.exp(-dt * 16);
      const goal = this.xOf(this.rank);
      this.bladeX += (goal - this.bladeX) * k;
      if (Math.abs(goal - this.bladeX) > 1e-4) this.dirty = true;
      this.rack.blade.position.x = this.bladeX;
      this.shown += (this.rank - this.shown) * k;
      if (this.fall > 0 && here) { this.fall -= dt; this.dirty = true; }
      if (!this.dirty) return;
      let moving = this.fall > 0 || Math.abs(goal - this.bladeX) > 1e-4;
      const c = this.color, edge = Math.abs(this.rank - this.shown) < 0.6 ? this.rank : this.shown;
      swarm.begin();
      for (let i = 0; i < n; i++) {
        const to = i >= edge ? 1 : 0;
        if (on[i] !== to) { on[i] += Math.sign(to - on[i]) * Math.min(Math.abs(to - on[i]), dt * 5); hop[i] = Math.sin(on[i] * 3.1416); moving = true; } else hop[i] = 0;
        c.copy(this.passed[i]).lerp(this.answered[i], on[i]);
        // first arrival: each tube fills from the bottom, left to right
        const wait = this.fall > 0 ? Math.max(0, this.fall - 1.05 + (i % S.RACK.perTube) / 220 + Math.floor(i / S.RACK.perTube) / 60) : 0;
        const y = home[i * 3 + 1] + wait * wait * 9, size = Math.min(1, (6 - y) * 1.6);   // they appear just above the tubes
        if (size > 0) swarm.add(home[i * 3], y, home[i * 3 + 2], S.BEAD * size * (1 + hop[i] * 0.16), c, this.shade, i * 4);
      }
      swarm.end(viewer);
      this.dirty = moving;
    }
  }

  D.Cut = Cut;
})();
