// Finds the beads inside the big bottle that no line of sight reaches, so the page never draws them.
// Reads and rewrites ../js/resting.js. Run it after settle.mjs.
import fs from 'fs';
const FILE = new URL('../js/resting.js', import.meta.url), RAYS = 500, BEAD = 0.1, CELL = 0.2;
await import(FILE);
await import('../js/data.js');
// Judged on the smallest batch, where the most beads show. The others only add beads on top.
const { resting, data: { BATCHES } } = globalThis.Distiller, { pos } = resting.big, n = Math.min(...BATCHES.map((b) => b.kept));
const p = Float32Array.from(new Int16Array(Uint8Array.from(Buffer.from(pos, 'base64')).buffer), (v) => v / resting.scale);

const grid = new Map(), key = (x, y, z) => ((Math.floor(x / CELL) + 64) << 16) | ((Math.floor(y / CELL) + 64) << 8) | (Math.floor(z / CELL) + 64);
for (let i = 0; i < n; i++) for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) for (let c = -1; c < 2; c++) {
  const k = key(p[i * 3] + a * BEAD, p[i * 3 + 1] + b * BEAD, p[i * 3 + 2] + c * BEAD);
  if (!grid.has(k)) grid.set(k, new Set());
  grid.get(k).add(i);
}
const direction = () => { const y = Math.random() * 2 - 1, a = Math.random() * 6.2832, r = Math.sqrt(1 - y * y); return [r * Math.cos(a), y, r * Math.sin(a)]; };
function escapes(i, from, d) {
  for (let t = 0; t < 4; t += CELL * 0.4) {
    const near = grid.get(key(from[0] + d[0] * t, from[1] + d[1] * t, from[2] + d[2] * t));
    for (const j of near ?? []) {
      if (j === i) continue;
      const x = from[0] - p[j * 3], y = from[1] - p[j * 3 + 1], z = from[2] - p[j * 3 + 2], b = x * d[0] + y * d[1] + z * d[2];
      if (b < 0 && b * b > x * x + y * y + z * z - BEAD * BEAD) return false;
    }
  }
  return true;
}
const bits = new Uint8Array(Math.ceil(resting.big.n / 8));
let hidden = 0;
for (let i = 0; i < n; i++) {
  let seen = false;
  for (let r = 0; r < RAYS && !seen; r++) {
    const m = direction(), d = direction();
    if (d[0] * m[0] + d[1] * m[1] + d[2] * m[2] < 0 || d[1] < -0.35) continue;    // nobody looks up through the table
    seen = escapes(i, m.map((v, k) => p[i * 3 + k] + v * BEAD * 1.001), d);
  }
  if (!seen) { bits[i >> 3] |= 1 << (i & 7); hidden++; }
}
resting.big.hidden = Buffer.from(bits).toString('base64');
fs.writeFileSync(FILE, `"use strict";
// Where beads rest in each vessel, worked out ahead of time by tools/settle.mjs. Positions are Int16, shade Int8, base64.
// big.hidden marks the beads nobody can see (tools/hidden.mjs).
(globalThis.Distiller ??= {}).resting = ${JSON.stringify(resting)};
`);
console.log(`${hidden} of ${n} beads are hidden`);
