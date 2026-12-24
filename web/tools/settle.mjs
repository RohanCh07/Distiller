// Drops beads into every vessel, lets them come to rest, and writes ../js/resting.js.   node settle.mjs && node hidden.mjs
import fs from 'fs';
await import('../js/data.js'); await import('../js/shapes.js'); await import('../js/physics.js');
const FILE = new URL('../js/resting.js', import.meta.url);
const { shapes: S, Heap, data: { TOTAL, BATCHES } } = globalThis.Distiller;
let seed = 11; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;

function settle(n, outer, wall, { spread, from, perStep, steps, tall = 0.5 }) {
  const h = new Heap(n, [{ x: 0, z: 0, cavity: S.cavity(outer, wall) }]);
  let placed = 0;
  for (let s = 0; s < steps || placed < n; s++) {
    if (s % 2 === 0) for (let k = 0; k < perStep && placed < n; k++) {
      const a = rnd() * 6.283, r = Math.sqrt(rnd()) * spread;
      h.put(placed++, 0, Math.cos(a) * r, from + rnd() * tall, Math.sin(a) * r, 0, -4, 0);
    }
    h.step(1 / 120);
  }
  h.sort(); h.crowd(1);
  let worst = 0, awake = 0; for (let i = 0; i < n; i++) awake += h.awake[i];
  h.pairs((i, j) => { const d = Math.hypot(h.pos[i*3]-h.pos[j*3], h.pos[i*3+1]-h.pos[j*3+1], h.pos[i*3+2]-h.pos[j*3+2]); worst = Math.max(worst, 0.2 - d); });
  const ys = Array.from({ length: n }, (_, i) => h.pos[i*3+1]).sort((a, b) => a - b);
  return { pos: [...h.pos], shade: [...h.shade], n, note: `awake ${awake} overlap ${worst.toFixed(3)} top ${ys.at(-1).toFixed(2)}`, ys };
}
const SCALE = 6000;
// from the bottom up, so that a smaller batch can leave out the ones on top
const upwards = ({ n, note, pos, shade }) => {
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => pos[a * 3 + 1] - pos[b * 3 + 1]);
  return { n, note, pos: order.flatMap((i) => pos.slice(i * 3, i * 3 + 3)), shade: order.flatMap((i) => shade.slice(i * 4, i * 4 + 4)) };
};
const pack = ({ pos, shade, n }) => ({
  n,
  pos: Buffer.from(Int16Array.from(pos, (v) => Math.round(v * SCALE)).buffer).toString('base64'),
  shade: Buffer.from(Int8Array.from(shade, (v) => Math.max(-127, Math.min(127, Math.round(v * 100)))).buffer).toString('base64'),
});

// one bead per test request: some already in the bottle, about 35 on their way down the coil, the rest in the pot
const pot = settle(TOTAL - 44 - 35, S.POT.outer, S.POT.wall, { spread: 1.0, from: 2.9, perStep: 14, steps: 1000 });
const bottle = settle(44, S.BOTTLE.outer, S.BOTTLE.wall, { spread: 0.3, from: 0.8, perStep: 1, steps: 700 });
const kept = BATCHES.map((b) => b.kept);
const big = settle(Math.max(...kept), S.BATCH.bottle.outer, S.BATCH.bottle.wall, { spread: 1.1, from: 2.2, perStep: 12, steps: 1300 });
const jar = settle(TOTAL - Math.min(...kept), S.BATCH.jar.outer, S.BATCH.jar.wall, { spread: 0.5, from: 1.1, perStep: 3, steps: 800 });
const tubes = Array.from({ length: S.RACK.tubes }, (_, t) => {
  const n = Math.min(S.RACK.perTube, TOTAL - t * S.RACK.perTube);
  let one;
  do one = settle(n, S.RACK.outline.filter(([, y], i, a) => i === 0 || y > a[i - 1][1] + 1e-6).map(([r, y]) => [Math.min(r, S.RACK.outer), y]), S.RACK.wall, { spread: 0.1, from: 4.2, perStep: 1, steps: 800, tall: 0.1 });
  while (one.ys.at(-1) > 3.55); // a bead jammed high in the tube: pour again
  return upwards(one);   // which is also rank order inside a tube
});
console.log('pot', pot.note, '| bottle', bottle.note, '| big', big.note, '| jar', jar.note); console.log('tubes', tubes.map(t => t.note.split('top ')[1]).join(' '), tubes[0].note);
const rack = { n: tubes.reduce((a, t) => a + t.n, 0), pos: tubes.flatMap(t => t.pos), shade: tubes.flatMap(t => t.shade) };
// heights the pot fills to at 500, 1,000 and 1,500 beads: printed on the glass as a scale
const levels = [500, 1000, 1500].map((n) => [+pot.ys[n].toFixed(3), n]);
fs.writeFileSync(FILE, `"use strict";
// Where beads rest in each vessel, worked out ahead of time by tools/settle.mjs. Positions are Int16, shade Int8, base64.
(globalThis.Distiller ??= {}).resting = ${JSON.stringify({ scale: SCALE, levels, pot: pack(pot), bottle: pack(bottle), big: pack(upwards(big)), jar: pack(upwards(jar)), rack: pack(rack) })};
`);
console.log('rack beads', rack.n, 'levels', JSON.stringify(levels), 'bytes', fs.statSync(FILE).size);
