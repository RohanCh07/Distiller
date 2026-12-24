// Writes the three sets as plain meshes, plus bead places, for the light bake in Blender (light.py).   node export.mjs
import fs from 'fs'; import vm from 'vm';
const run = (f) => vm.runInThisContext(fs.readFileSync(new URL('../js/' + f, import.meta.url), 'utf8'), { filename: f });
const ctx2d = new Proxy({}, { get: (t, k) => k === 'measureText' ? () => ({ width: 100 }) : typeof k === 'string' && k in t ? t[k] : () => {}, set: (t, k, v) => (t[k] = v, true) });
globalThis.Path2D = class {};
globalThis.getComputedStyle = () => ({ getPropertyValue: () => '#888' });
globalThis.document = { documentElement: {}, createElement: () => ({ getContext: () => ctx2d, width: 1, height: 1 }) };
for (const f of ['three.min.js', 'colours.js', 'data.js', 'shapes.js', 'physics.js', 'resting.js', 'labels.js', 'looks.js', 'parts.js', 'beads.js']) run(f);
const D = globalThis.Distiller, S = D.shapes, T = vm.runInThisContext('THREE');
const dump = (root, skip = []) => {
  const out = [], seen = new Set(); root.updateMatrixWorld(true);
  root.traverse((o) => {
    if (!o.isMesh || skip.some((s) => { let p = o; while (p) { if (p === s) return true; p = p.parent; } return false; })) return;
    const glass = !!o.material.userData?.tint, copies = o.isInstancedMesh ? o.count : 1, m = new T.Matrix4();
    let kind = glass ? 'glass' : o.material.metalness === 1 ? 'copper' : o.material.map ? 'paper' : 'enamel';
    if (o.material.transparent && !glass) return;             // white print does not matter for light
    if (glass) { if (seen.has(o.geometry.uuid)) return; seen.add(o.geometry.uuid); if (o.parent.children.indexOf(o) >= 2 && !o.isInstancedMesh && o.parent.children.filter(c => c.material?.userData?.tint).indexOf(o) >= 2) kind = 'glass-inner'; }
    for (let i = 0; i < copies; i++) {
      const g = o.geometry.clone(); if (o.isInstancedMesh) { o.getMatrixAt(i, m); g.applyMatrix4(m); } g.applyMatrix4(o.matrixWorld);
      out.push({ kind, pos: Array.from(g.attributes.position.array, (v) => +v.toFixed(4)), idx: Array.from(g.index.array) });
    }
  });
  return out;
};
const spots = (name, x = 0, z = 0) => { const r = D.beads.resting(name); return Array.from({ length: r.n }, (_, i) => [r.pos[i*3] + x, r.pos[i*3+1], r.pos[i*3+2] + z]); };
const still = D.parts.still(), rack = D.parts.rack(), batch = D.parts.batch(), R = S.RACK;
const coil = []; for (let i = 6; i < S.COIL_PATH.length; i += 17) coil.push(S.COIL_PATH[i]);
const tubes = D.beads.resting('rack');
const sets = {
  still: { meshes: dump(still), routine: [...spots('pot'), ...spots('bottle', S.BOTTLE.x, S.BOTTLE.z), ...coil], hard: [] },
  rack: { meshes: dump(rack, [rack.blade]), routine: Array.from({ length: tubes.n }, (_, i) => [tubes.pos[i*3] + R.tubeX(Math.floor(i / R.perTube)), tubes.pos[i*3+1], tubes.pos[i*3+2]]), hard: [] },
  batch: { meshes: dump(batch), routine: spots('big', S.BATCH.bottle.x, S.BATCH.bottle.z), hard: spots('jar', S.BATCH.jar.x, S.BATCH.jar.z) },
};
for (const [k, v] of Object.entries(sets)) { fs.writeFileSync(new URL(`set-${k}.json`, import.meta.url), JSON.stringify(v)); console.log(k, v.meshes.length, 'meshes', v.meshes.reduce((a, m) => a + m.idx.length / 3, 0), 'tris', v.routine.length + v.hard.length, 'beads'); }
