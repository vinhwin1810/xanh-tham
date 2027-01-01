// Reads a GLB and prints: mesh names, triangle counts, attributes, bounding box, ranges of colour/_MAT, bones. Usage: node tools/glbinfo.mjs file.glb
import fs from 'node:fs';
const b = fs.readFileSync(process.argv[2]), jl = b.readUInt32LE(12), j = JSON.parse(b.subarray(20, 20 + jl)), bin = b.subarray(20 + jl + 8);
const T = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array }, S = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };
const acc = (i) => { const a = j.accessors[i], v = j.bufferViews[a.bufferView], C = T[a.componentType], n = S[a.type], o = (v.byteOffset || 0) + (a.byteOffset || 0), st = v.byteStride || C.BYTES_PER_ELEMENT * n, out = []; for (let k = 0; k < a.count; k++) { const s = bin.subarray(o + k * st, o + k * st + C.BYTES_PER_ELEMENT * n); out.push(Array.from(new C(s.buffer.slice(s.byteOffset, s.byteOffset + s.length)))); } return { a, out }; };
const rng = (o) => o[0].map((_, c) => { let lo = 1e9, hi = -1e9; for (const r of o) { lo = Math.min(lo, r[c]); hi = Math.max(hi, r[c]); } return `${+lo.toFixed(3)}..${+hi.toFixed(3)}`; });
for (const n of j.nodes) if (n.mesh !== undefined) for (const p of j.meshes[n.mesh].primitives) {
  const at = p.attributes, pos = acc(at.POSITION); console.log(`\n${n.name}: ${j.accessors[p.indices].count / 3} triangles, ${pos.out.length} vertices | ${Object.keys(at).join(' ')}${n.rotation || n.translation || n.scale ? ' | HAS A TRANSFORM ' + JSON.stringify([n.translation, n.rotation, n.scale]) : ''}`);
  for (const k of Object.keys(at)) if (/POSITION|COLOR_0|_MAT/.test(k)) console.log(`  ${k} [${j.accessors[at[k]].componentType}${j.accessors[at[k]].normalized ? ' norm' : ''}]`, rng(acc(at[k]).out).join('  '));
}
if (j.skins) for (const s of j.skins) console.log('bones:', s.joints.map((i) => j.nodes[i].name).join(' '));
console.log('\n', (b.length / 1024).toFixed(0), 'KB');
