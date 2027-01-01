// Sun shadows: one map for the whole world (rock does not move, so it is drawn once) and a sharp one around the diver (drawn every frame)
import * as THREE from 'three';
import { U } from './water.js';
import { BOX, SUN_W } from './terrain.js';
const SUN = new THREE.Vector3(...SUN_W), BIAS = new THREE.Matrix4().set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1);
export const CAST = 3; // the layer of things that cast shadows
export function makeShadows(renderer, scene, size = 2048) {
  const map = (n) => { const d = new THREE.DepthTexture(n, n); d.type = THREE.UnsignedIntType; d.compareFunction = THREE.LessEqualCompare; d.minFilter = d.magFilter = THREE.LinearFilter; return new THREE.WebGLRenderTarget(n, n, { depthTexture: d, format: THREE.RedFormat, type: THREE.UnsignedByteType, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, generateMipmaps: false }); };
  const a = map(size), b = map(size), cA = new THREE.OrthographicCamera(), cB = new THREE.OrthographicCamera(); U.tS0.value = a.depthTexture; U.tS1.value = b.depthTexture;
  const q = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().lookAt(SUN, new THREE.Vector3(), new THREE.Vector3(0, 1, 0))), qi = q.clone().invert();
  for (const c of [cA, cB]) { c.quaternion.copy(q); c.layers.set(CAST); }
  function shoot(target, cam, uni, filter) {
    const hid = [], sw = []; scene.traverse((o) => { if (!o.isMesh || !o.layers.isEnabled(CAST)) return; if (filter && !filter(o)) { if (o.visible) { hid.push(o); o.visible = false; } return; } const m = o.material; if (m.userData.depth) { sw.push([o, m]); o.material = m.userData.depth; } });
    cam.updateMatrixWorld(true); renderer.setRenderTarget(target); renderer.clear(); renderer.render(scene, cam); renderer.setRenderTarget(null);
    for (const [o, m] of sw) o.material = m; for (const o of hid) o.visible = true; uni.value.copy(BIAS).multiply(cam.projectionMatrix).multiply(cam.matrixWorldInverse);
  }
  const v = new THREE.Vector3();
  return {
    a, b,
    world(filter) { // the whole map
      let l = 1e9, r = -1e9, t = -1e9, bt = 1e9, n = 1e9, f = -1e9; for (let i = 0; i < 8; i++) { v.set(BOX[i & 1 ? 'max' : 'min'][0], BOX[i & 2 ? 'max' : 'min'][1], BOX[i & 4 ? 'max' : 'min'][2]).applyQuaternion(qi); l = Math.min(l, v.x); r = Math.max(r, v.x); bt = Math.min(bt, v.y); t = Math.max(t, v.y); n = Math.min(n, -v.z); f = Math.max(f, -v.z); }
      Object.assign(cA, { left: l, right: r, top: t, bottom: bt, near: n - 5, far: f + 5 }); cA.position.set(0, 0, 0); cA.updateProjectionMatrix(); shoot(a, cA, U.uS0, filter); },
    near(p, R = 30) { const s = (2 * R) / size; v.copy(p).applyQuaternion(qi); v.x = Math.round(v.x / s) * s; v.y = Math.round(v.y / s) * s; v.applyQuaternion(q); Object.assign(cB, { left: -R, right: R, top: R, bottom: -R, near: 0, far: 120 }); cB.position.copy(v).addScaledVector(SUN, 60); cB.updateProjectionMatrix(); shoot(b, cB, U.uS1); },
  };
}
