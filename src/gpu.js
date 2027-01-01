// Draws one triangle that covers the whole screen into a render target: used for every compute step on the GPU
import * as THREE from 'three';
const geo = new THREE.BufferGeometry();
geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3));
const cam = new THREE.Camera(), scene = new THREE.Scene(), mesh = new THREE.Mesh(geo);
mesh.frustumCulled = false; scene.add(mesh);
export const FS_VERT = /* glsl */ `out vec2 vUv; void main(){ vUv = position.xy * 0.5 + 0.5; gl_Position = vec4(position.xy, 0.0, 1.0); }`;
export function pass(frag, uniforms = {}, extra = {}) {
  return new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: FS_VERT, fragmentShader: frag, uniforms, depthTest: false, depthWrite: false, ...extra });
}
export function draw(renderer, mat, target) {
  mesh.material = mat;
  const ac = renderer.autoClear; renderer.autoClear = false;
  renderer.setRenderTarget(target); renderer.render(scene, cam); renderer.autoClear = ac;
}
export function rt(w, h, o = {}) {
  return new THREE.WebGLRenderTarget(w, h, { type: THREE.HalfFloatType, format: THREE.RGBAFormat, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false, generateMipmaps: false, ...o });
}
