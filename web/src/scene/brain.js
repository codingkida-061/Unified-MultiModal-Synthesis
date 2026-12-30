// A brain drawn straight from MRI voxels by ray marching in a shader.
// Below the scan plane the brain is solid; above it only a glass outline is left,
// so the cut face shows the real MRI slice with the predicted tumor on it.
import {
  BackSide, BoxGeometry, Color, Data3DTexture, GLSL3, Group, LinearFilter, Mesh, PerspectiveCamera,
  RGBAFormat, Scene, ShaderMaterial, UnsignedByteType, Vector3, WebGLRenderer,
} from 'three';

export const TUMOR = { core: '#d08a2a', edema: '#2b9fd8', enhancing: '#f0567a' };
export const calm = matchMedia('(prefers-reduced-motion: reduce)');

const vert = /* glsl */ `
out vec3 vPos;
void main() { vPos = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;

const frag = /* glsl */ `
precision highp float;
precision highp sampler3D;
uniform sampler3D vol;
uniform vec3 size, eye, cCore, cEdema, cEnh;
uniform float plane, glow, fade;
in vec3 vPos;
out vec4 outColor;

vec3 uvw(vec3 p) { return vec3(p.x / size.x + 0.5, 0.5 - p.z / size.y, p.y / size.z + 0.5); }
float at(vec3 p) { return texture(vol, uvw(p)).r; }
float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
vec3 tint(vec4 s) { return (cCore * s.g + cEdema * s.b + cEnh * s.a) / max(s.g + s.b + s.a, 0.001); }

// Swelling stays see-through so the core inside it is visible.
float dense(vec4 s) { return clamp(s.g * 0.16 + s.a * 0.16 + s.b * 0.028, 0.0, 0.2); }

void main() {
  vec3 rd = normalize(vPos - eye), box = vec3(size.x, size.z, size.y) * 0.5;
  vec3 a = (-box - eye) / rd, b = (box - eye) / rd;
  vec3 lo = min(a, b), hi = max(a, b);
  float t0 = max(max(lo.x, max(lo.y, lo.z)), 0.0), t1 = min(hi.x, min(hi.y, hi.z));
  if (t1 <= t0) discard;

  const float STEP = 0.0105;
  float py = (plane - 0.5) * size.z;
  float tp = (py - eye.y) / rd.y;
  bool cut = tp > t0 && tp < t1;
  vec3 col = vec3(0.0), halo = vec3(0.0);
  float alpha = 0.0;
  vec3 light = normalize(vec3(-0.55, 0.75, 0.6));

  float t = t0 + STEP * hash(gl_FragCoord.xy);
  for (int i = 0; i < 190; i++) {
    if (t > t1 || alpha > 0.97) break;
    if (cut && t >= tp) {
      cut = false;
      vec4 s = texture(vol, uvw(eye + rd * tp));
      float in_ = smoothstep(0.15, 0.28, s.r), tm = clamp(s.g + s.b + s.a, 0.0, 1.0);
      float tone = smoothstep(0.26, 1.04, s.r);
      vec3 c = mix(vec3(0.82, 0.91, 0.98) * (0.05 + 0.95 * tone), tint(s) * (0.35 + 0.8 * tone), tm * 0.68);
      col += (1.0 - alpha) * in_ * 0.96 * c;
      alpha += (1.0 - alpha) * in_ * 0.96;
    }
    vec3 p = eye + rd * t;
    vec4 s = texture(vol, uvw(p));
    float tm = clamp(s.g + s.b + s.a, 0.0, 1.0);
    if (tm > 0.3) halo += tint(s) * (s.g + s.a + 0.25 * s.b) * 0.014 * glow;
    float d = smoothstep(0.10, 0.26, s.r);
    if (d > 0.02) {
      float e = 0.011;
      vec3 g = vec3(at(p + vec3(e, 0, 0)), at(p + vec3(0, e, 0)), at(p + vec3(0, 0, e)))
             - vec3(at(p - vec3(e, 0, 0)), at(p - vec3(0, e, 0)), at(p - vec3(0, 0, e)));
      vec3 n = -g / max(length(g), 0.0001);
      float rim = pow(1.0 - abs(dot(n, rd)), 2.5);
      float k; vec3 c;
      if (p.y < py) {
        float lit = max(dot(n, light), 0.0);
        c = mix(vec3(0.17, 0.24, 0.31), vec3(0.88, 0.93, 0.96), lit) * (0.45 + 0.8 * s.r) + vec3(0.35, 0.55, 0.7) * rim * 0.35;
        k = d * 0.5;
      } else {
        c = vec3(0.55, 0.78, 0.95);
        k = d * rim * smoothstep(0.02, 0.2, length(g)) * 0.085;
      }
      if (tm > 0.4) { c = tint(s) * (0.7 + 0.5 * max(dot(n, light), 0.0)); k = max(k, dense(s)); }
      col += (1.0 - alpha) * k * c;
      alpha += (1.0 - alpha) * k;
    } else if (tm > 0.4) {
      col += (1.0 - alpha) * dense(s) * tint(s);
      alpha += (1.0 - alpha) * dense(s);
    }
    t += STEP;
  }
  col += halo * (1.0 - 0.45 * alpha);
  outColor = vec4(col, clamp(max(alpha, max(halo.r, max(halo.g, halo.b))), 0.0, 1.0)) * fade;
}`;

/** Packs a scan and a label mask into one RGBA volume: scan, core, edema, enhancing. */
export function pack(data, mask, out = new Uint8Array(data.length * 4)) {
  let top = 0;
  const pick = [];
  for (let i = 0; i < data.length; i += 97) if (data[i] > 0) pick.push(data[i]);
  pick.sort((a, b) => a - b);
  top = pick[Math.floor(pick.length * 0.995)] || 1;
  for (let i = 0, o = 0; i < data.length; i++, o += 4) {
    out[o] = Math.max(0, Math.min(255, (data[i] / top) * 255));
    const m = mask ? mask[i] : 0;
    out[o + 1] = m === 1 ? 255 : 0;
    out[o + 2] = m === 2 ? 255 : 0;
    out[o + 3] = m === 3 ? 255 : 0;
  }
  return out;
}

export class BrainView {
  constructor(canvas, { yaw = 0.6, pitch = 0.5, distance = 2.15, spin = true, sweep = false } = {}) {
    this.canvas = canvas;
    this.renderer = new WebGLRenderer({ canvas, alpha: true, antialias: false, powerPreference: 'high-performance' });
    this.scene = new Scene();
    this.camera = new PerspectiveCamera(32, 1, 0.1, 10);
    this.group = new Group();
    this.scene.add(this.group);
    Object.assign(this, { yaw, pitch, distance, spin, sweep, plane: 0.6, target: 0.6, quality: 0.85, slow: 0, fade: 0 });
    this.visible = false;
    this.last = 0;
    this.uniforms = {
      vol: { value: null }, size: { value: new Vector3(1, 1, 1) }, eye: { value: new Vector3() },
      cCore: { value: new Color(TUMOR.core) }, cEdema: { value: new Color(TUMOR.edema) },
      cEnh: { value: new Color(TUMOR.enhancing) },
      plane: { value: 0.6 }, glow: { value: 1 }, fade: { value: 0 },
    };
    for (const k of ['cCore', 'cEdema', 'cEnh']) this.uniforms[k].value.convertLinearToSRGB();
    this.renderer.outputColorSpace = 'srgb-linear'; // the shader already works in display values
    this.drag();
    this.sizer = new ResizeObserver(() => { this.fit(); this.wake(); });
    this.sizer.observe(canvas.parentElement);
    this.watcher = new IntersectionObserver(([e]) => { this.visible = e.isIntersecting; this.wake(); });
    this.watcher.observe(canvas);
    this.tick = this.tick.bind(this);
  }

  setVolume(bytes, dims, spacing = [1, 1, 1]) {
    this.uniforms.vol.value?.dispose();
    const tex = new Data3DTexture(bytes, dims[0], dims[1], dims[2]);
    tex.format = RGBAFormat;
    tex.type = UnsignedByteType;
    tex.minFilter = tex.magFilter = LinearFilter;
    tex.unpackAlignment = 1;
    tex.needsUpdate = true;
    const mm = dims.map((d, i) => d * spacing[i]);
    const s = mm.map((d) => d / Math.max(...mm));
    this.uniforms.vol.value = tex;
    this.uniforms.size.value.set(...s);
    if (!this.mesh) {
      this.mesh = new Mesh(new BoxGeometry(1, 1, 1), new ShaderMaterial({
        glslVersion: GLSL3, vertexShader: vert, fragmentShader: frag, uniforms: this.uniforms,
        side: BackSide, transparent: true, premultipliedAlpha: true, depthWrite: false,
      }));
      this.group.add(this.mesh);
    }
    this.mesh.geometry.dispose();
    this.mesh.geometry = new BoxGeometry(s[0], s[2], s[1]);
    this.wake();
  }

  /** Re-send the volume after its bytes changed in place. */
  refresh() {
    if (this.uniforms.vol.value) this.uniforms.vol.value.needsUpdate = true;
    this.wake();
  }

  drag() {
    let from = null;
    const c = this.canvas;
    c.addEventListener('pointerdown', (e) => { from = [e.clientX, e.clientY]; c.setPointerCapture(e.pointerId); });
    c.addEventListener('pointermove', (e) => {
      if (!from) return;
      this.yaw += (e.clientX - from[0]) * 0.008;
      this.pitch = Math.max(-1.2, Math.min(1.45, this.pitch + (e.clientY - from[1]) * 0.006));
      from = [e.clientX, e.clientY];
      this.wake();
    });
    for (const n of ['pointerup', 'pointercancel']) c.addEventListener(n, () => { from = null; });
    c.addEventListener('keydown', (e) => {
      const d = { ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, 0.1], ArrowDown: [0, -0.1] }[e.key];
      if (!d) return;
      e.preventDefault();
      this.yaw += d[0];
      this.pitch = Math.max(-1.2, Math.min(1.45, this.pitch + d[1]));
      this.wake();
    });
    this.held = () => from !== null;
  }

  fit() {
    const { clientWidth: w, clientHeight: h } = this.canvas.parentElement;
    if (!w || !h) return;
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5) * this.quality);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  wake() {
    if (!this.frame && this.visible && this.mesh) { this.last = 0; this.frame = requestAnimationFrame(this.tick); }
  }

  tick(now) {
    this.frame = 0;
    if (!this.visible || !this.mesh) return;
    const dt = this.last ? Math.min(100, now - this.last) : 16;
    // Step the resolution down on slow graphics cards instead of dropping frames.
    if (this.last && dt > 34 && this.quality > 0.4) {
      if (++this.slow > 12) { this.quality *= 0.85; this.slow = 0; this.fit(); }
    } else if (this.slow > 0) this.slow -= 0.5;
    this.last = now;

    const moving = !calm.matches;
    if (moving && this.spin && !this.held()) this.yaw += dt * 0.00016;
    if (moving && this.sweep) this.target = 0.56 + 0.2 * Math.sin(now * 0.00042);
    this.plane += (this.target - this.plane) * Math.min(1, dt * 0.008);
    this.fade = calm.matches ? 1 : Math.min(1, this.fade + dt * 0.0011);

    this.group.rotation.set(this.pitch, this.yaw, 0, 'XYZ');
    const narrow = Math.max(1, 0.95 / this.camera.aspect);
    this.camera.position.set(0, 0, this.distance * narrow);
    this.group.updateMatrixWorld();
    this.uniforms.eye.value.copy(this.camera.position).applyMatrix4(this.group.matrixWorld.clone().invert());
    this.uniforms.plane.value = this.plane;
    this.uniforms.fade.value = this.fade;
    this.renderer.render(this.scene, this.camera);

    const settling = Math.abs(this.target - this.plane) > 0.0005 || this.fade < 1;
    if ((moving && (this.spin || this.sweep)) || settling || this.held()) this.frame = requestAnimationFrame(this.tick);
  }
}
