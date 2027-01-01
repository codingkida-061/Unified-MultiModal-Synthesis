// A brain drawn straight from MRI voxels by ray marching in a shader.
// Below the scan plane the brain is solid, above it only a glass shell is left, so the cut
// face shows the real MRI slice. Surfaces are found exactly on a smoothed copy of the scan
// (see field.js), which keeps them clean without adding noise to hide the steps.
import {
  BackSide, BoxGeometry, Color, Data3DTexture, GLSL3, Group, LinearFilter, Mesh, PerspectiveCamera,
  RedFormat, RGBAFormat, Scene, ShaderMaterial, UnsignedByteType, Vector3, WebGLRenderer,
} from 'three';

export const TUMOR = { core: '#d08a2a', edema: '#2b9fd8', enhancing: '#f0567a' };
export const calm = matchMedia('(prefers-reduced-motion: reduce)');
export const VIEWS = { top: [0, 1.45], side: [Math.PI / 2, 0.12], front: [0, 0.12] };

const vert = /* glsl */ `
out vec3 vPos;
void main() { vPos = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;

const frag = /* glsl */ `
precision highp float;
precision highp sampler3D;
uniform sampler3D scan, soft;             // the scan itself; smoothed scan, core, swelling, enhancing
uniform vec3 size, eye, dims, key, fill, tumorLo, tumorHi, cCore, cEdema, cEnh;
uniform float plane, fade, through, hasTumor;
in vec3 vPos;
out vec4 outColor;

const float ISO = 0.27, STEP = 0.0085;
const vec3 ICE = vec3(0.66, 0.84, 0.96);

vec3 uvw(vec3 p) { return vec3(p.x / size.x + 0.5, 0.5 - p.z / size.y, p.y / size.z + 0.5); }
vec4 field(vec3 p) { return texture(soft, uvw(p)); }
float brain(vec3 p) { return texture(soft, uvw(p)).r; }
float solidPart(vec4 s) { return s.g + s.a; }
float whole(vec4 s) { return s.g + s.b + s.a; }
vec3 tint(vec4 s) { return (cCore * s.g + cEdema * s.b + cEnh * s.a) / max(whole(s), 0.001); }

vec2 slab(vec3 rd, vec3 lo, vec3 hi) {
  vec3 a = (lo - eye) / rd, b = (hi - eye) / rd, n = min(a, b), f = max(a, b);
  return vec2(max(max(n.x, max(n.y, n.z)), 0.0), min(f.x, min(f.y, f.z)));
}

vec3 brainNormal(vec3 p) {
  float e = 0.0075;
  vec3 g = vec3(brain(p + vec3(e, 0, 0)) - brain(p - vec3(e, 0, 0)),
                brain(p + vec3(0, e, 0)) - brain(p - vec3(0, e, 0)),
                brain(p + vec3(0, 0, e)) - brain(p - vec3(0, 0, e)));
  return -g / max(length(g), 1e-4);
}

// First point where the brain starts between two depths. x: depth, y: how much of the pixel
// it covers. A ray that only grazes the edge gets partial cover, which smooths outlines.
vec2 surface(vec3 rd, float a, float b) {
  float t = a, best = 0.0, at = -1.0;
  for (int i = 0; i < 260; i++) {
    if (t > b) break;
    float d = brain(eye + rd * t);
    if (d > ISO) {
      float lo = max(a, t - STEP), hi = t;
      for (int k = 0; k < 6; k++) { float m = 0.5 * (lo + hi); if (brain(eye + rd * m) > ISO) hi = m; else lo = m; }
      return vec2(hi, 1.0);
    }
    if (d > best) { best = d; at = t; }
    t += d > 0.08 ? STEP * 0.45 : STEP;          // small steps close to the surface
  }
  return vec2(at, smoothstep(ISO * 0.62, ISO, best));
}

// Smooth in-plane sampling of the original scan, so the cut face is clear but not blocky.
float face(vec3 c) {
  vec2 p = c.xy * dims.xy - 0.5, f = fract(p);
  p -= f;
  vec2 w0 = (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0, w1 = (4.0 - 6.0 * f * f + 3.0 * f * f * f) / 6.0;
  vec2 w3 = f * f * f / 6.0, w2 = 1.0 - w0 - w1 - w3;
  vec2 a = w0 + w1, b = w2 + w3;
  vec2 lo = (p - 0.5 + w1 / a) / dims.xy, hi = (p + 1.5 + w3 / b) / dims.xy;
  return a.y * (a.x * texture(scan, vec3(lo.x, lo.y, c.z)).r + b.x * texture(scan, vec3(hi.x, lo.y, c.z)).r)
       + b.y * (a.x * texture(scan, vec3(lo.x, hi.y, c.z)).r + b.x * texture(scan, vec3(hi.x, hi.y, c.z)).r);
}

void over(inout vec4 top, vec3 c, float a) { top.rgb += (1.0 - top.a) * a * c; top.a += (1.0 - top.a) * a; }

void main() {
  vec3 rd = normalize(vPos - eye), half_ = vec3(size.x, size.z, size.y) * 0.5;
  vec2 span = slab(rd, -half_, half_);
  if (span.y <= span.x) discard;

  float py = (plane - 0.5) * size.z, tp = (py - eye.y) / rd.y;
  bool crosses = tp > span.x && tp < span.y;
  bool glassFirst = eye.y + rd.y * span.x > py;
  vec2 glassSpan = glassFirst ? vec2(span.x, crosses ? tp : span.y) : vec2(crosses ? tp : span.y, span.y);
  vec2 solidSpan = glassFirst ? vec2(crosses ? tp : span.y, span.y) : vec2(span.x, crosses ? tp : span.y);

  // The opaque part: the cut face if the ray goes through it, otherwise the solid brain.
  vec4 base = vec4(0.0);
  float depth = 1e3;
  bool onFace = false;
  if (crosses && glassFirst) {
    vec3 p = eye + rd * tp, c = uvw(p);
    vec4 s = texture(soft, c);
    float in_ = smoothstep(ISO - 0.10, ISO + 0.02, s.r);
    if (in_ > 0.0) {
      float v = face(c), tone = smoothstep(0.22, 1.02, v);
      float t = smoothstep(0.35, 0.65, whole(s)), edge = t * (1.0 - smoothstep(0.62, 0.9, whole(s)));
      vec3 col = mix(vec3(0.86, 0.93, 0.98) * (0.05 + 0.95 * tone), tint(s) * (0.45 + 0.75 * tone), t * 0.72);
      col += tint(s) * edge * 0.25;
      base = vec4(col * in_, in_);
      depth = tp;
      onFace = in_ > 0.5;
    }
  }
  if (base.a < 0.99 && solidSpan.y > solidSpan.x) {
    vec2 h = surface(rd, solidSpan.x, solidSpan.y);
    if (h.y > 0.0) {
      vec3 p = eye + rd * h.x, n = brainNormal(p);
      // Folds are darker where there is brain close by in front of the surface.
      float shut = brain(p + n * 0.012) * 0.55 + brain(p + n * 0.026) * 0.75 + brain(p + n * 0.05) * 0.6;
      float open = clamp(1.12 - shut * 1.15, 0.22, 1.0);
      float lit = max(dot(n, key), 0.0), soft_ = 0.5 + 0.5 * dot(n, fill);
      float shine = pow(max(dot(n, normalize(key - rd)), 0.0), 14.0);
      float rim = pow(1.0 - abs(dot(n, rd)), 3.0);
      vec3 col = vec3(0.82, 0.85, 0.87) * (0.21 + 0.70 * lit) * open + vec3(0.21, 0.30, 0.38) * soft_ * open * 0.68;
      col += vec3(0.75, 0.88, 1.0) * (shine * 0.05 * open + rim * 0.16);
      col += ICE * smoothstep(0.007, 0.0, py - p.y) * 0.35;
      if (base.a < 0.01) depth = h.x;
      over(base, col, h.y);
    }
  }

  // The tumor: a see-through shell for everything abnormal, with the solid tumor inside it.
  vec4 tumor = vec4(0.0);
  float first = 1e3;
  if (hasTumor > 0.5) {
    vec2 w = slab(rd, tumorLo, tumorHi);
    w = vec2(max(w.x, span.x), min(w.y, span.y));
    float t = w.x, before = 0.0;
    bool shell = false;
    for (int i = 0; i < 170; i++) {
      if (t > w.y) break;
      vec4 s = field(eye + rd * t);
      bool hard = solidPart(s) > 0.5, any_ = whole(s) > 0.5;
      if ((any_ && !shell) || hard) {
        float lo = max(w.x, t - STEP), hi = t;
        for (int k = 0; k < 6; k++) {
          float m = 0.5 * (lo + hi);
          vec4 q = field(eye + rd * m);
          if ((hard ? solidPart(q) : whole(q)) > 0.5) hi = m; else lo = m;
        }
        vec3 p = eye + rd * hi;
        float e = 0.009;
        vec3 g;
        for (int a = 0; a < 3; a++) {
          vec3 o = vec3(0.0); o[a] = e;
          vec4 u = field(p + o), v = field(p - o);
          g[a] = hard ? solidPart(u) - solidPart(v) : whole(u) - whole(v);
        }
        vec3 n = -g / max(length(g), 1e-4);
        float lit = 0.5 + 0.5 * dot(n, key), rim = pow(1.0 - abs(dot(n, rd)), 2.0);
        vec3 c = hard ? tint(vec4(0.0, s.g, 0.0, s.a)) : tint(field(p + rd * 0.006));
        c = c * (0.42 + 0.72 * lit) + vec3(1.0) * pow(max(dot(n, normalize(key - rd)), 0.0), 24.0) * 0.18;
        if (first > 1e2) first = hi;
        over(tumor, c + tint(s) * rim * 0.25, hard ? 0.94 : 0.16 + 0.42 * rim);
        shell = true;
        if (hard) break;
      }
      t += STEP;
    }
  }

  vec4 col = vec4(0.0);
  if (glassSpan.y > glassSpan.x) {
    vec2 h = surface(rd, glassSpan.x, glassSpan.y);
    if (h.y > 0.0) {
      vec3 p = eye + rd * h.x, n = brainNormal(p);
      float rim = pow(1.0 - abs(dot(n, rd)), 2.2), lit = max(dot(n, key), 0.0);
      float shine = pow(max(dot(n, normalize(key - rd)), 0.0), 36.0);
      vec3 c = ICE * (0.45 + 0.5 * lit) + vec3(1.0) * shine * 0.35;
      float a = (0.10 + 0.46 * rim + 0.10 * lit + 0.18 * shine) * h.y;
      if (onFace && h.x < depth) a *= 0.12;         // keep the MRI slice clear
      if (h.x < depth) over(col, c, a);
      else { over(base, c, a); }
    }
  }
  if (first < depth) { over(col, tumor.rgb / max(tumor.a, 1e-3), tumor.a); over(col, base.rgb / max(base.a, 1e-3), base.a); }
  else {
    float x = tumor.a * (onFace ? 0.10 : through);
    vec3 c = mix(base.rgb / max(base.a, 1e-3), tumor.rgb / max(tumor.a, 1e-3), x);
    over(col, c, max(base.a, x));
  }
  outColor = col * fade;
}`;

export class BrainView {
  constructor(canvas, { yaw = 0.6, pitch = 0.5, distance = 2.15, spin = true, sweep = false } = {}) {
    this.canvas = canvas;
    this.renderer = new WebGLRenderer({ canvas, alpha: true, antialias: false });
    this.scene = new Scene();
    this.camera = new PerspectiveCamera(32, 1, 0.1, 10);
    this.group = new Group();
    this.scene.add(this.group);
    Object.assign(this, {
      yaw, pitch, distance, spin, sweep, plane: 0.6, target: 0.6, fade: 0,
      quality: 1, slow: 0, sharp: false, paused: false, goal: null, visible: false, last: 0, beat: 0,
    });
    const v3 = (...a) => ({ value: new Vector3(...a) }), colour = (c) => ({ value: new Color(c).convertLinearToSRGB() });
    this.uniforms = {
      scan: { value: null }, soft: { value: null }, size: v3(1, 1, 1), dims: v3(1, 1, 1), eye: v3(), key: v3(), fill: v3(),
      tumorLo: v3(), tumorHi: v3(), hasTumor: { value: 0 },
      cCore: colour(TUMOR.core), cEdema: colour(TUMOR.edema), cEnh: colour(TUMOR.enhancing),
      plane: { value: 0.6 }, through: { value: 0.55 }, fade: { value: 0 },
    };
    this.renderer.outputColorSpace = 'srgb-linear'; // the shader already works in display values
    this.drag();
    this.sizer = new ResizeObserver(() => { this.sharp = false; this.fit(); this.wake(); });
    this.sizer.observe(canvas.parentElement);
    // The newest message counts: a quick scroll delivers several at once. The margin draws the
    // picture just before it scrolls into view.
    this.watcher = new IntersectionObserver((seen) => { this.visible = seen.at(-1).isIntersecting; this.wake(); }, { rootMargin: '150px' });
    this.watcher.observe(canvas);
    canvas.addEventListener('webglcontextrestored', () => this.wake());
    this.tick = this.tick.bind(this);
  }

  /** field: the result of buildField. */
  setVolume({ scan, soft, dims, box }, spacing = [1, 1, 1]) {
    const texture = (name, bytes, format) => {
      this.uniforms[name].value?.dispose();
      const t = new Data3DTexture(bytes, ...dims);
      Object.assign(t, { format, type: UnsignedByteType, minFilter: LinearFilter, magFilter: LinearFilter, unpackAlignment: 1, needsUpdate: true });
      this.uniforms[name].value = t;
    };
    texture('scan', scan, RedFormat);
    texture('soft', soft, RGBAFormat);
    const mm = dims.map((d, i) => d * spacing[i]), s = mm.map((d) => d / Math.max(...mm)), u = this.uniforms;
    u.size.value.set(...s);
    u.dims.value.set(...dims);
    u.hasTumor.value = box ? 1 : 0;
    if (box) {
      const lo = box.lo.map((v, i) => (v / dims[i] - 0.5) * s[i]), hi = box.lo.map((v, i) => ((v + box.dims[i]) / dims[i] - 0.5) * s[i]);
      u.tumorLo.value.set(lo[0], lo[2], -hi[1]);
      u.tumorHi.value.set(hi[0], hi[2], -lo[1]);
    }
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

  /** Turn to a named view and stay there. */
  look(name) {
    const [yaw, pitch] = VIEWS[name], round = Math.PI * 2;
    this.spin = false;
    this.goal = [yaw + Math.round((this.yaw - yaw) / round) * round, pitch];
    if (calm.matches) { [this.yaw, this.pitch] = this.goal; this.goal = null; }
    this.wake();
  }

  /** How clearly the tumor shows through the solid brain, 0 to 1. */
  setThrough(v) { this.uniforms.through.value = v; this.wake(); }

  turn(yaw, pitch) {
    this.goal = null;
    this.yaw += yaw;
    this.pitch = Math.max(-1.2, Math.min(1.5, this.pitch + pitch));
    this.wake();
  }

  drag() {
    let from = null;
    const c = this.canvas;
    c.addEventListener('pointerdown', (e) => { from = [e.clientX, e.clientY]; c.setPointerCapture(e.pointerId); });
    c.addEventListener('pointermove', (e) => {
      if (!from) return;
      this.turn((e.clientX - from[0]) * 0.008, (e.clientY - from[1]) * 0.006);
      from = [e.clientX, e.clientY];
    });
    for (const n of ['pointerup', 'pointercancel']) c.addEventListener(n, () => { from = null; this.wake(); });
    c.addEventListener('keydown', (e) => {
      const d = { ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, 0.1], ArrowDown: [0, -0.1] }[e.key];
      if (!d) return;
      e.preventDefault();
      this.turn(...d);
    });
    this.held = () => from !== null;
  }

  fit() {
    const { clientWidth: w, clientHeight: h } = this.canvas.parentElement;
    if (!w || !h) return;
    // Full sharpness once the picture stands still, a little less while it moves.
    this.renderer.setPixelRatio(this.sharp ? Math.min(devicePixelRatio, 2) : Math.min(devicePixelRatio, 1.5) * this.quality);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  wake() {
    if (!this.frame && this.visible && this.mesh) { this.last = this.beat = 0; this.frame = requestAnimationFrame(this.tick); }
  }

  tick(now) {
    this.frame = 0;
    if (!this.visible || !this.mesh) return;
    // Slow turning looks the same at 30 pictures a second and halves the graphics card's work.
    const gap = this.beat ? now - this.beat : 16;
    this.beat = now;
    const quick = this.held() || this.goal;
    if (this.last && !quick && now - this.last < 30) { this.frame = requestAnimationFrame(this.tick); return; }
    if (gap > 40 && this.quality > 0.55) {
      if (++this.slow > 10) { this.quality *= 0.85; this.slow = 0; this.fit(); }
    } else if (this.slow > 0) this.slow -= 0.5;
    const dt = this.last ? Math.min(100, now - this.last) : 16;
    this.last = now;

    const moving = !calm.matches && !this.paused;
    if (this.goal) {
      const k = Math.min(1, dt * 0.009);
      this.yaw += (this.goal[0] - this.yaw) * k;
      this.pitch += (this.goal[1] - this.pitch) * k;
      if (Math.abs(this.goal[0] - this.yaw) + Math.abs(this.goal[1] - this.pitch) < 0.002) this.goal = null;
    }
    if (moving && this.spin && !this.held()) this.yaw += dt * 0.00016;
    if (moving && this.sweep) this.target = 0.56 + 0.2 * Math.sin(now * 0.00042);
    this.plane += (this.target - this.plane) * (calm.matches ? 1 : Math.min(1, dt * 0.008));
    this.fade = calm.matches ? 1 : Math.min(1, this.fade + dt * 0.0016);

    const active = (moving && (this.spin || this.sweep)) || this.goal || this.held()
      || Math.abs(this.target - this.plane) > 0.0005 || this.fade < 1;
    if (this.sharp === active) { this.sharp = !active; this.fit(); }

    this.group.rotation.set(this.pitch, this.yaw, 0, 'XYZ');
    const narrow = Math.max(1, 0.95 / this.camera.aspect);
    this.camera.position.set(0, 0, this.distance * narrow);
    this.group.updateMatrixWorld();
    this.uniforms.eye.value.copy(this.camera.position).applyMatrix4(this.group.matrixWorld.clone().invert());
    // The light stays with the viewer, so no side of the brain is ever dark.
    const back = this.group.quaternion.clone().invert();
    this.uniforms.key.value.set(-0.45, 0.75, 0.62).normalize().applyQuaternion(back);
    this.uniforms.fill.value.set(0.85, -0.1, 0.45).normalize().applyQuaternion(back);
    this.uniforms.plane.value = this.plane;
    this.uniforms.fade.value = this.fade;
    this.renderer.render(this.scene, this.camera);
    if (active) this.frame = requestAnimationFrame(this.tick);
  }
}
