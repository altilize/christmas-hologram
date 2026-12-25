"""GLSL shaders. All colour output uses premultiplied alpha."""

V = '#version 330\n'
DOT = 'float disc(float a) { return 1. - smoothstep(a, 1., length(gl_PointCoord - .5) * 2.); }\n'

# Shared by solid meshes and particles so both look the same.
SHADE = """
// Procedural studio: soft sky, dark floor, two light panels.
vec3 studio(vec3 d, float rough) {
  vec3 a = mix(vec3(.16, .14, .13), vec3(.62, .68, .78), smoothstep(-.6, .9, d.y));
  float e = mix(.03, .5, rough), k = mix(3.4, .7, rough);
  a += k * vec3(1., .93, .82) * smoothstep(.80 - e, .84 + e, dot(d, normalize(vec3(.6, .7, .6))));
  a += k * .6 * vec3(.7, .84, 1.) * smoothstep(.84 - e, .88 + e, dot(d, normalize(vec3(-.8, .35, .45))));
  return a;
}
float ggx(float nh, float r) { float a = r * r * r * r, d = nh * nh * (a - 1.) + 1.; return a / (3.1416 * d * d); }
vec3 shade(vec3 wp, vec3 n, vec3 c, vec3 m, vec3 eye) {
  if (m.z > .5) return pow(clamp(c, 0., 1.), vec3(1. / 2.2));      // unlit bulbs
  vec3 N = normalize(n), E = normalize(eye - wp);
  if (dot(N, E) < 0.) N = -N;
  float rough = max(m.x, .08), nv = max(dot(N, E), 0.);
  vec3 f0 = mix(vec3(.04), c, m.y), F = f0 + (max(vec3(1. - rough), f0) - f0) * pow(1. - nv, 5.);
  vec3 col = c * (1. - m.y) * studio(N, 1.) * .72 + F * studio(reflect(-E, N), rough) * .85;
  vec3 L[2] = vec3[](normalize(vec3(2., 3.5, 3.)), normalize(vec3(-3., 1.5, -2.)));
  vec3 I[2] = vec3[](vec3(1., .89, .72) * 1.9, vec3(.34, .55, 1.) * 1.2);
  for (int i = 0; i < 2; i++) {
    float nl = max(dot(N, L[i]), 0.);
    vec3 h = normalize(L[i] + E);
    col += (c * (1. - m.y) * .5 + f0 * min(ggx(max(dot(N, h), 0.), rough), 24.) * .25) * I[i] * nl;
  }
  col = col * (2.51 * col + .03) / (col * (2.43 * col + .59) + .14);
  return pow(clamp(col, 0., 1.), vec3(1. / 2.2));
}
"""

PROGRAMS = {
    'back': (
        V
        + """
in vec2 q; out vec2 uv; uniform vec2 cover;
void main() { uv = .5 + (vec2(1. - q.x, 1. - q.y) - .5) * cover; gl_Position = vec4(q * 2. - 1., 0., 1.); }""",
        V
        + """
in vec2 uv; out vec4 o; uniform sampler2D cam; uniform float dim;
void main() { o = vec4(mix(texture(cam, uv).rgb, vec3(.024, .039, .094), dim), 1.); }""",
    ),
    'mesh': (
        V
        + """
in vec3 pos, nor, pos2, nor2, col, mat; uniform mat4 vp, model; uniform float step;
out vec3 wp, n, c, m, lp;
void main() {
  lp = pos; vec4 w = model * vec4(mix(pos, pos2, step), 1.);
  wp = w.xyz; n = mat3(model) * mix(nor, nor2, step); c = col; m = mat; gl_Position = vp * w;
}""",
        V
        + SHADE
        + """
in vec3 wp, n, c, m, lp; out vec4 o; uniform vec3 eye; uniform float solid;
float hash(vec3 p) { return fract(sin(dot(floor(p * 260.), vec3(12.99, 78.23, 37.72))) * 43758.55); }
void main() {
  if (hash(lp) >= solid) discard;                       // grainy dissolve that blends into the particles
  o = vec4(shade(wp, n, c, m, eye), 1.);
}""",
    ),
    'flat': (
        V + 'in vec3 pos; uniform mat4 mvp; void main() { gl_Position = mvp * vec4(pos, 1.); }',
        V + 'out vec4 o; uniform float alpha; void main() { o = vec4(alpha); }',
    ),
    'glass': (
        V
        + """
in vec3 pos; uniform mat4 vp, model; out vec3 wp, n;
void main() { vec4 w = model * vec4(pos, 1.); wp = w.xyz; n = mat3(model) * pos; gl_Position = vp * w; }""",
        V
        + """
in vec3 wp, n; out vec4 o; uniform vec3 eye; uniform float k;
void main() {
  vec3 N = normalize(n), E = normalize(eye - wp); float d = dot(N, E);
  if (d < 0.) discard;
  float rim = pow(1. - d, 2.6), shine = smoothstep(.965, .99, dot(N, normalize(vec3(-.5, .55, .67))));
  float a = clamp(rim * .8 + shine * .8 + .05, 0., 1.) * k;
  o = vec4(mix(vec3(.72, .86, 1.), vec3(1.), clamp(rim + shine, 0., 1.)) * a, a);
}""",
    ),
    'inner': (
        V
        + """
in vec3 seed; uniform mat4 mvp; uniform float time, unit;
void main() {
  float h = (1. - fract(seed.x + time * (.09 + seed.y * .08))) * .62 - .22;
  float lim = sqrt(max(0., .1369 - (h - .06) * (h - .06))), a = seed.z * 6.28 + time * .8;
  gl_Position = mvp * vec4(cos(a) * lim * sqrt(seed.y), h, sin(a) * lim * sqrt(seed.y), 1.);
  gl_PointSize = .018 * unit / gl_Position.w;
}""",
        V + DOT + 'out vec4 o; uniform float k; void main() { o = vec4(disc(.2) * k); }',
    ),
    'lamp': (
        V
        + """
in vec3 pos, col; in float size; uniform mat4 mvp; uniform float time, unit; out vec3 c;
void main() {
  gl_Position = mvp * vec4(pos, 1.);
  c = col * (size > .5 ? .9 + .1 * sin(time * 3.) : .72 + .28 * sin(time * 2.7 + pos.x * 90. + pos.y * 50.));
  gl_PointSize = size * unit / gl_Position.w;
}""",
        V
        + """
in vec3 c; out vec4 o; uniform float k;
void main() { float d = length(gl_PointCoord - .5) * 2.; o = vec4(c * (exp(-d * d * 7.) - .001) * k, 0.); }""",
    ),
    'dust': (
        V
        + SHADE
        + """
in vec3 homeA, norA, colA, matlA, homeB, norB, colB, matlB; in vec4 seed;
uniform vec3 eye; uniform mat4 vp, matA, matB; uniform float scale, blast, morph, time, px, glow, wild; uniform vec3 dust1, dust2;
out vec3 vC; out float vA, vAdd;
vec3 flow(vec3 p, float t) {
  return vec3(sin(p.y * 4.1 + t) + sin(p.z * 7.3 - t * 1.3) * .5, sin(p.z * 3.7 + t * .9) + sin(p.x * 6.9 + t * 1.1) * .5,
              sin(p.x * 4.3 - t * 1.1) + sin(p.y * 7.9 + t * .7) * .5);
}
void main() {
  float m = smoothstep(seed.x * .35, .65 + seed.x * .35, morph);
  vec3 a = (matA * vec4(homeA, 1.)).xyz, b = (matB * vec4(homeB, 1.)).xyz, nA = mat3(matA) * norA, nB = mat3(matB) * norB;
  vec3 p = mix(a, b, m), q = mix(homeA, homeB, m);
  float e = clamp(blast * (1.15 + seed.y * .5) - seed.y * .3, 0., 1.35);
  vec3 dir = normalize(q + (seed.xyz - .5) * .9 + 1e-4);
  p += (dir * (.18 + pow(seed.z, 2.2) * .85) * wild + flow(q * 1.4 + seed.w * .7, time * .7) * .16 + vec3(0., .1, 0.)) * e * scale;
  vC = mix(mix(shade(a, nA, colA, matlA, eye), shade(b, nB, colB, matlB, eye), m), pow(mix(dust1, dust2, seed.w), vec3(1. / 2.2)), clamp(e * .62, 0., .62));
  float spark = step(.965, seed.z) * min(e * 2., 1.);
  vAdd = max(spark, glow * mix(min(e * 3., 1.), 1., m * matlB.z));
  vA = (.95 - .5 * min(e, 1.) * seed.y) * mix(1., .55 + .45 * sin(time * 5. + seed.x * 40.), max(spark, vAdd * .6));
  // Once assembled, hide particles facing away from the camera.
  float face = dot(normalize(mix(nA, nB, m) + 1e-5), normalize(eye - mix(a, b, m)));
  vA *= mix(max(smoothstep(-.2, .1, face), step(.5, mix(matlA.z, matlB.z, m))), 1., min(e * 2.5, 1.));
  gl_Position = vp * vec4(p, 1.);
  gl_PointSize = px * (1.7 + seed.y * 1.7 + spark * 5.) * (1. + e * .35) * mix(clamp(scale * 2.6, 1., 2.2), 1., min(e * 2., 1.));
}""",
        V
        + DOT
        + """
in vec3 vC; in float vA, vAdd; out vec4 o; uniform float alpha;
void main() {
  float a = disc(.35) * vA * alpha;
  if (a < .01) discard;
  o = vec4(vC * a * (1. + vAdd * .3), a * (1. - vAdd * .75));
}""",
    ),
    'snow': (
        V
        + """
in vec4 seed; uniform float fall, sway, time, amount, storm, px; out float vA;
void main() {
  float near = pow(seed.z, 3.);
  float y = 1.1 - fract(seed.y + fall * (.05 + near * .12 + seed.w * .03)) * 2.2;
  float x = fract(seed.x + sway * (.4 + near) + sin(time * .8 + seed.w * 6.3) * .012) * 2.2 - 1.1;
  gl_Position = vec4(x, y, 0., 1.);
  gl_PointSize = px * (3. + near * 15. + seed.w * 2.) * (1. + storm * .3);
  vA = step(seed.w * .999 + .001, amount) * mix(.85, .4, near);
}""",
        V
        + DOT
        + 'in float vA; out vec4 o; void main() { float a = disc(.15) * vA; if (a < .01) discard; o = vec4(a); }',
    ),
    'label': (
        V
        + """
in vec2 q; out vec2 uv; uniform vec4 box;
void main() { uv = vec2(q.x, 1. - q.y); gl_Position = vec4(box.xy + q * box.zw, 0., 1.); }""",
        V
        + """
in vec2 uv; out vec4 o; uniform sampler2D tex; uniform vec2 texel; uniform float k;
void main() {
  float a = texture(tex, uv).r, s = 0.;
  for (int y = -3; y <= 3; y++) for (int x = -3; x <= 3; x++) s += texture(tex, uv + vec2(x, y - 1) * texel * 1.6).r;
  float shade = clamp(s / 16., 0., .75) * k;
  o = vec4(vec3(1., .96, .89) * a * k, max(a * k, shade));
}""",
    ),
}
