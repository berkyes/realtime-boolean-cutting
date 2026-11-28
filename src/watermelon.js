// Watermelon materials: a line-by-line port of the Blender node trees `Watermelon_Rind` (outer skin) and
// `Watermelon_Flesh` (the cut face), including the node groups `Triplanar_Rind`, `Triplanar_Flesh` and
// `Triplanar_Flesh_Seedless`.
//
// Everything is computed in the watermelon's object space in BLENDER axes (Z up), exactly like the Blender
// `Texture Coordinate > Object` output. main.js puts the meshes in a group rotated -90° around X, so these
// coordinates are the same numbers as in Blender.
//
// The dynamic boolean is done per pixel instead of by rebuilding the mesh:
//  * the skin (cube) discards every pixel that lies inside the cutter sphere
//  * the cut face is the inside (back faces) of the cutter sphere, drawn only where it lies inside the cube
// so moving / scaling the cutter re-cuts instantly, and the depth below the skin (which drives all the rind
// layers) is exact because the cube is the same analytic superellipsoid the Blender shader measures against.
import * as THREE from 'three';

// rounded cube = superellipsoid |x|^n + |y|^n + |z|^n = A^n (fitted to the Blender mesh: max error 0.0097 m)
export const SE_A = 0.9963283538818359;
export const SE_N = 6.7;

// Blender values (read from the .blend). Exposed so the panel can tweak them live.
export const WM = {
  // Watermelon_Rind
  rindNormal: 0.7, // Triplanar_Rind > Normal Strength
  rindRough: 0.2, // outer material roughness (Blender: 0.2364)
  // Watermelon_Flesh
  fleshRough: 0.1318,
  fleshScale: 1.25, // Triplanar_Flesh > Scale (Blender: 0.9)
  fleshSharp: 4.0, // Triplanar_Flesh > Sharpness
  normalRind: 0.15, normalFlesh: 1.0, // NormalStrength map range (rind area -> flesh area)
  fleshMask: [0.105, 0.145], // FleshMask: depth where the inner rind layers turn into red flesh
  seedZone: [0.21, 0.29], // SeedZone: depth where seeds fade in
  lipBlend: [0.035, 0.058], // LipBlend: depth where the real rind texture fades into the ramp layers
  lipDark: [0.006, 0.045], // LipDarkFac range
  lipDarkMax: 0.85, // LipDarkFac > To Max
  lipDarkColor: [0.018, 0.085, 0.016], // LipDarken > B (linear)
  wobble: 0.01, // Map Range on the noise: +/- this many m on the depth
  hueSat: 1.05, // Hue/Saturation/Value > Saturation
  // RindRamp (positions are depth / 0.3 m, colours linear) — LINEAR interpolation
  ramp: [
    [0.0, [0.012, 0.07, 0.012]], [0.1333, [0.02, 0.11, 0.018]], [0.1733, [0.09, 0.26, 0.05]],
    [0.2067, [0.33, 0.56, 0.18]], [0.2467, [0.64, 0.78, 0.42]], [0.2933, [0.82, 0.88, 0.64]],
    [0.3467, [0.9, 0.82, 0.66]], [0.3933, [0.9, 0.42, 0.36]], [0.4533, [0.82, 0.12, 0.1]],
  ],
};

// ------------------------------------------------------------------ GLSL
const COMMON = /* glsl */ `
uniform mat4 uWorldToObj;   // world -> watermelon object space (Blender axes)
uniform mat4 uObjToWorld;
uniform float uCutOn;
varying vec3 vObjPos;
const float SE_A = ${SE_A.toFixed(10)};
const float SE_N = ${SE_N.toFixed(4)};
float seR(vec3 p) { vec3 a = abs(p); return pow(pow(a.x, SE_N) + pow(a.y, SE_N) + pow(a.z, SE_N), 1.0 / SE_N); }
vec3 seGrad(vec3 p) { return sign(p) * pow(abs(p), vec3(SE_N - 1.0)); }

// ---- every fruit uses the watermelon's rounded cube; uFruit only picks the material
// (0 watermelon, 1 orange, 2 kiwi, 3 pomegranate, 4 strawberry)
#ifdef WM_FRUIT
#define uFruit float(WM_FRUIT)   // compiled in: the other fruits' code is removed by the compiler
#else
uniform float uFruit;
#endif
float fruitR(vec3 d) { return SE_A / seR(d); }
vec3 fruitN(vec3 p) { return normalize(seGrad(p)); }                 // outward skin normal
float fruitDepth(vec3 p) { return SE_A - seR(p); }                    // metres below the skin

// ---- cutter shapes: signed distance functions matching the meshes in cutterGeometry (unit size).
// uCutMat takes melon object space into the cutter's local space (position + rotation only, metres); uCutSize is
// its size on each local axis, so the cutter can be stretched along one axis.
//  * cube: exact box with those half-sizes;  sphere: ellipsoid (close bound);
//  * cone / torus / pyramid: the unit shape times the smallest size (a conservative bound: the inside test is exact,
//    only the edge-softness width is approximate when stretched).
uniform mat4 uCutMat;
uniform vec3 uCutSize;
#ifdef WM_SHAPE
#define uCutShape float(WM_SHAPE) // compiled in: only the current cutter's distance function remains
#else
uniform float uCutShape;    // 0 sphere, 1 cube, 2 cone, 3 torus, 4 pyramid
#endif
// The cutter mesh is flat triangles, so curved cutters lie slightly inside their ideal shape.
// uCutEps = that sag (measured in main.js): the skin is kept that far into the cutter, so no crack opens.
// (The cut face side needs no margin: it is trimmed at the exact skin mesh, see skinMeshR.)
uniform float uCutEps;
float dot2(vec2 v) { return dot(v, v); }
float sdBox(vec3 p) { vec3 q = abs(p) - 1.0; return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0); }
// capped cone along Y: radius 1 at y = -1, apex at y = +1 (three.js ConeGeometry(1, 2))
float sdCone(vec3 p) {
  float h = 1.0, r1 = 1.0, r2 = 0.0;
  vec2 q = vec2(length(p.xz), p.y), k1 = vec2(r2, h), k2 = vec2(r2 - r1, 2.0 * h);
  vec2 ca = vec2(q.x - min(q.x, (q.y < 0.0) ? r1 : r2), abs(q.y) - h);
  vec2 cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / dot2(k2), 0.0, 1.0);
  float s = (cb.x < 0.0 && ca.y < 0.0) ? -1.0 : 1.0;
  return s * sqrt(min(dot2(ca), dot2(cb)));
}
// torus in the XY plane (three.js TorusGeometry(0.7, 0.3))
float sdTorus(vec3 p) { return length(vec2(length(p.xy) - 0.7, p.z)) - 0.3; }
// square pyramid: base 2 x 2 at y = -1, apex at y = +1 (exact, after Inigo Quilez)
float sdPyramid(vec3 p) {
  p = vec3(p.x * 0.5, (p.y + 1.0) * 0.5, p.z * 0.5);
  float h = 1.0, m2 = h * h + 0.25;
  p.xz = abs(p.xz);
  p.xz = (p.z > p.x) ? p.zx : p.xz;
  p.xz -= 0.5;
  vec3 q = vec3(p.z, h * p.y - 0.5 * p.x, h * p.x + 0.5 * p.y);
  float s = max(-q.x, 0.0);
  float t = clamp((q.y - 0.5 * p.z) / (m2 + 0.25), 0.0, 1.0);
  float a = m2 * (q.x + s) * (q.x + s) + q.y * q.y;
  float b = m2 * (q.x + 0.5 * t) * (q.x + 0.5 * t) + (q.y - m2 * t) * (q.y - m2 * t);
  float d2 = min(q.y, -q.x * m2 - q.y * 0.5) > 0.0 ? 0.0 : min(a, b);
  return 2.0 * sqrt((d2 + q.z * q.z) / m2) * sign(max(q.z, -p.y));
}
// signed distance (m) from a melon object-space point to the cutter: < 0 inside
float cutSdf(vec3 pObj) {
  vec3 q = (uCutMat * vec4(pObj, 1.0)).xyz, s = uCutSize;
  if (uCutShape > 0.5 && uCutShape < 1.5) {          // box with half-sizes s (exact)
    vec3 b = abs(q) - s; return length(max(b, 0.0)) + min(max(b.x, max(b.y, b.z)), 0.0);
  }
  if (uCutShape < 0.5) {                             // ellipsoid with radii s
    float k0 = length(q / s), k1 = length(q / (s * s));
    return k1 > 1e-6 ? k0 * (k0 - 1.0) / k1 : -min(s.x, min(s.y, s.z));
  }
  vec3 u = q / s; float m = min(s.x, min(s.y, s.z));
  if (uCutShape < 2.5) return sdCone(u) * m;
  if (uCutShape < 3.5) return sdTorus(u) * m;
  return sdPyramid(u) * m;
}
// normal of the cut face: points INTO the cutter (the removed side), from the SDF gradient.
// Shapes with sharp edges of their own (cube, cone rim, pyramid) take the gradient over a neighbourhood the size of
// the edge softness: on a flat face that changes nothing (the distance is linear there), but across the cutter's
// own edges the normal now rolls smoothly from one face to the next instead of creasing.
uniform float uEdgeSoft;
vec3 cutInwardN(vec3 p) {
  const vec2 k = vec2(1.0, -1.0);
  bool sharp = (uCutShape > 0.5 && uCutShape < 2.5) || uCutShape > 3.5;
  float h = sharp ? max(uEdgeSoft * 0.6, 0.0004) : 0.0004;
  return -normalize(k.xyy * cutSdf(p + k.xyy * h) + k.yyx * cutSdf(p + k.yyx * h) +
                    k.yxy * cutSdf(p + k.yxy * h) + k.xxx * cutSdf(p + k.xxx * h));
}
`;

const VERT_PARS = COMMON;
const VERT_MAIN = /* glsl */ `
#include <project_vertex>
vObjPos = (uWorldToObj * modelMatrix * vec4(transformed, 1.0)).xyz;
`;

// the boolean test (shared by colour and shadow passes)
const CLIP = /* glsl */ `
#ifdef WM_CUT
  if (uCutOn < 0.5 || length(vObjPos) > skinMeshR(vObjPos)) discard;      // cut face: only inside the skin MESH
#else
  if (uCutOn > 0.5 && cutSdf(vObjPos) < -uCutEps) discard;               // skin: carved by the cutter
#endif
`;

// Blender noise (gpu_shader_material_noise.glsl): Jenkins lookup3 hash, Perlin, fBm, Noise Texture colour
const NOISE = /* glsl */ `
uint wm_rot(uint x, uint k) { return (x << k) | (x >> (32u - k)); }
#define WM_FINAL(a, b, c) { c ^= b; c -= wm_rot(b, 14u); a ^= c; a -= wm_rot(c, 11u); b ^= a; b -= wm_rot(a, 25u); \
  c ^= b; c -= wm_rot(b, 16u); a ^= c; a -= wm_rot(c, 4u); b ^= a; b -= wm_rot(a, 14u); c ^= b; c -= wm_rot(b, 24u); }
uint wm_hash3(uint kx, uint ky, uint kz) { uint a, b, c; a = b = c = 0xdeadbeefu + (3u << 2u) + 13u; c += kz; b += ky; a += kx; WM_FINAL(a, b, c); return c; }
uint wm_hash2(uint kx, uint ky) { uint a, b, c; a = b = c = 0xdeadbeefu + (2u << 2u) + 13u; b += ky; a += kx; WM_FINAL(a, b, c); return c; }
float wm_hashf2(vec2 k) { return float(wm_hash2(floatBitsToUint(k.x), floatBitsToUint(k.y))) / float(0xFFFFFFFFu); }
float wm_negif(float v, uint c) { return c != 0u ? -v : v; }
float wm_grad(uint h, float x, float y, float z) {
  h &= 15u; float u = h < 8u ? x : y; float vt = (h == 12u || h == 14u) ? x : z; float v = h < 4u ? y : vt;
  return wm_negif(u, h & 1u) + wm_negif(v, h & 2u);
}
float wm_fade(float t) { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }
float wm_perlin(vec3 p) {
  vec3 fl = floor(p), f = p - fl; ivec3 I = ivec3(fl);
  uint X = uint(I.x), Y = uint(I.y), Z = uint(I.z);
  float u = wm_fade(f.x), v = wm_fade(f.y), w = wm_fade(f.z);
  float v0 = wm_grad(wm_hash3(X, Y, Z), f.x, f.y, f.z);
  float v1 = wm_grad(wm_hash3(X + 1u, Y, Z), f.x - 1.0, f.y, f.z);
  float v2 = wm_grad(wm_hash3(X, Y + 1u, Z), f.x, f.y - 1.0, f.z);
  float v3 = wm_grad(wm_hash3(X + 1u, Y + 1u, Z), f.x - 1.0, f.y - 1.0, f.z);
  float v4 = wm_grad(wm_hash3(X, Y, Z + 1u), f.x, f.y, f.z - 1.0);
  float v5 = wm_grad(wm_hash3(X + 1u, Y, Z + 1u), f.x - 1.0, f.y, f.z - 1.0);
  float v6 = wm_grad(wm_hash3(X, Y + 1u, Z + 1u), f.x, f.y - 1.0, f.z - 1.0);
  float v7 = wm_grad(wm_hash3(X + 1u, Y + 1u, Z + 1u), f.x - 1.0, f.y - 1.0, f.z - 1.0);
  return mix(mix(mix(v0, v1, u), mix(v2, v3, u), v), mix(mix(v4, v5, u), mix(v6, v7, u), v), w);
}
float wm_snoise(vec3 p) { return 0.9820 * wm_perlin(p); }
// fBm, integer detail, normalize = true (Blender noise_fbm).
// px = noise cells per screen pixel at the first octave. Octaves finer than ~2 px are left out (they only alias);
// their amplitude still counts in maxamp, so the normalisation (overall contrast) stays exactly Blender's.
float wm_fbm(vec3 p, int detail, float rough, float px) {
#ifdef WM_PROF_NONOISE
  return 0.5;
#endif
  float fscale = 1.0, amp = 1.0, maxamp = 0.0, sum = 0.0;
  for (int i = 0; i <= 15; i++) {
    if (i > detail) break;
    float lod = 1.0 - smoothstep(0.25, 0.5, px * fscale);
#ifdef WM_LOW
    if (i > 2) lod = 0.0;
#endif
    if (lod > 0.0) sum += wm_snoise(fscale * p) * amp * lod;
    maxamp += amp; amp *= rough; fscale *= 2.0;
  }
  return 0.5 * sum / maxamp + 0.5;
}
vec3 wm_offset(float seed) {
  return vec3(100.0 + wm_hashf2(vec2(seed, 0.0)) * 100.0, 100.0 + wm_hashf2(vec2(seed, 1.0)) * 100.0,
              100.0 + wm_hashf2(vec2(seed, 2.0)) * 100.0);
}
vec3 wm_noiseColor(vec3 p, int detail, float rough, float px) {
  return vec3(wm_fbm(p, detail, rough, px), wm_fbm(p + wm_offset(1.0), detail, rough, px), wm_fbm(p + wm_offset(2.0), detail, rough, px));
}
`;

// Blender colour helpers
const BLENDER = /* glsl */ `
float wm_smooth(float v, float a, float b) { float t = clamp((v - a) / (b - a), 0.0, 1.0); return (3.0 - 2.0 * t) * t * t; }
float wm_lin(float v, float a, float b) { return clamp((v - a) / (b - a), 0.0, 1.0); }
vec3 wm_overlay(float fac, vec3 c1, vec3 c2) {
  float facm = 1.0 - fac; vec3 o = c1;
  o.r = o.r < 0.5 ? o.r * (facm + 2.0 * fac * c2.r) : 1.0 - (facm + 2.0 * fac * (1.0 - c2.r)) * (1.0 - o.r);
  o.g = o.g < 0.5 ? o.g * (facm + 2.0 * fac * c2.g) : 1.0 - (facm + 2.0 * fac * (1.0 - c2.g)) * (1.0 - o.g);
  o.b = o.b < 0.5 ? o.b * (facm + 2.0 * fac * c2.b) : 1.0 - (facm + 2.0 * fac * (1.0 - c2.b)) * (1.0 - o.b);
  return o;
}
vec3 wm_rgb2hsv(vec3 c) {
  float cmax = max(c.r, max(c.g, c.b)), cmin = min(c.r, min(c.g, c.b)), cdelta = cmax - cmin;
  float v = cmax, s = cmax != 0.0 ? cdelta / cmax : 0.0, h = 0.0;
  if (s != 0.0) {
    vec3 cc = (vec3(cmax) - c) / cdelta;
    if (c.r == cmax) h = cc.b - cc.g; else if (c.g == cmax) h = 2.0 + cc.r - cc.b; else h = 4.0 + cc.g - cc.r;
    h /= 6.0; if (h < 0.0) h += 1.0;
  }
  return vec3(h, s, v);
}
vec3 wm_hsv2rgb(vec3 hsv) {
  float h = hsv.x, s = hsv.y, v = hsv.z;
  if (s == 0.0) return vec3(v);
  if (h == 1.0) h = 0.0;
  h *= 6.0; float i = floor(h), f = h - i;
  vec3 rgb = vec3(f);
  float p = v * (1.0 - s), q = v * (1.0 - (s * f)), t = v * (1.0 - (s * (1.0 - f)));
  if (i == 0.0) rgb = vec3(v, t, p); else if (i == 1.0) rgb = vec3(q, v, p); else if (i == 2.0) rgb = vec3(p, v, t);
  else if (i == 3.0) rgb = vec3(p, q, v); else if (i == 4.0) rgb = vec3(t, p, v); else rgb = vec3(v, p, q);
  return rgb;
}
vec3 wm_hueSat(vec3 col, float sat) { vec3 hsv = wm_rgb2hsv(col); hsv.x = fract(hsv.x + 0.5 + 0.5); hsv.y = clamp(hsv.y * sat, 0.0, 1.0); return wm_hsv2rgb(hsv); }
`;

// node group Triplanar_Rind: Blender box projection (blend 1.0) of the skin's Generated -> Mapping(+0.5) coords,
// evaluated at the point projected radially onto the outer skin with the skin's own normal
const TRI_RIND = /* glsl */ `
uniform sampler2D tRind, tRindN;
uniform float uRindRepeat;
// dx / dy: screen derivatives of the texture coordinate (p / (2A)), taken outside any branch
void triRind(vec3 p, vec3 shadeN, float strength, vec3 dx, vec3 dy, out vec3 col, out vec3 nObj) {
  float r = seR(p);
  // Blender: Generated -> Mapping(+0.5) = p / (2A) + 1. uRindRepeat = tiles per metre (default 1 / (2A), i.e. Blender)
  vec3 co = p * (SE_A / r) * uRindRepeat + 1.0;
  dx *= uRindRepeat * 2.0 * SE_A; dy *= uRindRepeat * 2.0 * SE_A;   // callers pass d(p) / (2A)
  vec3 sn = normalize(seGrad(p));
  vec3 an = abs(sn); vec3 w = an / (an.x + an.y + an.z);
  float cx = sn.x < 0.0 ? 1.0 : 0.0, cy = sn.y > 0.0 ? 1.0 : 0.0, cz = sn.z > 0.0 ? 1.0 : 0.0;
  vec2 uvx = vec2(mix(co.y, 1.0 - co.y, cx), co.z);
  vec2 uvy = vec2(mix(co.x, 1.0 - co.x, cy), co.z);
  vec2 uvz = vec2(mix(co.y, 1.0 - co.y, cz), co.x);
  vec2 xdx = dx.yz, xdy = dy.yz, ydx = dx.xz, ydy = dy.xz, zdx = dx.yx, zdy = dy.yx;
  // projections with (almost) no weight are skipped: on flat faces only one of the three is sampled
  col = vec3(0.0); vec3 tx = vec3(0.0), ty = vec3(0.0), tz = vec3(0.0);
  if (w.x > 0.002) { col += textureGrad(tRind, uvx, xdx, xdy).rgb * w.x; tx = textureGrad(tRindN, uvx, xdx, xdy).xyz * 2.0 - 1.0; }
  if (w.y > 0.002) { col += textureGrad(tRind, uvy, ydx, ydy).rgb * w.y; ty = textureGrad(tRindN, uvy, ydx, ydy).xyz * 2.0 - 1.0; }
  if (w.z > 0.002) { col += textureGrad(tRind, uvz, zdx, zdy).rgb * w.z; tz = textureGrad(tRindN, uvz, zdx, zdy).xyz * 2.0 - 1.0; }
  col /= max(w.x * step(0.002, w.x) + w.y * step(0.002, w.y) + w.z * step(0.002, w.z), 1e-4);
  vec3 pert = w.x * vec3(0.0, tx.x * (1.0 - 2.0 * cx), tx.y)
            + w.y * vec3(ty.x * (1.0 - 2.0 * cy), 0.0, ty.y)
            + w.z * vec3(tz.y, tz.x * (1.0 - 2.0 * cz), 0.0);
  nObj = normalize(shadeN + strength * pert);
}
`;

// node groups Triplanar_Flesh / Triplanar_Flesh_Seedless: pow(|N|, sharpness) weights, X->(y,z) Y->(x,z) Z->(x,y)
const TRI_FLESH = /* glsl */ `
uniform sampler2D tFlesh, tFleshN, tFleshS, tFleshSN;
uniform float uFleshScale, uFleshSharp;
// dx / dy: screen derivatives of the object position, taken outside any branch
void triTex(sampler2D tc, sampler2D tn, vec3 p, vec3 N, float scale, float sharp, vec3 dx, vec3 dy, out vec3 col, out vec3 pert) {
  vec3 q = p * scale; dx *= scale; dy *= scale;
  vec3 pw = pow(abs(N), vec3(sharp)); vec3 w = pw / (pw.x + pw.y + pw.z);
  vec2 ux = q.yz, uy = q.xz, uz = q.xy;
  // projections with (almost) no weight are skipped: on flat faces only one of the three is sampled
  col = vec3(0.0); vec3 tx = vec3(0.0), ty = vec3(0.0), tz = vec3(0.0);
  if (w.x > 0.002) { col += textureGrad(tc, ux, dx.yz, dy.yz).rgb * w.x; tx = textureGrad(tn, ux, dx.yz, dy.yz).xyz * 2.0 - 1.0; }
  if (w.y > 0.002) { col += textureGrad(tc, uy, dx.xz, dy.xz).rgb * w.y; ty = textureGrad(tn, uy, dx.xz, dy.xz).xyz * 2.0 - 1.0; }
  if (w.z > 0.002) { col += textureGrad(tc, uz, dx.xy, dy.xy).rgb * w.z; tz = textureGrad(tn, uz, dx.xy, dy.xy).xyz * 2.0 - 1.0; }
  col /= max(w.x * step(0.002, w.x) + w.y * step(0.002, w.y) + w.z * step(0.002, w.z), 1e-4);
  pert = w.x * vec3(0.0, tx.x, tx.y) + w.y * vec3(ty.x, 0.0, ty.y) + w.z * vec3(tz.x, tz.y, 0.0);
}
void triFlesh(vec3 p, vec3 N, sampler2D tc, sampler2D tn, vec3 dx, vec3 dy, out vec3 col, out vec3 pert) {
  triTex(tc, tn, p, N, uFleshScale, uFleshSharp, dx, dy, col, pert);
}
`;

const RAMP_N = WM.ramp.length;
const FLESH_PARS = /* glsl */ `
uniform float uWobble, uHueSat, uNormalRind, uNormalFlesh, uLipDarkMax;
uniform vec2 uFleshMask, uSeedZone, uLipBlend, uLipDark;
uniform vec3 uLipDarkColor;
uniform float uRampPos[${RAMP_N}];
uniform vec3 uRampCol[${RAMP_N}];
vec3 rindRamp(float t) {
  if (t <= uRampPos[0]) return uRampCol[0];
  for (int i = 1; i < ${RAMP_N}; i++) {
    if (t <= uRampPos[i]) return mix(uRampCol[i - 1], uRampCol[i], (t - uRampPos[i - 1]) / (uRampPos[i] - uRampPos[i - 1]));
  }
  return uRampCol[${RAMP_N - 1}];
}
`;

// Soft cut edge (like a small bevel, shading only): within uEdgeSoft of the edge the normal bends toward the
// halfway normal of the two surfaces. Skin and cut face both reach that same normal at the edge, so the light
// rolls over it instead of breaking. `d` is how far this point is from the other surface, measured along that other
// surface's normal; dividing by sin(angle between the surfaces) turns it into the distance from the edge along
// this surface, so shallow and steep cuts get the same bevel width.
const EDGE_GLSL = /* glsl */ `
vec3 edgeSoften(vec3 n, vec3 other, float d) {
  if (uEdgeSoft <= 0.0) return n;
  float sinA = max(length(cross(n, other)), 0.2);
  float t = smoothstep(0.0, uEdgeSoft, max(d, 0.0) / sinA);
  return t >= 1.0 ? n : normalize(mix(normalize(n + other), n, t));
}
`;

// ------------------------------------------------------------------ other fruits: skin + cross-section
// Each fruit: a skin texture (Codex) projected triplanar on the skin, and a cut face built from its real anatomy:
// the skin texture carries over the cut rim, then layers by depth and distance from the fruit's axis, plus
// structure (orange segments, kiwi seed ring, pomegranate chambers, strawberry strands) placed in 3D so it stays
// put when the cutter moves. The flesh texture (Codex) gives the fine juicy detail.
const FRUIT_GLSL = /* glsl */ `
uniform sampler2D tSkin, tSkinN, tFFlesh, tFFleshN;
uniform float uSkinScale, uFFleshScale;
// baked noise: a tileable 64^3 gradient-noise texture (8 lattice cells per period, see createNoiseTexture). One
// trilinear texture read per octave instead of Perlin's 8 hashes + blends. Same fBm structure as wm_fbm.
uniform highp sampler3D tNoise;
float tnoise(vec3 p) { return textureLod(tNoise, p * 0.125, 0.0).r * 2.0 - 1.0; }
float tfbm(vec3 p, int detail, float rough, float px) {
  float fscale = 1.0, amp = 1.0, maxamp = 0.0, sum = 0.0;
  for (int i = 0; i <= 15; i++) {
    if (i > detail) break;
    float lod = 1.0 - smoothstep(0.25, 0.5, px * fscale);
#ifdef WM_LOW
    if (i > 2) lod = 0.0;
#endif
    if (lod > 0.0) sum += tnoise(fscale * p) * amp * lod;
    maxamp += amp; amp *= rough; fscale *= 2.0;
  }
  return 0.5 * sum / maxamp + 0.5;
}
float wm_hcf(ivec3 c, uint s) { return float(wm_hash3(uint(c.x) + s * 0x9E3779B9u, uint(c.y) ^ (s * 0x85EBCA6Bu), uint(c.z))) / 4294967295.0; }
// distance (in cell units) from p to the nearest wall of a 3D Voronoi cell pattern
float voronoiWall(vec3 p) {
  vec3 ip = floor(p), fp = p - ip, s = step(0.5, fp) - 1.0;   // -1 or 0 per axis: the 2x2x2 block around the nearest corner
  float d1 = 9.0, d2 = 9.0;
  for (int k = 0; k <= 1; k++) for (int j = 0; j <= 1; j++) for (int i = 0; i <= 1; i++) {
    vec3 o = s + vec3(float(i), float(j), float(k)); ivec3 c = ivec3(ip + o);
    vec3 r = o + 0.15 + 0.7 * vec3(wm_hcf(c, 1u), wm_hcf(c, 2u), wm_hcf(c, 3u)) - fp;
    float d = dot(r, r);
    if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) d2 = d;
  }
  return 0.5 * (sqrt(d2) - sqrt(d1));
}
vec3 fruitAxis() { return ((uFruit > 1.5 && uFruit < 2.5) || uFruit > 3.5) ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0); }

void fruitSkin(vec3 p, vec3 N, vec3 dx, vec3 dy, out vec3 col, out vec3 n, inout float rough) {
  vec3 pert;
  triTex(tSkin, tSkinN, p, N, uSkinScale, 4.0, dx, dy, col, pert);
  n = normalize(N + uRindNormal * pert);
}

void fruitFlesh(vec3 p, vec3 Ng, vec3 Ns, float depth, float px, vec3 dx, vec3 dy, out vec3 col, out vec3 n, inout float rough) {
  vec3 ax = fruitAxis();
  vec3 e1 = abs(ax.z) > 0.5 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0), e2 = cross(ax, e1);
  float h = dot(p, ax); vec3 rv = p - ax * h; float rho = length(rv);
  float phi = atan(dot(rv, e2), dot(rv, e1));
  float rr = rho / max(rho + depth, 1e-4);              // 0 on the axis -> 1 at the skin, across the fruit
  vec3 fc, fp; triTex(tFFlesh, tFFleshN, p, Ng, uFFleshScale, 4.0, dx, dy, fc, fp);
  vec3 sc, sp; triTex(tSkin, tSkinN, p, Ng, uSkinScale, 4.0, dx, dy, sc, sp);
  float nz = tfbm(p * 12.0, 3, 0.5, px * 12.0);
  float pk = 1.0;
  vec3 c;
  if (uFruit < 1.5) {
    // ORANGE: zest, white pith, juicy segments with pale membranes, white core
    float d = depth + (nz - 0.5) * 0.012;
    vec3 pith = vec3(0.88, 0.80, 0.58) * (0.9 + 0.2 * tfbm(p * 40.0, 3, 0.5, px * 40.0));
    float N = 11.0, ph = phi + (tfbm(p * 3.0, 2, 0.5, 0.0) - 0.5) * 0.12;
    float f = fract(ph * N / 6.2831853);
    float wall = min(f, 1.0 - f) * 6.2831853 / N * rho;
    // The membranes are flat sheets fanning out from the axis. Where the cut runs almost along one (e.g. a vertical
    // cut through the centre) it would only graze a thin film, so fade them there instead of painting a white smear.
    vec3 sheetN = rho > 1e-4 ? normalize(cross(ax, rv)) : Ng;
    float crossing = 1.0 - smoothstep(0.55, 0.9, abs(dot(Ng, sheetN)));
    wall += (1.0 - crossing) * 0.05;
    // soft, slightly translucent membranes: a gentle centre line fading into a wider glow (no hard edge)
    // wider and softer than a hairline; the core also widens with the pixel size so distant lines never get jagged
    float wCore = max(0.009, px * 1.5), wGlow = max(0.026, px * 3.0);
    float memb = 0.55 * exp(-pow(wall / wCore, 2.0)) + 0.25 * exp(-pow(wall / wGlow, 2.0));
    float core = 1.0 - smoothstep(0.03, 0.12, rho + (nz - 0.5) * 0.03);
    float ring = 0.5 * exp(-pow((d - 0.085) / 0.009, 2.0));
    vec3 pulp = fc * vec3(1.05, 0.96, 0.9);
    vec3 membC = mix(pith, pulp, 0.3);
    c = mix(pulp, membC, clamp(memb + ring, 0.0, 1.0));
    c = mix(c, pith, core);
    c = mix(pith, c, smoothstep(0.06, 0.1, d));
    c = mix(sc, c, smoothstep(0.008, 0.024, d));
    rough = mix(0.4, 0.1, smoothstep(0.07, 0.09, d) * (1.0 - memb));
    pk = mix(0.3, 1.0, smoothstep(0.07, 0.09, d)) * (1.0 - 0.6 * memb);
  } else if (uFruit < 2.5) {
    // KIWI: thin brown skin, green flesh with rays, a shell of small black seeds, pale core. Built around the
    // centre POINT (not an axis), so a cut along any axis shows a natural ring section and nothing stretches.
    float R3 = length(p); vec3 u = p / max(R3, 1e-4);
    float sr = R3 / (SE_A / seR(u));                     // 0 at the centre -> 1 at the skin, in every direction
    float pxA = px / max(R3, 1e-3);                      // pixel size in direction space
    float ray = tfbm(u * 16.0, 3, 0.5, pxA * 16.0);    // constant along each ray from the centre
    float streak = smoothstep(0.55, 0.8, ray) * smoothstep(0.3, 0.5, sr) * (1.0 - smoothstep(0.85, 1.0, sr));
    vec3 green = fc * mix(1.0, 1.55, streak);
    float coreR = 0.25 + 0.06 * (tfbm(u * 5.0, 2, 0.5, 0.0) - 0.5) * 2.0;
    float core = 1.0 - smoothstep(coreR - 0.035, coreR + 0.02, sr);
    vec3 coreC = vec3(0.78, 0.82, 0.40) * (0.92 + 0.15 * tfbm(p * 25.0, 3, 0.5, px * 25.0));
    c = mix(green, coreC, core);
    // seeds: one (or none) per cell of a 3D grid, kept only inside a shell around the core, long axis pointing
    // away from the centre
    float seed = 0.0, eMin = 9.0;
    if (sr > 0.2 && sr < 0.56) {
      const float cell = 0.034;
      ivec3 ci = ivec3(floor(p / cell));
      for (int k = -1; k <= 1; k++) for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
        ivec3 cc = ci + ivec3(i, j, k);
        if (wm_hcf(cc, 4u) > 0.72) continue;
        vec3 c3 = (vec3(cc) + 0.15 + 0.7 * vec3(wm_hcf(cc, 1u), wm_hcf(cc, 2u), wm_hcf(cc, 3u))) * cell;
        float cr = length(c3); vec3 cu = c3 / max(cr, 1e-4);
        float csr = cr / (SE_A / seR(cu));
        if (csr < 0.29 || csr > 0.40 + 0.05 * wm_hcf(cc, 5u)) continue;
        vec3 t1 = normalize(cross(cu, abs(cu.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0))), t2 = cross(cu, t1);
        vec3 dv = p - c3;
        float e = pow(dot(dv, cu) / 0.021, 2.0) + pow(dot(dv, t1) / 0.0075, 2.0) + pow(dot(dv, t2) / 0.011, 2.0);
        // soft edge, widened by the pixel size so small or distant seeds stay smooth (no jaggies / flicker)
        float aaE = 2.0 * sqrt(max(e, 1e-4)) * px / 0.0075;
        seed = max(seed, 1.0 - smoothstep(0.55 - aaE, 1.1 + aaE, e));
        eMin = min(eMin, e);
      }
    }
    // faint jelly halo around each seed, then the seed: near-black middle shading to dark brown at its rim
    float halo = (1.0 - smoothstep(1.0, 2.6, eMin)) * (1.0 - seed);
    c = mix(c, c * vec3(1.12, 1.15, 0.95) + vec3(0.03, 0.04, 0.0), halo * 0.45);
    vec3 seedC = mix(vec3(0.010, 0.008, 0.005), vec3(0.06, 0.04, 0.018), smoothstep(0.1, 1.0, eMin));
    c = mix(c, seedC, seed);
    c = mix(sc * 0.8, c, smoothstep(0.004, 0.012, depth));
    rough = mix(0.16, 0.22, seed); pk = 1.0 - 0.8 * seed;
  } else if (uFruit < 3.5) {
    // POMEGRANATE: leathery rind, thick cream pith, clusters of arils between pale membranes
    float d = depth + (nz - 0.5) * 0.016;
#ifdef WM_LOW
    vec3 pith = vec3(0.84, 0.72, 0.48) * 0.99;
#else
    vec3 pith = vec3(0.84, 0.72, 0.48) * (0.88 + 0.22 * tfbm(p * 30.0, 3, 0.5, px * 30.0));
#endif
    // a few big chambers: ~7 wavy walls radiating from the centre + some large, warped cross walls
    vec3 wq = p + 0.18 * (vec3(tfbm(p * 2.0, 2, 0.5, 0.0), tfbm(p * 2.0 + 7.1, 2, 0.5, 0.0), tfbm(p * 2.0 + 3.7, 2, 0.5, 0.0)) - 0.5);
    float Ns = 7.0, f = fract((phi + (tfbm(p * 1.6, 3, 0.5, 0.0) - 0.5) * 0.9) * Ns / 6.2831853);
    float sector = min(f, 1.0 - f) * 6.2831853 / Ns * rho;
    // radial walls are flat sheets: fade them where the cut runs almost along one (no white smear)
    vec3 sheetN = rho > 1e-4 ? normalize(cross(ax, rv)) : Ng;
    sector += (1.0 - (1.0 - smoothstep(0.55, 0.9, abs(dot(Ng, sheetN))))) * 0.05;
    float cross_ = voronoiWall(wq * 1.35) / 1.35;
    float wall = min(sector, cross_ + 0.003);
    // thin papery walls (3-11 mm): crisp edges softened by about a pixel only (no glow)
    float thick = mix(0.003, 0.011, tfbm(p * 5.0, 2, 0.5, 0.0));
    // middle ground between crisp and glowing: a ~7 mm soft edge plus a faint narrow sheen beside the wall
    float aa = max(px * 1.2, 0.0008);
    float memb = 1.0 - smoothstep(thick - 0.003, thick + 0.004 + aa, wall);
    float sheen = 0.22 * exp(-pow(max(wall - thick, 0.0) / 0.012, 2.0));
    float centre = 1.0 - smoothstep(0.025, 0.07, rho + (tfbm(p * 8.0, 3, 0.5, 0.0) - 0.5) * 0.06);   // small, irregular pith centre
    // matte cream membrane with fine fibres along the wall, a touch pinker where it is thinnest
#ifdef WM_LOW
    const float fib = 0.5;
#else
    float fib = tfbm(p * 70.0, 3, 0.5, px * 70.0);
#endif
    vec3 membC = vec3(0.80, 0.68, 0.45) * (0.8 + 0.32 * fib);
    membC = mix(membC, vec3(0.86, 0.60, 0.48), 0.3 * (1.0 - smoothstep(0.003, 0.008, thick)));
    // arils pressed against a wall or the pith sit in its shadow (contact darkening)
    float pithEdge = smoothstep(0.075, 0.09, d);
    float occl = smoothstep(0.0, 0.035, wall - thick) * smoothstep(0.0, 0.035, d - 0.085) * (1.0 - centre * 0.7);
    vec3 arils = fc * vec3(1.08, 0.92, 0.95) * mix(0.65, 1.0, occl);
    arils = mix(arils, mix(membC, arils, 0.4), sheen);
    c = mix(arils, membC, max(memb, centre));
    c = mix(pith, c, pithEdge);
    c = mix(sc, c, smoothstep(0.014, 0.032, d));
    float wallish = max(max(memb, centre), 1.0 - pithEdge);
    rough = mix(0.1, 0.55, wallish); pk = 1.0 - 0.6 * wallish;
  } else {
    // STRAWBERRY: red edge, a pink zone and a soft pale core in the middle. Built around the
    // centre POINT (not an axis), so a cut along any axis shows a natural section and nothing stretches.
    float R3 = length(p); vec3 u = p / max(R3, 1e-4);
    float sr = R3 / (SE_A / seR(u));                     // 0 at the centre -> 1 at the skin, in every direction
    float fib = tfbm(p * 14.0, 3, 0.55, px * 14.0);                      // soft grain (no streaks from the centre)
    float lobe = tfbm(u * 3.5, 2, 0.5, 0.0);                             // soft, slightly lobed core outline
    float core = 1.0 - smoothstep(0.10, 0.34, sr + (lobe - 0.5) * 0.10 + (fib - 0.5) * 0.04);
    vec3 pale = vec3(0.90, 0.46, 0.42) * (0.92 + 0.12 * fib);
    vec3 pink = mix(fc, pale, 0.45);
    c = mix(fc, pink, (1.0 - smoothstep(0.30, 0.65, sr)) * 0.7);            // soft pink zone around the core
    c = mix(c, pale, core);
    c = mix(c, fc * 0.85, smoothstep(0.82, 1.0, sr) * (1.0 - core));
    c = mix(sc, c, smoothstep(0.004, 0.012, depth));
    rough = 0.15;
  }
  col = wm_hueSat(c, uHueSat);
  n = normalize(Ns + uNormalFlesh * pk * fp);
}
`;

// per-pixel material evaluation -> wmColor (linear), wmRough, wmN (object space), wmGeoN (object space)
const EVAL_RIND = /* glsl */ `
  vec3 wmGeoN = fruitN(vObjPos);
  // soft edge: near the cut, bend the normal toward the halfway normal of skin and cut face
  vec3 wmShadeN = wmGeoN;
  if (uCutOn > 0.5 && uEdgeSoft > 0.0) {
    float dCut = cutSdf(vObjPos);
    if (dCut < uEdgeSoft * 5.0) wmShadeN = edgeSoften(wmGeoN, cutInwardN(vObjPos), dCut);
  }
  vec3 wmColor, wmN;
  float wmRough = uRindRough;
  vec3 wmPdx = dFdx(vObjPos), wmPdy = dFdy(vObjPos);
  if (uFruit < 0.5) triRind(vObjPos, wmShadeN, uRindNormal, wmPdx / (2.0 * SE_A), wmPdy / (2.0 * SE_A), wmColor, wmN);
  else fruitSkin(vObjPos, wmShadeN, wmPdx, wmPdy, wmColor, wmN, wmRough);
`;
const EVAL_FLESH = /* glsl */ `
  vec3 p = vObjPos;
  vec3 pdx = dFdx(p), pdy = dFdy(p);                  // derivatives outside the branches below
  vec3 wmGeoN = cutInwardN(p);                        // cut face normal: points into the removed cutter volume
  float depth = fruitDepth(p);
  // soft edge: near the skin, bend the normal toward the halfway normal of cut face and skin
  vec3 wmShadeN = edgeSoften(wmGeoN, fruitN(p), depth);
  float pxSize = max(length(pdx), length(pdy));       // metres per pixel here
  vec3 wmColor, wmN;
  float wmRough = uFleshRough;
  if (uFruit > 0.5) {
    fruitFlesh(p, wmGeoN, wmShadeN, depth, pxSize, pdx, pdy, wmColor, wmN, wmRough);
  } else {
    // WATERMELON (the Blender Watermelon_Flesh port)
    float rindDepth = depth + mix(-uWobble, uWobble, wm_fbm(p * 9.0, 4, 0.5, pxSize * 9.0));   // Noise(9, 4, .5) -> +/-0.01
    float fleshMask = wm_smooth(rindDepth, uFleshMask.x, uFleshMask.y);
    float seedZone = wm_smooth(rindDepth, uSeedZone.x, uSeedZone.y);
    float lipBlend = wm_smooth(rindDepth, uLipBlend.x, uLipBlend.y);
    // Same maths as the node tree; terms whose mix factor is exactly 0 or 1 are skipped (they cannot show).
    // rind layers: ramp + mottle overlay (only where the flesh does not fully cover them)
    vec3 lip = vec3(0.0);
    if (fleshMask < 1.0) {
      vec3 ramp = rindRamp(clamp(rindDepth / 0.3, 0.0, 1.0));
      vec3 rindMottle = ramp;
      if (lipBlend > 0.0) rindMottle = clamp(wm_overlay(1.0, ramp, wm_noiseColor(p * 45.0, 8, 0.65, pxSize * 45.0)), 0.0, 1.0);
      // outer rim: the real skin texture, darkened inward, fading into the ramp layers
      vec3 lipDarken = vec3(0.0);
      if (lipBlend < 1.0) {
        vec3 rindTex, rindN_unused;
        triRind(p, wmGeoN, 0.0, pdx / (2.0 * SE_A), pdy / (2.0 * SE_A), rindTex, rindN_unused);
        lipDarken = mix(rindTex, uLipDarkColor, uLipDarkMax * wm_smooth(rindDepth, uLipDark.x, uLipDark.y));
      }
      lip = mix(lipDarken, rindMottle, lipBlend);
    }
    // flesh: seeded deep inside, seedless near the rind
    vec3 cSeed = vec3(0.0), pSeed = vec3(0.0), cClean = vec3(0.0), pClean = vec3(0.0);
    if (seedZone > 0.0) triFlesh(p, wmGeoN, tFlesh, tFleshN, pdx, pdy, cSeed, pSeed);
    if (seedZone < 1.0) triFlesh(p, wmGeoN, tFleshS, tFleshSN, pdx, pdy, cClean, pClean);
    vec3 fleshCol = mix(cClean, cSeed, seedZone);
    wmColor = wm_hueSat(mix(lip, fleshCol, fleshMask), uHueSat);
    // normals: both flesh groups use the same strength (rind area 0.15 -> flesh 1.0), mixed by the seed zone
    float ns = mix(uNormalRind, uNormalFlesh, fleshMask);
    vec3 nSeed = normalize(wmShadeN + ns * pSeed), nClean = normalize(wmShadeN + ns * pClean);
    wmN = normalize(mix(nClean, nSeed, seedZone));
  }
`;

function makeUniforms(shared, tex) {
  const u = {
    uWorldToObj: shared.uWorldToObj, uObjToWorld: shared.uObjToWorld, uCutOn: shared.uCutOn,
    tRind: { value: tex.rind }, tRindN: { value: tex.rindN },
  };
  return u;
}

// Tileable 3D gradient noise baked into a 64^3 texture (8 lattice cells per period, 8 texels per cell), values in
// -1..1 stored as 0..255. Used by the non-watermelon fruits (tnoise / tfbm). Generated once at load (~262k samples).
export function createNoiseTexture(N = 64, P = 8) {
  const perm = new Uint8Array(P * P * P), grad = [];
  let seed = 1337; const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let i = 0; i < P * P * P; i++) perm[i] = Math.floor(rnd() * 12);
  const G = [[1,1,0],[-1,1,0],[1,-1,0],[-1,-1,0],[1,0,1],[-1,0,1],[1,0,-1],[-1,0,-1],[0,1,1],[0,-1,1],[0,1,-1],[0,-1,-1]];
  const g = (x, y, z) => G[perm[((x % P + P) % P) + P * (((y % P + P) % P) + P * ((z % P + P) % P))]];
  const fade = (t) => t * t * t * (t * (t * 6 - 15) + 10);
  const data = new Uint8Array(N * N * N);
  const k = P / N;
  for (let z = 0; z < N; z++) for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const px = x * k, py = y * k, pz = z * k, X = Math.floor(px), Y = Math.floor(py), Z = Math.floor(pz);
    const fx = px - X, fy = py - Y, fz = pz - Z, u = fade(fx), v = fade(fy), w = fade(fz);
    const dot = (ix, iy, iz) => { const q = g(X + ix, Y + iy, Z + iz); return q[0] * (fx - ix) + q[1] * (fy - iy) + q[2] * (fz - iz); };
    const lerp = (a, b, t) => a + (b - a) * t;
    const n = lerp(lerp(lerp(dot(0,0,0), dot(1,0,0), u), lerp(dot(0,1,0), dot(1,1,0), u), v),
                   lerp(lerp(dot(0,0,1), dot(1,0,1), u), lerp(dot(0,1,1), dot(1,1,1), u), v), w);
    data[x + N * (y + N * z)] = Math.max(0, Math.min(255, Math.round((n * 0.5 + 0.5) * 255)));
  }
  const t = new THREE.Data3DTexture(data, N, N, N);
  t.format = THREE.RedFormat; t.type = THREE.UnsignedByteType;
  t.minFilter = t.magFilter = THREE.LinearFilter; t.wrapS = t.wrapT = t.wrapR = THREE.RepeatWrapping;
  t.unpackAlignment = 1; t.needsUpdate = true;
  return t;
}

// shared uniform objects: one update in main.js reaches every material and shadow pass
export function createShared() {
  return {
    uWorldToObj: { value: new THREE.Matrix4() }, uObjToWorld: { value: new THREE.Matrix4() },
    uCutMat: { value: new THREE.Matrix4() }, uCutSize: { value: new THREE.Vector3(1, 1, 1) }, uCutShape: { value: 0 }, uCutOn: { value: 1 },
    uCutEps: { value: 0.0005 }, uEdgeSoft: { value: 0.035 }, uSpecF90: { value: 0.3 }, tNoise: { value: createNoiseTexture() },
    uFruit: { value: 0 }, uSkinScale: { value: 2 }, uFFleshScale: { value: 2 },
    tSkin: { value: null }, tSkinN: { value: null }, tFFlesh: { value: null }, tFFleshN: { value: null },
    uRindNormal: { value: WM.rindNormal }, uRindRough: { value: WM.rindRough }, uFleshRough: { value: WM.fleshRough },
    uFleshScale: { value: WM.fleshScale }, uFleshSharp: { value: WM.fleshSharp }, uRindRepeat: { value: 1 / (2 * SE_A) },
    uWobble: { value: WM.wobble }, uHueSat: { value: WM.hueSat },
    uNormalRind: { value: WM.normalRind }, uNormalFlesh: { value: WM.normalFlesh },
    uFleshMask: { value: new THREE.Vector2(...WM.fleshMask) }, uSeedZone: { value: new THREE.Vector2(...WM.seedZone) },
    uLipBlend: { value: new THREE.Vector2(...WM.lipBlend) }, uLipDark: { value: new THREE.Vector2(...WM.lipDark) },
    uLipDarkMax: { value: WM.lipDarkMax }, uLipDarkColor: { value: new THREE.Vector3(...WM.lipDarkColor) },
    uRampPos: { value: WM.ramp.map((e) => e[0]) }, uRampCol: { value: WM.ramp.map((e) => new THREE.Vector3(...e[1])) },
  };
}

function patch(material, shared, tex, cut) {
  material.defines = { ...(material.defines || {}), ...(cut ? { WM_CUT: '' } : {}) };
  material.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, makeUniforms(shared, tex), shared, {
      tFlesh: { value: tex.flesh }, tFleshN: { value: tex.fleshN }, tFleshS: { value: tex.fleshS }, tFleshSN: { value: tex.fleshSN },
    });
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\n' + VERT_PARS)
      .replace('#include <project_vertex>', VERT_MAIN);
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', '#include <common>\n' + COMMON + SKIN_MESH_GLSL + EDGE_GLSL + NOISE + BLENDER + TRI_RIND + TRI_FLESH + FLESH_PARS +
        'uniform float uRindNormal, uRindRough, uFleshRough, uSpecF90;\n' + FRUIT_GLSL)
      .replace('#include <clipping_planes_fragment>', '#include <clipping_planes_fragment>\n' + CLIP + (cut ? EVAL_FLESH : EVAL_RIND) + `
  mat3 wmToView = mat3(viewMatrix) * mat3(uObjToWorld);
  vec3 wmNView = normalize(wmToView * wmN), wmGeoNView = normalize(wmToView * wmShadeN);
`)
      .replace('#include <map_fragment>', 'diffuseColor.rgb = wmColor;')
      .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\n  roughnessFactor = wmRough;')
      // cap the edge-on (Fresnel) reflection: three.js fixes it at 1.0, which makes the bright studio environment glow
      // around every silhouette. Reflection facing the camera (F0) and the sun highlight are unchanged.
      .replace('#include <lights_physical_fragment>', '#include <lights_physical_fragment>\n  material.specularF90 = uSpecF90;')
      .replace('#include <normal_fragment_begin>', 'float faceDirection = 1.0;\n  vec3 normal = wmNView;\n  vec3 nonPerturbedNormal = wmGeoNView;')
      .replace('#include <normal_fragment_maps>', '');
  };
  material.customProgramCacheKey = () => (cut ? 'wm-flesh' : 'wm-rind') + JSON.stringify(material.defines);
  return material;
}

// depth material for the shadow pass: same boolean test, nothing else
function depthMaterial(shared, cut) {
  const m = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking });
  if (cut) m.defines = { WM_CUT: '' };
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, shared);
    sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\n' + VERT_PARS).replace('#include <project_vertex>', VERT_MAIN);
    sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\n' + COMMON + SKIN_MESH_GLSL)
      .replace('#include <clipping_planes_fragment>', '#include <clipping_planes_fragment>\n' + CLIP);
  };
  m.customProgramCacheKey = () => (cut ? 'wm-depth-cut' : 'wm-depth-skin') + JSON.stringify(m.defines || {});
  return m;
}

export function createRindMaterial(shared, tex) {
  // MeshStandardMaterial: the cheaper PBR shader (no clear coat / specular-intensity paths)
  const m = new THREE.MeshStandardMaterial({ roughness: WM.rindRough, metalness: 0 });
  return { material: patch(m, shared, tex, false), depth: depthMaterial(shared, false) };
}

export function createFleshMaterial(shared, tex) {
  const m = new THREE.MeshStandardMaterial({ roughness: WM.fleshRough, metalness: 0, side: THREE.BackSide });
  m.shadowSide = THREE.BackSide;
  return { material: patch(m, shared, tex, true), depth: depthMaterial(shared, true) };
}

export const SKIN_SEG = 48; // per cube face (was 96): 27.6k triangles; the cut stays exact (skinMeshR rebuilds these)
export const FRUIT_NAMES = ['watermelon', 'orange', 'kiwi', 'pomegranate', 'strawberry'];
// JS twin of fruitR (GLSL): surface radius in unit direction d (the same rounded cube for every fruit)
export function fruitRjs(d) {
  return SE_A / Math.pow(Math.abs(d.x) ** SE_N + Math.abs(d.y) ** SE_N + Math.abs(d.z) ** SE_N, 1 / SE_N);
}
function skinVertex(k, sg, s, t, out) {
  const ts = Math.tan(s * Math.PI / 4), tt = Math.tan(t * Math.PI / 4);
  if (k === 0) out.set(sg, ts, tt); else if (k === 1) out.set(tt, sg, ts); else out.set(ts, tt, sg);
  out.normalize();
  return out.multiplyScalar(fruitRjs(out));
}
// The skin mesh (shared by every fruit): a cube-sphere grid pushed onto the rounded cube, analytic normals.
// The layout is fixed and also rebuilt in the shader (SKIN_MESH_GLSL), so the cut face can be trimmed at the
// exact flat triangle of the skin: no sliver of cut face poking out, no crack.
// Face k (0 = X, 1 = Y, 2 = Z), side sg = ±1: grid s along axis (k+1)%3, t along (k+2)%3, both -1..1 in SKIN_SEG
// steps; each cell is split along the (s1,t0)-(s0,t1) diagonal.
export function fruitGeometry(N = SKIN_SEG) {
  const pos = [], nor = [], index = [], v = new THREE.Vector3(), n = new THREE.Vector3();
  for (let k = 0; k < 3; k++) for (const sg of [1, -1]) {
    const base = pos.length / 3;
    for (let j = 0; j <= N; j++) for (let i = 0; i <= N; i++) {
      skinVertex(k, sg, -1 + 2 * i / N, -1 + 2 * j / N, v);
      pos.push(v.x, v.y, v.z);
      n.set(Math.sign(v.x) * Math.abs(v.x) ** (SE_N - 1), Math.sign(v.y) * Math.abs(v.y) ** (SE_N - 1), Math.sign(v.z) * Math.abs(v.z) ** (SE_N - 1)).normalize();
      nor.push(n.x, n.y, n.z);
    }
    const vid = (i, j) => base + j * (N + 1) + i;
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
      const A = vid(i, j), B = vid(i + 1, j), C = vid(i, j + 1), D = vid(i + 1, j + 1);
      // s x t points along +axis k, so this winding faces outward on the + side; flip it on the - side
      if (sg > 0) index.push(A, B, C, B, D, C); else index.push(A, C, B, B, C, D);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  g.setIndex(index);
  g.computeBoundingSphere();
  return g;
}
export const superellipsoidGeometry = fruitGeometry;

// ------------------------------------------------------------------ cutter shapes
// Unit-space meshes matching the SDFs in COMMON (index = uCutShape). `sag` = how far the flat triangles sit inside
// the ideal shape (unit space), so main.js can keep the skin just that far into the cutter (uCutEps).
export const CUTTER_SHAPES = ['sphere', 'cube', 'cone', 'torus', 'pyramid'];
const jsSdf = {
  sphere: (p) => p.length() - 1,
  torus: (p) => Math.hypot(Math.hypot(p.x, p.y) - 0.7, p.z) - 0.3,
  cone: (p) => { // side of the cone only (the flat base is exact): distance to the line from (1,-1) to (0,1) in (r, y)
    const r = Math.hypot(p.x, p.z), y = p.y, k = Math.hypot(1, 2);
    return ((r - 1) * 2 + (y + 1) * 1) / k; // signed distance to the side plane through (1,-1) with normal (2,1)/√5
  },
};
export function cutterGeometry(name) {
  let g;
  if (name === 'sphere') g = new THREE.SphereGeometry(1, 96, 64);            // 12k tris, sag 0.74 mm at size 1
  else if (name === 'cube') g = new THREE.BoxGeometry(2, 2, 2);
  else if (name === 'cone') g = new THREE.ConeGeometry(1, 2, 96, 1);
  else if (name === 'torus') g = new THREE.TorusGeometry(0.7, 0.3, 48, 128);  // 12k tris
  else g = new THREE.ConeGeometry(Math.SQRT2, 2, 4, 1, false, Math.PI / 4); // pyramid: square base corners (±1, ±1)
  let sag = 0;
  const f = jsSdf[name];
  if (f) {
    const pos = g.attributes.position, idx = g.index.array;
    const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), q = new THREE.Vector3();
    for (let t = 0; t < idx.length; t += 3) {
      a.fromBufferAttribute(pos, idx[t]); b.fromBufferAttribute(pos, idx[t + 1]); c.fromBufferAttribute(pos, idx[t + 2]);
      if (name === 'cone' && a.y < -0.999 && b.y < -0.999 && c.y < -0.999) continue; // flat base cap
      sag = Math.max(sag, -f(q.copy(a).add(b).add(c).multiplyScalar(1 / 3)), -f(q.addVectors(a, b).multiplyScalar(0.5)),
        -f(q.addVectors(b, c).multiplyScalar(0.5)), -f(q.addVectors(a, c).multiplyScalar(0.5)));
    }
  }
  return { geometry: g, sag: Math.max(sag, 0) };
}

// GLSL twin of the mesh above: distance from the centre to the skin mesh along the direction of p
export const SKIN_MESH_GLSL = /* glsl */ `
const float SKIN_N = ${SKIN_SEG.toFixed(1)};
vec3 skinVertex(int k, float sg, float s, float t) {
  float ts = tan(s * 0.7853981634), tt = tan(t * 0.7853981634);
  vec3 v = k == 0 ? vec3(sg, ts, tt) : (k == 1 ? vec3(tt, sg, ts) : vec3(ts, tt, sg));
  vec3 d = normalize(v);
  return d * fruitR(d);
}
float skinMeshR(vec3 p) {
  vec3 a = abs(p);
  int k = (a.x >= a.y && a.x >= a.z) ? 0 : (a.y >= a.z ? 1 : 2);
  float m = k == 0 ? p.x : (k == 1 ? p.y : p.z);
  float sg = m >= 0.0 ? 1.0 : -1.0;
  vec3 w = p / abs(m);
  float su = k == 0 ? w.y : (k == 1 ? w.z : w.x), sv = k == 0 ? w.z : (k == 1 ? w.x : w.y);
  float gs = (atan(su) / 0.7853981634 + 1.0) * 0.5 * SKIN_N, gt = (atan(sv) / 0.7853981634 + 1.0) * 0.5 * SKIN_N;
  float i = clamp(floor(gs), 0.0, SKIN_N - 1.0), j = clamp(floor(gt), 0.0, SKIN_N - 1.0);
  float fs = gs - i, ft = gt - j;
  float s0 = -1.0 + 2.0 * i / SKIN_N, s1 = -1.0 + 2.0 * (i + 1.0) / SKIN_N;
  float t0 = -1.0 + 2.0 * j / SKIN_N, t1 = -1.0 + 2.0 * (j + 1.0) / SKIN_N;
  vec3 P0, P1, P2;
  if (fs + ft < 1.0) { P0 = skinVertex(k, sg, s0, t0); P1 = skinVertex(k, sg, s1, t0); P2 = skinVertex(k, sg, s0, t1); }
  else { P0 = skinVertex(k, sg, s1, t0); P1 = skinVertex(k, sg, s1, t1); P2 = skinVertex(k, sg, s0, t1); }
  vec3 n = cross(P1 - P0, P2 - P0);
  return dot(n, P0) / dot(n, normalize(p));
}
`;
