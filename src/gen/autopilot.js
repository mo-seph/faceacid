// Autopilot: the free-play brain. Glides between named scenes, layers slow
// coupled LFOs and smooth random walks on top, and performs musical gestures
// (long cutoff sweeps, resonance builds, drops, squelch surges, dub throws).
// Output is continuous and always within 0..1.

import { PARAM_IDS, PARAM_BY_ID, clamp01 } from '../params.js';
import { Rng, randomSeed } from './rng.js';

/**
 * Named scenes: audibly distinct, musically usable corners of the parameter
 * space. Also used by learn mode as target sounds, so together they span every
 * parameter widely.
 * @type {{name: string, params: Object<string, number>}[]}
 */
export const SCENES = [
  { name: 'Deep', params: {
    cutoff: 0.22, resonance: 0.55, envMod: 0.35, decay: 0.6, accent: 0.4, wave: 0.0,
    drive: 0.2, crush: 0.0, delayMix: 0.35, delayFb: 0.55, reverbMix: 0.35, drumLevel: 0.75,
    density: 0.55, slide: 0.45, accentProb: 0.25, range: 0.2, chaos: 0.12 } },
  { name: 'Screamer', params: {
    cutoff: 0.58, resonance: 0.95, envMod: 0.85, decay: 0.3, accent: 0.85, wave: 0.1,
    drive: 0.75, crush: 0.05, delayMix: 0.2, delayFb: 0.4, reverbMix: 0.1, drumLevel: 0.8,
    density: 0.8, slide: 0.3, accentProb: 0.6, range: 0.7, chaos: 0.35 } },
  { name: 'Rubber', params: {
    cutoff: 0.3, resonance: 0.78, envMod: 0.7, decay: 0.18, accent: 0.6, wave: 0.35,
    drive: 0.35, crush: 0.0, delayMix: 0.08, delayFb: 0.25, reverbMix: 0.05, drumLevel: 0.85,
    density: 0.68, slide: 0.85, accentProb: 0.35, range: 0.3, chaos: 0.2 } },
  { name: 'Crushed', params: {
    cutoff: 0.62, resonance: 0.5, envMod: 0.5, decay: 0.25, accent: 0.7, wave: 0.8,
    drive: 0.92, crush: 0.78, delayMix: 0.15, delayFb: 0.3, reverbMix: 0.05, drumLevel: 0.9,
    density: 0.9, slide: 0.12, accentProb: 0.55, range: 0.5, chaos: 0.55 } },
  { name: 'Space', params: {
    cutoff: 0.45, resonance: 0.65, envMod: 0.45, decay: 0.85, accent: 0.3, wave: 0.2,
    drive: 0.12, crush: 0.0, delayMix: 0.82, delayFb: 0.85, reverbMix: 0.8, drumLevel: 0.4,
    density: 0.3, slide: 0.6, accentProb: 0.2, range: 0.6, chaos: 0.3 } },
  { name: 'Squelch', params: {
    cutoff: 0.12, resonance: 0.88, envMod: 0.97, decay: 0.45, accent: 0.92, wave: 0.0,
    drive: 0.5, crush: 0.1, delayMix: 0.25, delayFb: 0.5, reverbMix: 0.15, drumLevel: 0.7,
    density: 0.75, slide: 0.5, accentProb: 0.8, range: 0.4, chaos: 0.22 } },
  { name: 'Hypno', params: {
    cutoff: 0.38, resonance: 0.72, envMod: 0.28, decay: 0.35, accent: 0.5, wave: 0.6,
    drive: 0.3, crush: 0.0, delayMix: 0.5, delayFb: 0.68, reverbMix: 0.2, drumLevel: 0.82,
    density: 0.62, slide: 0.22, accentProb: 0.3, range: 0.08, chaos: 0.02 } },
  { name: 'Rave', params: {
    cutoff: 0.78, resonance: 0.6, envMod: 0.62, decay: 0.12, accent: 0.8, wave: 0.25,
    drive: 0.68, crush: 0.2, delayMix: 0.3, delayFb: 0.35, reverbMix: 0.25, drumLevel: 1.0,
    density: 1.0, slide: 0.08, accentProb: 0.5, range: 0.88, chaos: 0.7 } },
  { name: 'Murk', params: {
    cutoff: 0.05, resonance: 0.4, envMod: 0.22, decay: 0.92, accent: 0.2, wave: 0.92,
    drive: 0.58, crush: 0.42, delayMix: 0.55, delayFb: 0.72, reverbMix: 0.5, drumLevel: 0.6,
    density: 0.4, slide: 0.72, accentProb: 0.1, range: 0.04, chaos: 0.1 } },
  { name: 'Mayhem', params: {
    cutoff: 0.66, resonance: 0.82, envMod: 0.78, decay: 0.08, accent: 1.0, wave: 0.6,
    drive: 0.82, crush: 0.55, delayMix: 0.62, delayFb: 0.6, reverbMix: 0.3, drumLevel: 0.88,
    density: 0.72, slide: 0.35, accentProb: 0.92, range: 1.0, chaos: 1.0 } },
];

/**
 * Linear interpolation between two param objects over every PARAM_ID.
 * Missing values fall back to the other object, then the param default.
 * @param {Object<string, number>} a
 * @param {Object<string, number>} b
 * @param {number} t 0..1
 * @returns {Object<string, number>}
 */
export function lerpParams(a, b, t) {
  const o = {};
  for (const id of PARAM_IDS) {
    const def = PARAM_BY_ID[id].def;
    const x = a?.[id] ?? b?.[id] ?? def;
    const y = b?.[id] ?? a?.[id] ?? def;
    o[id] = clamp01(x + (y - x) * t);
  }
  return o;
}

const smooth = (u) => (u <= 0 ? 0 : u >= 1 ? 1 : u * u * (3 - 2 * u));

// amplitude of the smooth random walk per param, and its knot spacing (s)
const WALK = {
  cutoff: [0.1, 6], resonance: [0.07, 9], envMod: [0.1, 7], decay: [0.07, 8], accent: [0.06, 10],
  wave: [0.05, 14], drive: [0.05, 12], crush: [0.03, 15], delayMix: [0.06, 11], delayFb: [0.04, 13],
  reverbMix: [0.04, 14], drumLevel: [0.03, 16], density: [0.07, 12], slide: [0.07, 10],
  accentProb: [0.07, 9], range: [0.06, 13], chaos: [0.04, 18],
};

/**
 * Free-play parameter brain.
 */
export class Autopilot {
  /** @param {{seed?: number|string}} [opts] */
  constructor({ seed } = {}) {
    this.seed = seed ?? randomSeed();
    const r = (this.rng = new Rng(this.seed));
    this.t = 0;
    this._idx = r.int(SCENES.length);
    this._prevIdx = -1;
    this._from = { ...SCENES[this._idx].params };
    this._glideT = 1;
    this._glideU = 1;
    this._dwell = r.range(15, 40);
    this._walk = {};
    for (const id of PARAM_IDS) this._walk[id] = { a: r.range(-1, 1), b: r.range(-1, 1), u: r.next() };
    this._ph = Array.from({ length: 6 }, () => r.range(0, Math.PI * 2));
    this._gesture = null;
    this._nextGesture = r.range(5, 14);
    this._out = this._compute();
  }

  /** Name of the scene being played (or glided towards). */
  get sceneName() { return SCENES[this._idx].name; }

  /** Index into SCENES of the current/target scene. */
  get sceneIndex() { return this._idx; }

  /** Name of the gesture in progress, or null. */
  get gestureName() { return this._gesture ? this._gesture.type : null; }

  /** Move to a new scene now (short glide, still continuous). */
  jump() { this._startGlide(this._pickNext(), this.rng.range(3, 5)); }

  /**
   * Glide to a specific scene.
   * @param {number|string} sceneOrName index or name
   * @param {number} [glideSeconds]
   */
  goTo(sceneOrName, glideSeconds = 6) {
    const i = typeof sceneOrName === 'number' ? sceneOrName : SCENES.findIndex((s) => s.name === sceneOrName);
    if (i >= 0 && i < SCENES.length) this._startGlide(i, glideSeconds);
  }

  /**
   * Advance by dt seconds.
   * @param {number} dtSeconds
   * @returns {Object<string, number>} every PARAM_ID, 0..1
   */
  step(dtSeconds) {
    let dt = Number.isFinite(dtSeconds) && dtSeconds > 0 ? dtSeconds : 0;
    // integrate big steps (e.g. a background tab) in chunks so gestures stay sane
    while (dt > 0) {
      const h = Math.min(dt, 0.1);
      this._advance(h);
      dt -= h;
    }
    this._out = this._compute();
    return { ...this._out };
  }

  // ------------------------------------------------------------------------

  _pickNext() {
    const r = this.rng;
    let i;
    do { i = r.int(SCENES.length); } while (i === this._idx || i === this._prevIdx);
    return i;
  }

  _base() {
    return lerpParams(this._from, SCENES[this._idx].params, smooth(this._glideU));
  }

  _startGlide(idx, seconds) {
    this._from = this._base();
    this._prevIdx = this._idx;
    this._idx = idx;
    this._glideT = Math.max(0.5, seconds);
    this._glideU = 0;
    this._dwell = this.rng.range(15, 40);
  }

  _advance(dt) {
    const r = this.rng;
    this.t += dt;
    if (this._glideU < 1) {
      this._glideU = Math.min(1, this._glideU + dt / this._glideT);
    } else {
      this._dwell -= dt;
      if (this._dwell <= 0) this._startGlide(this._pickNext(), r.range(4, 12));
    }
    for (const id of PARAM_IDS) {
      const w = this._walk[id];
      w.u += dt / WALK[id][1];
      while (w.u >= 1) { w.u -= 1; w.a = w.b; w.b = r.range(-1, 1); }
    }
    if (this._gesture) {
      this._gesture.t += dt;
      if (this._gesture.t >= this._gesture.dur) {
        this._gesture = null;
        this._nextGesture = r.range(6, 20);
      }
    } else {
      this._nextGesture -= dt;
      if (this._nextGesture <= 0) this._gesture = this._makeGesture();
    }
  }

  _makeGesture() {
    const r = this.rng;
    const base = this._base();
    const type = r.weighted(['sweep', 'resoBuild', 'drop', 'squelch', 'dub', 'thin'], [4, 3, 2, 2.5, 1.5, 1]);
    const g = { type, t: 0, dur: 8 };
    switch (type) {
      case 'sweep': // long filter sweep up-and-back (or down-and-back)
        g.dur = r.range(8, 16);
        g.amp = (base.cutoff < 0.5 ? 1 : -1) * r.range(0.2, 0.38);
        break;
      case 'resoBuild': // resonance climbs, then releases
        g.build = r.range(6, 10); g.release = r.range(1.2, 2.5); g.dur = g.build + g.release;
        g.amp = Math.min(0.3, 1 - base.resonance + 0.05);
        break;
      case 'drop': // fast (but not discontinuous) filter drop, hold, recover
        g.fall = 0.18; g.hold = r.range(1, 2.5); g.rise = r.range(4, 8);
        g.dur = g.fall + g.hold + g.rise;
        g.amp = -Math.min(0.4, base.cutoff + 0.1);
        break;
      case 'squelch':
        g.dur = r.range(6, 12); break;
      case 'dub':
        g.dur = r.range(8, 14); break;
      case 'thin': // the line thins out and comes back
        g.dur = r.range(8, 14); break;
    }
    return g;
  }

  _gestureOffsets() {
    const g = this._gesture;
    const o = {};
    if (!g) return o;
    const u = g.t / g.dur;
    const bell = Math.sin(Math.PI * Math.min(1, Math.max(0, u)));
    switch (g.type) {
      case 'sweep':
        o.cutoff = g.amp * bell * bell;
        o.envMod = 0.08 * bell;
        break;
      case 'resoBuild': {
        const e = g.t < g.build ? Math.pow(g.t / g.build, 2) : 1 - smooth((g.t - g.build) / g.release);
        o.resonance = g.amp * e;
        o.cutoff = 0.08 * e;
        o.envMod = 0.06 * e;
        break;
      }
      case 'drop': {
        let e;
        if (g.t < g.fall) e = g.t / g.fall;
        else if (g.t < g.fall + g.hold) e = 1;
        else e = 1 - smooth((g.t - g.fall - g.hold) / g.rise);
        o.cutoff = g.amp * e;
        o.envMod = 0.18 * e;
        o.resonance = 0.06 * e;
        break;
      }
      case 'squelch':
        o.envMod = 0.25 * bell; o.accent = 0.15 * bell; o.accentProb = 0.2 * bell; o.decay = -0.1 * bell;
        break;
      case 'dub':
        o.delayMix = 0.28 * bell; o.delayFb = 0.15 * bell; o.reverbMix = 0.12 * bell;
        break;
      case 'thin':
        o.density = -0.3 * bell; o.slide = 0.15 * bell; o.delayMix = 0.1 * bell;
        break;
    }
    return o;
  }

  _compute() {
    const base = this._base();
    const g = this._gestureOffsets();
    const t = this.t, ph = this._ph, TAU = Math.PI * 2;
    const lfo = {
      cutoff: 0.09 * Math.sin(TAU * t / 29 + ph[0]) + 0.05 * Math.sin(TAU * t / 67 + ph[1]),
      envMod: 0.08 * Math.sin(TAU * t / 37 + ph[2]),
      resonance: 0.05 * Math.sin(TAU * t / 47 + ph[3]),
      decay: 0.05 * Math.sin(TAU * t / 41 + ph[4]),
      delayMix: 0.04 * Math.sin(TAU * t / 53 + ph[5]),
    };
    const out = {};
    for (const id of PARAM_IDS) {
      const w = this._walk[id];
      const walk = (w.a + (w.b - w.a) * (1 - Math.cos(Math.PI * w.u)) / 2) * WALK[id][0];
      out[id] = base[id] + walk + (lfo[id] || 0) + (g[id] || 0);
    }
    // coupling: a closed filter wants more envelope to stay lively
    out.envMod += 0.12 * Math.max(0, 0.3 - out.cutoff);
    for (const id of PARAM_IDS) out[id] = clamp01(out[id]);
    return out;
  }
}
