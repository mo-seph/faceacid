// FeatureExtractor: MediaPipe frame -> calibrated, smoothed face feature vector.
// Pure logic (no DOM); runs in the browser and in Node.
//
// Pipeline per frame:
//   rawFeatures(frame)            blendshapes (L/R merged) fused with pose-compensated
//                                 landmark geometry, head pose in radians
//   - baseline                    captureNeutral() median, or an automatic slow baseline
//   / range                       per-person adaptive range (robust peak tracker)
//   One-Euro smoothing            per feature
//   dead zone + clamp             unipolar 0..1, bipolar -1..1
//
// Conventions (all "subject's" = from the person's own point of view; the
// landmarks are in the UN-mirrored camera image, x to the right, y down):
//   headYaw   > 0  head turned to the subject's right  (nose moves to screen-right in a mirrored selfie view)
//   headPitch > 0  chin up / looking up
//   headRoll  > 0  head tilted toward the subject's right shoulder
//   mouthSide > 0  mouth/jaw pulled toward the subject's right
//   browAsym  > 0  subject's right brow higher than the left
//
// Glasses: eye-region blendshapes (eyeWide, eyeSquint, eyeBlink) are only used
// for the eyeWide / eyeSquint features themselves, which get heavier
// smoothing, a larger dead zone, blink rejection and larger range floors.
// Nothing else (other features, gestures, scale normalisation) reads them, and
// no eyelid landmarks are used anywhere. Brow geometry uses the upper brow
// line (above typical frames) relative to the eye corners.

import { FEATURES, FEATURE_COUNT, FEATURE_INDEX } from './feature-names.js';
import { OneEuroFilter, SignCorrelator, median3, median, expAlpha } from './filters.js';

const DEG = Math.PI / 180;
const FI = FEATURE_INDEX;

// ---------------------------------------------------------------------------
// Per-feature configuration
// neutral: population prior of the raw value at rest (initial baseline)
// range:   population prior of (raw - neutral) at a comfortable maximum
// floor:   minimum range (never normalise noise up to full scale)
// dz:      dead zone on the normalised output
// euro:    One-Euro parameters on the normalised (0..1 / -1..1) signal
const EURO_STD = { minCutoff: 1.2, beta: 1.5, dCutoff: 1.0 };
const EURO_EYE = { minCutoff: 0.35, beta: 0.4, dCutoff: 1.0 };
const EURO_POSE = { minCutoff: 0.9, beta: 1.2, dCutoff: 1.0 };

/** @type {Record<string, {neutral:number, range:number, floor:number, dz:number, euro:object, eye?:boolean}>} */
export const FEATURE_CONFIG = {
  jawOpen:     { neutral: 0.03, range: 0.55, floor: 0.15, dz: 0.04, euro: EURO_STD },
  mouthSmile:  { neutral: 0.05, range: 0.60, floor: 0.15, dz: 0.04, euro: EURO_STD },
  mouthFrown:  { neutral: 0.02, range: 0.30, floor: 0.08, dz: 0.05, euro: EURO_STD },
  mouthPucker: { neutral: 0.05, range: 0.50, floor: 0.12, dz: 0.05, euro: EURO_STD },
  mouthFunnel: { neutral: 0.02, range: 0.35, floor: 0.10, dz: 0.05, euro: EURO_STD },
  mouthWide:   { neutral: 0.03, range: 0.30, floor: 0.10, dz: 0.05, euro: EURO_STD },
  mouthSide:   { neutral: 0.00, range: 0.35, floor: 0.10, dz: 0.06, euro: EURO_STD },
  browUp:      { neutral: 0.05, range: 0.45, floor: 0.12, dz: 0.05, euro: EURO_STD },
  browDown:    { neutral: 0.10, range: 0.40, floor: 0.12, dz: 0.05, euro: EURO_STD },
  browAsym:    { neutral: 0.00, range: 0.30, floor: 0.10, dz: 0.08, euro: EURO_STD },
  eyeWide:     { neutral: 0.03, range: 0.30, floor: 0.15, dz: 0.15, euro: EURO_EYE, eye: true },
  eyeSquint:   { neutral: 0.25, range: 0.35, floor: 0.15, dz: 0.15, euro: EURO_EYE, eye: true },
  cheekPuff:   { neutral: 0.01, range: 0.25, floor: 0.08, dz: 0.06, euro: EURO_STD },
  noseSneer:   { neutral: 0.01, range: 0.30, floor: 0.08, dz: 0.05, euro: EURO_STD },
  headYaw:     { neutral: 0, range: 25 * DEG, floor: 25 * DEG, dz: 0.02, euro: EURO_POSE },
  headPitch:   { neutral: 0, range: 25 * DEG, floor: 25 * DEG, dz: 0.02, euro: EURO_POSE },
  headRoll:    { neutral: 0, range: 20 * DEG, floor: 20 * DEG, dz: 0.02, euro: EURO_POSE },
};

const CONF = FEATURES.map((f) => ({ ...f, ...FEATURE_CONFIG[f.name] }));
const POSE_IDX = [FI.headYaw, FI.headPitch, FI.headRoll];
const IS_POSE = CONF.map((c) => c.name.startsWith('head'));

// Range tracker constants
const PEAK_TAU_S = 1200; // peak memory half-life-ish: ranges decay very slowly
const PRIOR_WEIGHT = 0.5; // prior counts as this many peaks
const PEAK_QUANTILE = 0.75; // "comfortable max" = 75th percentile of excursion peaks
const MAX_PEAKS = 24;
const UP_TAU_S = 0.15; // range follows a new maximum this fast
const TARGET_UP_TAU_S = 1.0;
const TARGET_DOWN_TAU_S = 3.0;
const NOISE_FLOOR_K = 6; // range >= 6 x neutral noise sigma

// Automatic baseline (before captureNeutral)
const BOOTSTRAP_FRAMES = 20;
const AUTO_DOWN_TAU_S = 4;
const AUTO_UP_TAU_S = 45;
const AUTO_UP_ACTIVE_TAU_S = 240;
const AUTO_SYM_TAU_S = 30;

// ---------------------------------------------------------------------------
// Landmark geometry

// MediaPipe Face Mesh indices. "R"/"L" = subject's right/left; in the
// un-mirrored image the subject's right is on the image LEFT.
const LM = {
  eyeROuter: 33, eyeRInner: 133, eyeLOuter: 263, eyeLInner: 362,
  noseBase: 2, noseTip: 1,
  lipUpperInner: 13, lipLowerInner: 14,
  mouthR: 61, mouthL: 291,
  browR: [105, 66], // upper brow line, subject's right (above typical frames)
  browL: [334, 296],
};

function pt(lms, i, aspect) {
  const p = lms[i];
  return [p.x * aspect, p.y, (p.z || 0) * aspect];
}
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a) => Math.sqrt(dot(a, a));
const mid = (a, b) => scale(add(a, b), 0.5);

/**
 * Pose-compensated face geometry from landmarks. Measurements are taken in a
 * face-aligned 3-D frame built from stable points (eye corners, nose base) and
 * normalised by inter-ocular distance, so they are largely invariant to head
 * yaw / pitch / roll, distance to camera and image aspect.
 *
 * @param {Array<{x:number,y:number,z:number}>} lms 468/478 landmarks
 * @param {number} aspect image width / height
 * @returns {null | {iod:number, lipGap:number, mouthWidth:number, cornerLift:number,
 *   mouthShift:number, browR:number, browL:number, browHeight:number}}
 */
export function faceGeometry(lms, aspect = 4 / 3) {
  if (!Array.isArray(lms) || lms.length < 468) return null;
  const P = (i) => pt(lms, i, aspect);
  const eyeR = mid(P(LM.eyeROuter), P(LM.eyeRInner));
  const eyeL = mid(P(LM.eyeLOuter), P(LM.eyeLInner));
  const eyeMid = mid(eyeR, eyeL);
  const across = sub(eyeL, eyeR); // toward subject's left
  const iod = norm(across);
  if (!(iod > 1e-4)) return null;
  const ex = scale(across, 1 / iod);
  const nose = P(LM.noseBase);
  let up = sub(eyeMid, nose); // toward forehead
  up = sub(up, scale(ex, dot(up, ex)));
  const upN = norm(up);
  if (!(upN > 1e-5)) return null;
  const ey = scale(up, 1 / upN);
  const v = (p, o) => dot(sub(p, o), ey) / iod; // vertical (face frame), + = up
  const h = (p, o) => dot(sub(p, o), ex) / iod; // horizontal, + = subject's left

  const mR = P(LM.mouthR);
  const mL = P(LM.mouthL);
  const mMid = mid(mR, mL);
  const browH = (idx) => idx.reduce((s, i) => s + v(P(i), eyeMid), 0) / idx.length;
  const bR = browH(LM.browR);
  const bL = browH(LM.browL);
  const g = {
    iod,
    lipGap: v(P(LM.lipUpperInner), P(LM.lipLowerInner)),
    mouthWidth: norm(sub(mL, mR)) / iod,
    cornerLift: v(mMid, nose),
    mouthShift: -h(mMid, nose), // + = toward subject's right
    browR: bR,
    browL: bL,
    browHeight: 0.5 * (bR + bL),
  };
  for (const k in g) if (!Number.isFinite(g[k])) return null;
  return g;
}

// Population priors for geometry -> blendshape-like scale (0 at a typical
// neutral, ~1 at a typical strong expression). Person-specific offsets are
// removed by the baseline, scale differences by range adaptation.
const GEO = {
  jaw: (g) => g.lipGap / 0.45,
  smile: (g) => (g.cornerLift + 0.3) / 0.1,
  pucker: (g) => (0.8 - g.mouthWidth) / 0.2,
  wide: (g) => (g.mouthWidth - 0.8) / 0.2,
  brow: (g) => (g.browHeight - 0.35) / 0.1,
  side: (g) => g.mouthShift / 0.12,
  asym: (g) => (g.browR - g.browL) / 0.08,
};

/**
 * Raw (pre-calibration) feature vector for one frame.
 * Expressions are on a blendshape-like scale (~0 neutral, ~1 strong, not
 * clamped); head pose entries are radians. Works with `landmarks: null`
 * (blendshapes only) and with `blendshapes: null` (geometry/pose only).
 *
 * @param {object} frame tracker frame ({blendshapes, pose, landmarks, width?, height?})
 * @param {{side?: number, asym?: number}} [signs] blendshape sign corrections (+1/-1)
 * @returns {Float32Array|null} FEATURE_COUNT values, or null if the frame has no face
 */
export function rawFeatures(frame, signs = {}) {
  if (!frame || !frame.present) return null;
  const out = new Float32Array(FEATURE_COUNT);
  const bs = frame.blendshapes || {};
  const b = (n) => {
    const x = bs[n];
    return Number.isFinite(x) ? x : 0;
  };
  const m2 = (n) => 0.5 * (b(n + 'Left') + b(n + 'Right'));
  const pose = frame.pose || { yaw: 0, pitch: 0, roll: 0 };
  const yaw = Number.isFinite(pose.yaw) ? pose.yaw : 0;
  const pitch = Number.isFinite(pose.pitch) ? pose.pitch : 0;
  const roll = Number.isFinite(pose.roll) ? pose.roll : 0;

  const aspect = frame.width > 0 && frame.height > 0 ? frame.width / frame.height : 4 / 3;
  const g = frame.landmarks ? faceGeometry(frame.landmarks, aspect) : null;
  // Geometry from a strongly turned/tilted face leans on noisy depth: fade it out.
  const off = Math.max(Math.abs(yaw), Math.abs(pitch));
  const gw = g ? Math.min(1, Math.max(0, 1 - (off - 20 * DEG) / (20 * DEG))) : 0;
  const fuse = (bsVal, wGeo, geoFn) => {
    const w = wGeo * gw;
    return w > 0 ? (1 - w) * bsVal + w * geoFn(g) : bsVal;
  };

  const smileBs = m2('mouthSmile');
  const sSide = signs.side ?? 1;
  const sAsym = signs.asym ?? 1;
  const bsSide = (b('mouthRight') - b('mouthLeft') + 0.5 * (b('jawRight') - b('jawLeft'))) * sSide;
  const bsAsym =
    (b('browOuterUpRight') - b('browOuterUpLeft') + 0.5 * (b('browDownLeft') - b('browDownRight'))) * sAsym;

  out[FI.jawOpen] = fuse(b('jawOpen'), 0.5, GEO.jaw);
  out[FI.mouthSmile] = fuse(smileBs, 0.25, GEO.smile);
  out[FI.mouthFrown] = m2('mouthFrown');
  out[FI.mouthPucker] = fuse(b('mouthPucker'), 0.3, GEO.pucker);
  out[FI.mouthFunnel] = b('mouthFunnel');
  out[FI.mouthWide] = fuse(m2('mouthStretch'), 0.4, (gg) => GEO.wide(gg) * Math.max(0, 1 - 1.5 * smileBs));
  out[FI.mouthSide] = fuse(bsSide, 0.5, GEO.side);
  out[FI.browUp] = fuse(0.5 * b('browInnerUp') + 0.5 * m2('browOuterUp'), 0.4, GEO.brow);
  out[FI.browDown] = fuse(m2('browDown'), 0.3, (gg) => -GEO.brow(gg));
  out[FI.browAsym] = fuse(bsAsym, 0.4, GEO.asym);
  out[FI.eyeWide] = m2('eyeWide');
  out[FI.eyeSquint] = m2('eyeSquint');
  out[FI.cheekPuff] = b('cheekPuff');
  out[FI.noseSneer] = 0.8 * m2('noseSneer') + 0.2 * m2('mouthUpperUp');
  out[FI.headYaw] = yaw;
  out[FI.headPitch] = pitch;
  out[FI.headRoll] = roll;
  for (let i = 0; i < FEATURE_COUNT; i++) if (!Number.isFinite(out[i])) out[i] = 0;
  return out;
}

// ---------------------------------------------------------------------------
// Gesture helpers

/** Detects alternating swings (extremum-to-extremum moves) of a 1-D signal. */
class SwingDetector {
  constructor(hysteresis = 0.05) {
    this.h = hysteresis;
    this.reset();
  }
  reset() {
    this.prev = null; // last confirmed extremum {v, t}
    this.ext = null; // candidate extremum
    this.dir = 0; // +1 rising, -1 falling
    this.swings = [];
  }
  /** @returns {object|null} a newly completed swing {amp, dur, tStart, tEnd, dir} */
  update(x, t) {
    if (this.ext === null) {
      this.ext = { v: x, t };
      this.prev = { v: x, t };
      return null;
    }
    if (this.dir >= 0 && x > this.ext.v) this.ext = { v: x, t };
    else if (this.dir <= 0 && x < this.ext.v) this.ext = { v: x, t };
    if (this.dir === 0) {
      if (Math.abs(x - this.prev.v) > this.h) this.dir = x > this.prev.v ? 1 : -1;
      return null;
    }
    const reversed = this.dir > 0 ? x < this.ext.v - this.h : x > this.ext.v + this.h;
    if (!reversed) return null;
    const s = {
      amp: Math.abs(this.ext.v - this.prev.v),
      dur: this.ext.t - this.prev.t,
      tStart: this.prev.t,
      tEnd: this.ext.t,
      dir: this.dir,
    };
    this.prev = this.ext;
    this.ext = { v: x, t };
    this.dir = -this.dir;
    this.swings.push(s);
    if (this.swings.length > 8) this.swings.shift();
    return s;
  }
}

const GESTURE = {
  browFlash: { low: 0.25, high: 0.6, back: 0.3, riseMs: 300, maxMs: 900, refractoryMs: 1000 },
  mouthPop: { closed: 0.12, open: 0.6, minClosedMs: 250, riseMs: 150, refractoryMs: 600 },
  headShake: { amp: 0.2, maxSwingMs: 400, swings: 3, spanMs: 1300, crossRatio: 0.6, refractoryMs: 1500 },
  nod: { amp: 0.2, maxSwingMs: 450, swings: 2, spanMs: 1000, crossRatio: 0.6, refractoryMs: 1200 },
};

// ---------------------------------------------------------------------------

function freshRanges() {
  return CONF.map((c) => ({ range: c.range, peaks: [] }));
}

/**
 * Turns tracker frames into the calibrated FEATURES vector (see feature-names.js).
 */
export class FeatureExtractor {
  /**
   * @param {{holdMs?: number, smoothing?: boolean}} [opts]
   *   holdMs: hold the last output through face dropouts up to this long (default 400)
   *   smoothing: One-Euro smoothing on/off (default true; off is for tests/debug)
   */
  constructor({ holdMs = 400, smoothing = true } = {}) {
    this.holdMs = holdMs;
    this.smoothing = smoothing;
    this._listeners = new Map();
    this._filters = CONF.map((c) => new OneEuroFilter(c.euro));
    this._signs = { side: new SignCorrelator({ evidence: 2 }), asym: new SignCorrelator({ evidence: 2 }) };
    this._capture = null;
    this.resetCalibration();
  }

  // ---- events --------------------------------------------------------------

  /** @param {'gesture'} event @param {(e: {type: string, t: number}) => void} cb */
  on(event, cb) {
    if (!this._listeners.has(event)) this._listeners.set(event, new Set());
    this._listeners.get(event).add(cb);
    return this;
  }

  off(event, cb) {
    this._listeners.get(event)?.delete(cb);
    return this;
  }

  _emit(event, payload) {
    for (const cb of this._listeners.get(event) || []) {
      try {
        cb(payload);
      } catch (e) {
        console.error(e);
      }
    }
  }

  // ---- calibration ---------------------------------------------------------

  /** True once captureNeutral() has succeeded (or a calibrated state was loaded). */
  get calibrated() {
    return this._calibrated;
  }

  /** True while a captureNeutral() window is being recorded. */
  get capturing() {
    return !!this._capture;
  }

  /** Forget this person: baseline back to priors (auto mode), ranges back to priors. */
  resetCalibration() {
    this._calibrated = false;
    this._baseline = Float64Array.from(CONF, (c) => c.neutral);
    this._noise = new Float64Array(FEATURE_COUNT);
    this._ranges = freshRanges();
    this._boot = [];
    this._booted = false;
    this._resetDynamics();
  }

  _resetDynamics() {
    for (const f of this._filters) f.reset();
    this._hist = CONF.map(() => [0, 0, 0]);
    this._exc = CONF.map(() => ({ active: false, peak: 0, start: 0 }));
    this._lastT = null;
    this._lastPresentT = -Infinity;
    this._lastOut = null;
    this._lastEye = null;
    this._resetGestures();
  }

  _resetGestures() {
    this._g = {
      browLowT: -Infinity,
      browRise: null,
      jawClosedSince: null,
      jawLastClosedT: -Infinity,
      jawArmed: false,
      last: { browFlash: -Infinity, mouthPop: -Infinity, headShake: -Infinity, nod: -Infinity },
      yaw: new SwingDetector(0.05),
      pitch: new SwingDetector(0.05),
    };
  }

  /**
   * Record this person's neutral face: median of the raw features over the
   * next `ms` of face-present frames (by frame timestamps). Also estimates
   * per-feature noise so ranges never collapse below it.
   *
   * @param {number} [ms=1500]
   * @returns {Promise<{frames: number}>} rejects (Error with code 'no-face') if
   *   fewer than 5 face frames arrive within ms + 3 s of wall time.
   */
  captureNeutral(ms = 1500) {
    if (this._capture) this._capture.reject(Object.assign(new Error('superseded'), { code: 'cancelled' }));
    return new Promise((resolve, reject) => {
      const cap = { ms, start: null, samples: [], resolve, reject, timer: null };
      cap.timer = setTimeout(() => {
        if (this._capture !== cap) return;
        if (cap.samples.length >= 5) this._finishCapture();
        else {
          this._capture = null;
          reject(Object.assign(new Error('No face seen during neutral capture'), { code: 'no-face' }));
        }
      }, ms + 3000);
      cap.timer.unref?.();
      this._capture = cap;
    });
  }

  _finishCapture() {
    const cap = this._capture;
    this._capture = null;
    clearTimeout(cap.timer);
    if (cap.samples.length < 5) {
      cap.reject(Object.assign(new Error('No face seen during neutral capture'), { code: 'no-face' }));
      return;
    }
    for (let i = 0; i < FEATURE_COUNT; i++) {
      const col = cap.samples.map((s) => s[i]);
      const med = median(col);
      this._baseline[i] = med;
      this._noise[i] = 1.4826 * median(col.map((x) => Math.abs(x - med)));
    }
    this._calibrated = true;
    this._booted = true;
    this._exc = CONF.map(() => ({ active: false, peak: 0, start: 0 }));
    cap.resolve({ frames: cap.samples.length });
  }

  /** Calibration as plain JSON (baseline, noise, learned ranges, sign checks). */
  getState() {
    return {
      version: 1,
      calibrated: this._calibrated,
      booted: this._booted,
      baseline: Array.from(this._baseline),
      noise: Array.from(this._noise),
      ranges: this._ranges.map((r) => ({ range: r.range, peaks: r.peaks.map((p) => [p[0], p[1]]) })),
      signs: { side: this._signs.side.toJSON(), asym: this._signs.asym.toJSON() },
    };
  }

  /** Restore a getState() object (tolerates missing/old fields). */
  setState(s) {
    if (!s || typeof s !== 'object') return;
    const okArr = (a) => Array.isArray(a) && a.length === FEATURE_COUNT && a.every(Number.isFinite);
    this.resetCalibration();
    if (okArr(s.baseline)) this._baseline = Float64Array.from(s.baseline);
    if (okArr(s.noise)) this._noise = Float64Array.from(s.noise);
    if (Array.isArray(s.ranges) && s.ranges.length === FEATURE_COUNT) {
      this._ranges = s.ranges.map((r, i) => ({
        range: Number.isFinite(r?.range) && r.range > 0 ? r.range : CONF[i].range,
        peaks: Array.isArray(r?.peaks)
          ? r.peaks.filter((p) => Array.isArray(p) && p.every(Number.isFinite)).map((p) => [p[0], p[1]]).slice(-MAX_PEAKS)
          : [],
      }));
    }
    this._calibrated = !!s.calibrated && okArr(s.baseline);
    this._booted = this._calibrated || (!!s.booted && okArr(s.baseline));
    if (s.signs) {
      this._signs.side.load(s.signs.side);
      this._signs.asym.load(s.signs.asym);
    }
  }

  /** Debug snapshot: last raw vector, baseline, ranges. */
  get debug() {
    return {
      raw: this._lastRaw ? Array.from(this._lastRaw) : null,
      baseline: Array.from(this._baseline),
      ranges: this._ranges.map((r) => r.range),
      signs: { side: this._signs.side.sign, asym: this._signs.asym.sign },
    };
  }

  // ---- main ----------------------------------------------------------------

  /**
   * @param {object} frame tracker frame
   * @returns {Float32Array|null} FEATURE_COUNT calibrated + smoothed values;
   *   during a face dropout the last output is held for holdMs, then null.
   */
  process(frame) {
    const t = Number.isFinite(frame?.t) ? frame.t : this._lastT ?? 0;
    if (!frame || !frame.present) {
      if (this._lastOut && t - this._lastPresentT <= this.holdMs) return Float32Array.from(this._lastOut);
      if (this._lastOut) this._resetDynamics();
      return null;
    }
    if (t - this._lastPresentT > this.holdMs) this._resetDynamics();
    const dt = this._lastT === null ? 1 / 30 : Math.min(1, Math.max(0, (t - this._lastT) / 1000));
    this._lastT = t;
    this._lastPresentT = t;

    // sign checks for blendshape-only left/right conventions against geometry
    const signs = { side: this._signs.side.sign, asym: this._signs.asym.sign };
    const raw = rawFeatures(frame, signs);
    this._learnSigns(frame, dt);

    // blink rejection for eye features (blinks drive squint, reflections drive both)
    const bs = frame.blendshapes || {};
    const blink = 0.5 * ((bs.eyeBlinkLeft || 0) + (bs.eyeBlinkRight || 0));
    if (blink > 0.55 && this._lastEye) {
      raw[FI.eyeWide] = this._lastEye[0];
      raw[FI.eyeSquint] = this._lastEye[1];
    } else this._lastEye = [raw[FI.eyeWide], raw[FI.eyeSquint]];
    this._lastRaw = raw;

    if (this._capture) {
      const cap = this._capture;
      if (cap.start === null) cap.start = t;
      cap.samples.push(Array.from(raw));
      if (t - cap.start >= cap.ms) this._finishCapture();
    } else if (!this._calibrated) this._autoBaseline(raw, dt);

    const learn = this._booted && !this._capture;
    const norm = new Float32Array(FEATURE_COUNT);
    for (let i = 0; i < FEATURE_COUNT; i++) {
      const c = CONF[i];
      const d = raw[i] - this._baseline[i];
      let v;
      if (IS_POSE[i]) {
        v = d / c.range;
      } else {
        const mag = c.bipolar ? Math.abs(d) : Math.max(0, d);
        const h = this._hist[i];
        h[0] = h[1];
        h[1] = h[2];
        h[2] = mag;
        if (learn) this._updateRange(i, median3(h[0], h[1], h[2]), t, dt);
        v = mag / this._ranges[i].range;
        if (c.bipolar && d < 0) v = -v;
      }
      norm[i] = clamp(v, c.bipolar ? -1 : 0, 1);
    }

    const sm = new Float32Array(FEATURE_COUNT);
    for (let i = 0; i < FEATURE_COUNT; i++) {
      sm[i] = this.smoothing ? this._filters[i].filter(norm[i], t) : norm[i];
    }

    this._gestures(sm, t);

    const out = new Float32Array(FEATURE_COUNT);
    for (let i = 0; i < FEATURE_COUNT; i++) {
      const c = CONF[i];
      out[i] = deadzone(sm[i], c.dz, c.bipolar);
    }
    this._lastOut = out;
    return Float32Array.from(out);
  }

  _learnSigns(frame, dt) {
    if (!frame.landmarks || !frame.blendshapes) return;
    const aspect = frame.width > 0 && frame.height > 0 ? frame.width / frame.height : 4 / 3;
    const g = faceGeometry(frame.landmarks, aspect);
    if (!g) return;
    const b = (n) => frame.blendshapes[n] || 0;
    const bsSide = b('mouthRight') - b('mouthLeft') + 0.5 * (b('jawRight') - b('jawLeft'));
    const bsAsym = b('browOuterUpRight') - b('browOuterUpLeft') + 0.5 * (b('browDownLeft') - b('browDownRight'));
    this._signs.side.update(bsSide, GEO.side(g), dt);
    this._signs.asym.update(bsAsym, GEO.asym(g), dt);
  }

  _autoBaseline(raw, dt) {
    if (!this._booted) {
      this._boot.push(Array.from(raw));
      if (this._boot.length >= BOOTSTRAP_FRAMES) {
        for (let i = 0; i < FEATURE_COUNT; i++) this._baseline[i] = median(this._boot.map((s) => s[i]));
        this._boot = [];
        this._booted = true;
      }
      return;
    }
    for (let i = 0; i < FEATURE_COUNT; i++) {
      const c = CONF[i];
      const d = raw[i] - this._baseline[i];
      let tau;
      if (IS_POSE[i] || c.bipolar) tau = AUTO_SYM_TAU_S;
      else if (d < 0) tau = -d / this._ranges[i].range > 0.3 ? AUTO_SYM_TAU_S : AUTO_DOWN_TAU_S; // big dips = opposing expression
      else tau = d / this._ranges[i].range > 0.25 ? AUTO_UP_ACTIVE_TAU_S : AUTO_UP_TAU_S;
      this._baseline[i] += expAlpha(dt, tau) * d;
    }
  }

  /** Robust per-person range: fast up on new maxima, slow memory of excursion peaks. */
  _updateRange(i, x, t, dt) {
    const c = CONF[i];
    const r = this._ranges[i];
    const floor = Math.max(c.floor, NOISE_FLOOR_K * this._noise[i]);

    // excursion peak detection (hysteresis on the current range)
    const e = this._exc[i];
    const on = Math.max(0.2 * r.range, 0.5 * floor);
    if (!e.active) {
      if (x > on) {
        e.active = true;
        e.peak = x;
        e.start = t;
      }
    } else {
      if (x > e.peak) e.peak = x;
      if (x < 0.5 * on) {
        e.active = false;
        if (t - e.start >= 150) {
          r.peaks.push([e.peak, 1]);
          if (r.peaks.length > MAX_PEAKS) r.peaks.shift();
        }
      }
    }

    // age peaks
    const decay = Math.exp(-dt / PEAK_TAU_S);
    let wSum = 0;
    for (const p of r.peaks) {
      p[1] *= decay;
      wSum += p[1];
    }
    if (r.peaks.length && r.peaks[0][1] < 0.05) r.peaks = r.peaks.filter((p) => p[1] >= 0.05);

    let target = c.range;
    if (wSum > 0) {
      const q = weightedQuantile(r.peaks, PEAK_QUANTILE);
      target = (PRIOR_WEIGHT * c.range + wSum * q) / (PRIOR_WEIGHT + wSum);
    }
    if (x > r.range) r.range += expAlpha(dt, UP_TAU_S) * (x - r.range);
    else r.range += expAlpha(dt, target > r.range ? TARGET_UP_TAU_S : TARGET_DOWN_TAU_S) * (target - r.range);
    if (r.range < floor) r.range = floor;
  }

  // ---- gestures ------------------------------------------------------------

  _gestures(f, t) {
    const g = this._g;
    const fire = (type) => {
      if (t - g.last[type] < GESTURE[type].refractoryMs) return;
      g.last[type] = t;
      this._emit('gesture', { type, t });
    };

    // browFlash: fast raise (low -> high within riseMs) and back down within maxMs.
    const B = GESTURE.browFlash;
    const brow = f[FI.browUp];
    if (!g.browRise) {
      if (brow < B.low) g.browLowT = t;
      else if (brow > B.high) {
        g.browRise = t - g.browLowT <= B.riseMs ? { start: g.browLowT } : { start: g.browLowT, slow: true };
      }
    } else {
      if (brow < B.back) {
        if (!g.browRise.slow && t - g.browRise.start <= B.maxMs) fire('browFlash');
        g.browRise = null;
        g.browLowT = brow < B.low ? t : g.browLowT;
      } else if (t - g.browRise.start > B.maxMs) g.browRise.slow = true; // held raise
    }

    // mouthPop: mouth held closed, then snaps open fast.
    const P = GESTURE.mouthPop;
    const jaw = f[FI.jawOpen];
    if (jaw < P.closed) {
      if (g.jawClosedSince === null) g.jawClosedSince = t;
      g.jawArmed = false;
    } else {
      if (g.jawClosedSince !== null) {
        // leaving a closed run: arm only if it was long enough
        g.jawArmed = g.jawLastClosedT - g.jawClosedSince >= P.minClosedMs;
        g.jawClosedSince = null;
      }
      if (g.jawArmed && t - g.jawLastClosedT > P.riseMs) g.jawArmed = false;
      if (g.jawArmed && jaw > P.open) {
        fire('mouthPop');
        g.jawArmed = false;
      }
    }
    if (jaw < P.closed) g.jawLastClosedT = t;

    // headShake / nod: fast alternating swings on one axis, little on the other.
    const sy = g.yaw.update(f[FI.headYaw], t);
    const sp = g.pitch.update(f[FI.headPitch], t);
    if (sy) this._checkSwings('headShake', g.yaw, g.pitch, t, fire);
    if (sp) this._checkSwings('nod', g.pitch, g.yaw, t, fire);
  }

  _checkSwings(type, main, cross, t, fire) {
    const C = GESTURE[type];
    const sw = main.swings;
    if (sw.length < C.swings) return;
    const recent = sw.slice(-C.swings);
    if (!recent.every((s) => s.amp >= C.amp && s.dur <= C.maxSwingMs)) return;
    const t0 = recent[0].tStart;
    if (recent[recent.length - 1].tEnd - t0 > C.spanMs) return;
    const minAmp = Math.min(...recent.map((s) => s.amp));
    const crossAmp = Math.max(0, ...cross.swings.filter((s) => s.tEnd >= t0).map((s) => s.amp));
    if (crossAmp > C.crossRatio * minAmp) return;
    if (type === 'nod' && t - this._g.last.headShake < 800) return;
    fire(type);
    main.swings.length = 0;
  }
}

function clamp(x, lo, hi) {
  return x < lo ? lo : x > hi ? hi : x;
}

function deadzone(x, dz, bipolar) {
  const a = Math.abs(x);
  if (a <= dz) return 0;
  const y = Math.min(1, (a - dz) / (1 - dz));
  return bipolar && x < 0 ? -y : y;
}

function weightedQuantile(pairs, q) {
  const s = pairs.slice().sort((a, b) => a[0] - b[0]);
  const total = s.reduce((acc, p) => acc + p[1], 0);
  let acc = 0;
  for (const p of s) {
    acc += p[1];
    if (acc >= q * total) return p[0];
  }
  return s[s.length - 1][0];
}
