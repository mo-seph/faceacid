// Calibrated upper-body posture features from MediaPipe Pose landmarks.
// Pure logic (no DOM) so it runs in Node tests.
//
// Input: 33 pose landmarks in normalised, UN-mirrored image coordinates with a
// `visibility` score. Output: Float32Array(BODY_COUNT) in the order of
// body-feature-names.js; torso features are relative to the person's resting
// posture and scaled by their shoulder width, so they do not depend on how far
// from the camera they sit. Hand features are absolute (0 = hand down or out
// of shot) because "hands in my lap" is the natural zero for everyone.
import { BODY_COUNT, BODY_INDEX as BI } from './body-feature-names.js';
import { OneEuroFilter, median, expAlpha } from '../face/filters.js';
import { clamp01 } from '../params.js';

const LM = { earL: 7, earR: 8, shL: 11, shR: 12, wrL: 15, wrR: 16 };
const VIS = 0.5;
const RANGE = { lean: 0.6, tilt: (15 * Math.PI) / 180, near: 0.3, shrug: 0.12 };
const DEADZONE = 0.05;
const BOOT_FRAMES = 15;
const AUTO_TAU_S = 30;

const vis = (p) => (p ? p.visibility ?? 1 : 0);

/**
 * Raw posture measurements for one frame, or null if the shoulders are not visible.
 * @param {Array<{x:number,y:number,visibility?:number}>} lms 33 pose landmarks
 * @param {number} aspect image width / height
 */
export function rawBody(lms, aspect = 4 / 3) {
  if (!Array.isArray(lms) || lms.length < 17) return null;
  const P = (i) => ({ x: lms[i].x * aspect, y: lms[i].y, v: vis(lms[i]), inShot: lms[i].y < 1.02 && lms[i].y > -0.2 });
  const shL = P(LM.shL), shR = P(LM.shR);
  if (shL.v < VIS || shR.v < VIS) return null;
  const dx = shL.x - shR.x, dy = shL.y - shR.y; // toward the subject's left (image right)
  const S = Math.hypot(dx, dy);
  if (!(S > 0.05)) return null;
  const midX = (shL.x + shR.x) / 2, midY = (shL.y + shR.y) / 2;
  const earL = P(LM.earL), earR = P(LM.earR);
  const neck = earL.v >= VIS && earR.v >= VIS ? (midY - (earL.y + earR.y) / 2) / S : null;
  const hand = (wr, sh, outSign) => {
    if (wr.v < VIS || !wr.inShot) return { up: 0, out: 0 };
    return {
      up: clamp01(((sh.y - wr.y) / S + 0.8) / 1.8), // 0 ≈ waist, 0.45 ≈ shoulder, 1 ≈ above the head
      out: clamp01((outSign * (wr.x - sh.x)) / S / 1.5),
    };
  };
  return {
    x: midX, S, neck,
    tilt: -Math.atan2(dy, dx), // + = tilted toward the subject's right (matches headRoll)
    handR: hand(P(LM.wrR), shR, -1),
    handL: hand(P(LM.wrL), shL, 1),
  };
}

export class BodyExtractor {
  constructor({ holdMs = 400 } = {}) {
    this.holdMs = holdMs;
    this._filters = Array.from({ length: BODY_COUNT }, () => new OneEuroFilter({ minCutoff: 1.0, beta: 1.0, dCutoff: 1.0 }));
    this.resetCalibration();
  }

  get calibrated() { return this._calibrated; }

  resetCalibration() {
    this._calibrated = false;
    this._base = null; // { x, S, tilt, neck }
    this._boot = [];
    this._capture = null;
    this._lastOut = null;
    this._lastT = null;
    this._lastPresentT = -Infinity;
    for (const f of this._filters) f.reset();
  }

  /** Use the next `ms` of frames as this person's resting posture. */
  captureNeutral(ms = 1500) {
    this._capture = { ms, start: null, samples: [] };
  }

  getState() {
    return { version: 1, calibrated: this._calibrated, base: this._base ? { ...this._base } : null };
  }

  setState(s) {
    this.resetCalibration();
    const b = s && s.base;
    if (b && [b.x, b.S, b.tilt].every(Number.isFinite) && b.S > 0) {
      this._base = { x: b.x, S: b.S, tilt: b.tilt, neck: Number.isFinite(b.neck) ? b.neck : null };
      this._calibrated = !!s.calibrated;
    }
  }

  _setBase(samples) {
    const col = (k) => { const v = samples.map((s) => s[k]).filter(Number.isFinite); return v.length ? median(v) : null; };
    this._base = { x: col('x'), S: col('S'), tilt: col('tilt'), neck: col('neck') };
  }

  /**
   * @param {{landmarks: Array}|null} body tracker frame.body
   * @param {number} t ms
   * @param {number} [aspect]
   * @returns {Float32Array|null} BODY_COUNT values; held for holdMs through dropouts, then null
   */
  process(body, t, aspect = 4 / 3) {
    const raw = body && body.landmarks ? rawBody(body.landmarks, aspect) : null;
    if (!raw) {
      if (this._lastOut && t - this._lastPresentT <= this.holdMs) return Float32Array.from(this._lastOut);
      if (this._lastOut) { this._lastOut = null; for (const f of this._filters) f.reset(); }
      return null;
    }
    const dt = this._lastT === null ? 1 / 30 : Math.min(1, Math.max(0, (t - this._lastT) / 1000));
    this._lastT = t;
    this._lastPresentT = t;

    if (this._capture) {
      const c = this._capture;
      if (c.start === null) c.start = t;
      c.samples.push(raw);
      if (t - c.start >= c.ms && c.samples.length >= 5) {
        this._setBase(c.samples);
        this._calibrated = true;
        this._capture = null;
      }
    } else if (!this._base) {
      this._boot.push(raw);
      if (this._boot.length >= BOOT_FRAMES) { this._setBase(this._boot); this._boot = []; }
    } else if (!this._calibrated) {
      // uncalibrated: let the resting posture follow slowly
      const a = expAlpha(dt, AUTO_TAU_S), b = this._base;
      b.x += a * (raw.x - b.x);
      b.S += a * (raw.S - b.S);
      b.tilt += a * (raw.tilt - b.tilt);
      if (raw.neck !== null) b.neck = b.neck === null ? raw.neck : b.neck + a * (raw.neck - b.neck);
    }

    const b = this._base || raw;
    const v = new Float32Array(BODY_COUNT);
    const bip = (x) => Math.max(-1, Math.min(1, x));
    v[BI.bodyLean] = bip(-(raw.x - b.x) / b.S / RANGE.lean); // + = toward the subject's right
    v[BI.bodyTilt] = bip((raw.tilt - b.tilt) / RANGE.tilt);
    v[BI.bodyNear] = bip(Math.log(raw.S / b.S) / RANGE.near);
    v[BI.shrug] = raw.neck !== null && b.neck !== null && b.neck !== undefined ? clamp01((b.neck - raw.neck) / RANGE.shrug) : 0;
    v[BI.handRUp] = raw.handR.up;
    v[BI.handLUp] = raw.handL.up;
    v[BI.handROut] = raw.handR.out;
    v[BI.handLOut] = raw.handL.out;

    const out = new Float32Array(BODY_COUNT);
    for (let i = 0; i < BODY_COUNT; i++) {
      let x = this._filters[i].filter(Number.isFinite(v[i]) ? v[i] : 0, t);
      const m = Math.abs(x);
      x = m <= DEADZONE ? 0 : (Math.sign(x) * (m - DEADZONE)) / (1 - DEADZONE);
      out[i] = x;
    }
    this._lastOut = out;
    return Float32Array.from(out);
  }
}

/**
 * Built-in body mapping, layered on top of the face defaultMap: nudges an
 * existing { id: norm } params object in place and returns it.
 */
export function defaultBodyMap(params, b) {
  const add = (id, d) => { params[id] = clamp01(params[id] + d); };
  const hands = Math.max(b[BI.handRUp], b[BI.handLUp]);
  const spread = (b[BI.handROut] + b[BI.handLOut]) / 2;
  add('cutoff', 0.45 * b[BI.handRUp]);
  add('resonance', 0.3 * b[BI.handLUp]);
  add('envMod', 0.3 * b[BI.handLUp]);
  add('reverbMix', 0.5 * spread);
  add('delayMix', 0.35 * spread);
  add('drive', 0.4 * Math.max(0, b[BI.bodyNear]));
  add('drumLevel', -0.5 * Math.max(0, -b[BI.bodyNear]));
  add('crush', 0.6 * b[BI.shrug]);
  add('wave', 0.4 * Math.abs(b[BI.bodyTilt]));
  add('delayFb', 0.3 * Math.abs(b[BI.bodyLean]));
  add('density', 0.3 * hands);
  add('chaos', 0.3 * hands * spread);
  return params;
}
