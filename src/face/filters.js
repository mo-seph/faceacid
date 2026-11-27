// Small, dependency-free signal filters used by the face module.
// Pure logic: runs in the browser and in Node.

/** First-order low-pass smoothing factor for a cutoff (Hz) and step (s). */
function alpha(cutoffHz, dtS) {
  const tau = 1 / (2 * Math.PI * cutoffHz);
  return 1 / (1 + tau / dtS);
}

/**
 * One-Euro filter (Casiez, Roussel & Vogel, CHI 2012): an adaptive low-pass
 * whose cutoff rises with the signal's speed, so it is very smooth at rest and
 * has little lag on fast moves.
 *
 *   cutoff = minCutoff + beta * |dx/dt|
 *
 * Units: minCutoff / dCutoff in Hz, beta in Hz per (unit/s), time in ms.
 */
export class OneEuroFilter {
  /**
   * @param {{minCutoff?: number, beta?: number, dCutoff?: number}} [opts]
   */
  constructor({ minCutoff = 1.0, beta = 0.5, dCutoff = 1.0 } = {}) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.reset();
  }

  /** Forget history; the next sample passes through unchanged. */
  reset() {
    this._x = null;
    this._dx = 0;
    this._t = null;
  }

  /** Last filtered value (or null before the first sample). */
  get value() {
    return this._x;
  }

  /** Last filtered derivative (units per second). */
  get velocity() {
    return this._dx;
  }

  /**
   * @param {number} x   raw sample
   * @param {number} tMs timestamp in ms (monotonic)
   * @returns {number} filtered sample
   */
  filter(x, tMs) {
    if (!Number.isFinite(x)) return this._x ?? 0;
    if (this._x === null || this._t === null) {
      this._x = x;
      this._dx = 0;
      this._t = tMs;
      return x;
    }
    let dt = (tMs - this._t) / 1000;
    if (!(dt > 0)) dt = 1 / 60; // duplicate / out-of-order timestamps
    if (dt > 1) dt = 1;
    this._t = tMs;
    const dxRaw = (x - this._x) / dt;
    this._dx += alpha(this.dCutoff, dt) * (dxRaw - this._dx);
    const cutoff = this.minCutoff + this.beta * Math.abs(this._dx);
    this._x += alpha(cutoff, dt) * (x - this._x);
    return this._x;
  }
}

/** Median of three numbers (cheap spike rejection). */
export function median3(a, b, c) {
  return Math.max(Math.min(a, b), Math.min(Math.max(a, b), c));
}

/** Median of an array of numbers (does not modify the input). */
export function median(arr) {
  if (!arr.length) return NaN;
  const s = Float64Array.from(arr).sort();
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

/** Exponential smoothing factor for time constant tauS over dtS seconds. */
export function expAlpha(dtS, tauS) {
  return 1 - Math.exp(-Math.max(0, dtS) / tauS);
}

/**
 * Learns, from data, whether signal `a` has the same or the opposite sign
 * convention as a reference signal `ref` (correlation of their deviations
 * from slow running means). Used to guard against left/right or up/down
 * convention mix-ups between MediaPipe outputs and landmark geometry.
 *
 * `sign` stays at its initial value until enough consistent evidence has
 * accumulated, then locks.
 */
export class SignCorrelator {
  /**
   * @param {{initial?: 1|-1, evidence?: number, agreement?: number, tauS?: number}} [opts]
   *   evidence: accumulated |product| needed before deciding;
   *   agreement: |sum|/sum|.| needed (0..1).
   */
  constructor({ initial = 1, evidence = 0.5, agreement = 0.6, tauS = 5 } = {}) {
    this.initial = initial;
    this.evidence = evidence;
    this.agreement = agreement;
    this.tauS = tauS;
    this.reset();
  }

  reset() {
    this.sign = this.initial;
    this.locked = false;
    this._ma = null;
    this._mr = null;
    this._s = 0;
    this._abs = 0;
  }

  /**
   * @param {number} a   signal whose convention is in question
   * @param {number} ref reference signal (defines the convention)
   * @param {number} dtS seconds since the previous update
   * @returns {1|-1} current sign estimate
   */
  update(a, ref, dtS) {
    if (this.locked || !Number.isFinite(a) || !Number.isFinite(ref)) return this.sign;
    if (this._ma === null) {
      this._ma = a;
      this._mr = ref;
      return this.sign;
    }
    const k = expAlpha(dtS, this.tauS);
    this._ma += k * (a - this._ma);
    this._mr += k * (ref - this._mr);
    const p = (a - this._ma) * (ref - this._mr);
    this._s += p;
    this._abs += Math.abs(p);
    if (this._abs >= this.evidence && Math.abs(this._s) >= this.agreement * this._abs) {
      this.sign = this._s >= 0 ? 1 : -1;
      this.locked = true;
    }
    return this.sign;
  }

  /** @returns {{sign: number, locked: boolean}} */
  toJSON() {
    return { sign: this.sign, locked: this.locked };
  }

  /** @param {{sign?: number, locked?: boolean}} s */
  load(s) {
    if (!s) return;
    if (s.sign === 1 || s.sign === -1) this.sign = s.sign;
    this.locked = !!s.locked;
  }
}
