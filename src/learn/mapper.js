// ExpressionMapper: learns face features -> synth params from examples.
//
// Pipeline
//   1. Standardise features. Each std is floored (absolute 0.05 and 10% of the
//      largest feature std) so a feature the person never moved -- whose
//      variance is pure tracker noise -- cannot be blown up to unit scale.
//   2. PCA (Jacobi eigendecomposition of the standardised covariance) to a
//      low-dimensional latent space z. `latentDim` is a minimum; dims are added
//      (up to `maxLatentDim`) until `varianceTarget` of the variance is
//      explained, because 8 guided poses can need more than 4 dims to stay
//      distinct -- collapsing two poses onto each other in latent space would
//      make them impossible to play separately.
//   3. Regression latent -> params, as   y(z) = ymean + W^T clampBox(z) + A^T phi(z)
//      * a ridge-linear trend W, evaluated on z clamped to a box slightly larger
//        than the training latents, so extrapolation is monotone but bounded;
//      * a residual expansion on m <= 150 centres (k-means, farthest-point init)
//        with a *gated normalised* Gaussian basis
//            phi_j(z) = k_j(z) / (sum_i k_i(z) + kappa),  k_j = exp(-|z-c_j|^2 / 2 s^2)
//        Inside the data sum k >> kappa, so the basis is a partition of unity:
//        between two poses the output is a convex blend of the poses' values
//        (monotone, no overshoot, no plateaus-with-cliffs as long as s is
//        comparable to the pose spacing). Far from the data the sum of k drops
//        below kappa and phi -> 0, so the prediction relaxes to the linear trend.
//        Plain (unnormalised) RBF kernel ridge would ring / overshoot between
//        sparse clustered poses and needs careful tuning per data set.
//      * coefficients A fitted by ridge least squares over ALL samples via the
//        m x m normal equations (cost O(n m^2)), so dense mirror data and noisy
//        guided clusters both average out noise; small ridge so each pose's
//        own parameter values are actually reached.
//      * bandwidth s = bandwidth * median inter-centre distance.
//   4. Optional per-parameter contrast expansion (affine, monotone) so a
//      parameter whose training targets only spanned e.g. 0.3..0.7 can reach
//      nearer 0 and 1. Outputs are always clamped to 0..1.
//   Confidence = exp(-0.5 * (max(0, dmin - r0) / s)^2) with dmin the distance to
//   the nearest centre and r0 the typical sample-to-centre distance.

import { PARAMS, PARAM_IDS, paramsToVector } from '../params.js';
import { FEATURE_COUNT } from '../face/feature-names.js';
import { INPUT_COUNT } from '../inputs.js';
import { jacobiEigen, solveSPD, matTmul } from './linalg.js';
import { defaultMap } from './default-map.js';

// Inputs are face features followed by body features. Vectors that only carry
// the face part (older profiles, body tracking off) are zero-padded.
const D = INPUT_COUNT;
const P = PARAMS.length;
const MAX_SAMPLES = 20000;     // reservoir cap for stored samples
const MAX_FIT = 6000;          // samples used per fit (even subsample above this)
const SAVE_CAP = 3000;         // samples stored in toJSON
const STD_FLOOR = 0.05;
const MIN_SAMPLES = 8;

/** Deterministic PRNG (mulberry32) so training is reproducible. */
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function evenIndices(n, k) {
  const out = new Array(k);
  for (let i = 0; i < k; i++) out[i] = Math.floor((i * n) / k);
  return out;
}

function percentile(sorted, q) {
  if (!sorted.length) return 0;
  const x = q * (sorted.length - 1);
  const i = Math.floor(x);
  const f = x - i;
  return i + 1 < sorted.length ? sorted[i] * (1 - f) + sorted[i + 1] * f : sorted[i];
}

/**
 * k-means on rows of Z (n x k) with farthest-point initialisation.
 * @returns {{ centres: Float64Array, m: number, assign: Int32Array, d2: Float64Array }}
 */
function kmeans(Z, n, k, m, iters, rand) {
  const C = new Float64Array(m * k);
  const d2 = new Float64Array(n).fill(Infinity);
  const assign = new Int32Array(n);
  // farthest-point init (starting from a random sample)
  let pick = Math.floor(rand() * n);
  let mm = 0;
  for (; mm < m; mm++) {
    for (let t = 0; t < k; t++) C[mm * k + t] = Z[pick * k + t];
    let best = -1;
    let bestD = -1;
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let t = 0; t < k; t++) { const u = Z[i * k + t] - C[mm * k + t]; s += u * u; }
      if (s < d2[i]) { d2[i] = s; assign[i] = mm; }
      if (d2[i] > bestD) { bestD = d2[i]; best = i; }
    }
    if (bestD <= 1e-18) { mm++; break; }   // every sample already coincides with a centre
    pick = best;
  }
  m = mm;
  const sums = new Float64Array(m * k);
  const counts = new Int32Array(m);
  for (let it = 0; it < iters; it++) {
    sums.fill(0); counts.fill(0);
    for (let i = 0; i < n; i++) {
      const a = assign[i];
      counts[a]++;
      for (let t = 0; t < k; t++) sums[a * k + t] += Z[i * k + t];
    }
    for (let j = 0; j < m; j++) {
      if (!counts[j]) continue;
      for (let t = 0; t < k; t++) C[j * k + t] = sums[j * k + t] / counts[j];
    }
    let changed = 0;
    for (let i = 0; i < n; i++) {
      let best = 0;
      let bd = Infinity;
      for (let j = 0; j < m; j++) {
        let s = 0;
        for (let t = 0; t < k; t++) { const u = Z[i * k + t] - C[j * k + t]; s += u * u; }
        if (s < bd) { bd = s; best = j; }
      }
      if (best !== assign[i]) changed++;
      assign[i] = best;
      d2[i] = bd;
    }
    if (!changed) break;
  }
  return { centres: C.slice(0, m * k), m, assign, d2 };
}

/**
 * Learns a smooth mapping from calibrated face features to normalised synth params.
 */
export class ExpressionMapper {
  constructor() {
    /** @type {Float32Array[]} */ this._feat = [];
    /** @type {Float32Array[]} */ this._par = [];
    this._seen = 0;
    this._rand = rng(12345);
    this._model = null;
  }

  /**
   * Add one training example. Samples with non-finite features are rejected.
   * Stores at most 20000 samples (reservoir sampling beyond that).
   * @param {ArrayLike<number>} features FEATURE_COUNT values
   * @param {Record<string, number>} params { id: norm }; missing ids -> default
   * @returns {boolean} true if accepted
   */
  addSample(features, params) {
    if (!features || features.length < FEATURE_COUNT) return false;
    const f = new Float32Array(D);
    for (let i = 0; i < D; i++) {
      const x = i < features.length ? features[i] : 0;
      if (typeof x !== 'number' || !Number.isFinite(x)) return false;
      f[i] = x;
    }
    const p = paramsToVector(params || {});
    for (let i = 0; i < P; i++) {
      const y = p[i];
      if (!Number.isFinite(y)) return false;
      p[i] = y < 0 ? 0 : y > 1 ? 1 : y;
    }
    this._seen++;
    if (this._feat.length < MAX_SAMPLES) {
      this._feat.push(f); this._par.push(p);
    } else {
      const j = Math.floor(this._rand() * this._seen);
      if (j < MAX_SAMPLES) { this._feat[j] = f; this._par[j] = p; }
    }
    return true;
  }

  /** @returns {number} */
  get sampleCount() { return this._feat.length; }

  /** Remove all samples and the trained model. */
  clear() {
    this._feat = []; this._par = []; this._seen = 0; this._model = null;
  }

  /** @returns {boolean} */
  get trained() { return !!this._model; }

  /**
   * Fit the model to the stored samples.
   * @param {object} [opts]
   * @param {number} [opts.latentDim=4]       minimum PCA dims (clamped to what the data supports)
   * @param {number} [opts.varianceTarget=0.9] add dims (up to maxLatentDim) until this much variance is explained; 0 = exactly latentDim
   * @param {number} [opts.maxLatentDim=8]
   * @param {number} [opts.contrast=1.0]      >1 stretches each param's trained range toward 0..1
   * @param {number} [opts.maxCentres=150]
   * @param {number} [opts.bandwidth=0.5]     kernel width as a fraction of the median inter-centre distance
   * @param {number} [opts.lambda=1e-3]       ridge on the kernel coefficients
   * @param {number} [opts.linearLambda=0.05] ridge on the linear trend (relative to latent variance)
   * @returns {{ ok: boolean, latentDim: number, explained: number[], error: number, reason?: string, centres?: number, ms?: number }}
   */
  train({
    latentDim = 4, varianceTarget = 0.9, maxLatentDim = 8, contrast = 1.0,
    maxCentres = 150, bandwidth = 0.5, lambda = 1e-3, linearLambda = 0.05,
  } = {}) {
    const t0 = (globalThis.performance ?? Date).now();
    const fail = (reason) => ({ ok: false, latentDim: 0, explained: [], error: NaN, reason });
    const N = this._feat.length;
    if (N < MIN_SAMPLES) return fail(`too few samples (${N} < ${MIN_SAMPLES})`);
    const idx = N > MAX_FIT ? evenIndices(N, MAX_FIT) : null;
    const n = idx ? MAX_FIT : N;
    const rowF = (i) => this._feat[idx ? idx[i] : i];
    const rowP = (i) => this._par[idx ? idx[i] : i];

    // 1. standardise
    const mean = new Float64Array(D);
    const std = new Float64Array(D);
    for (let i = 0; i < n; i++) { const f = rowF(i); for (let j = 0; j < D; j++) mean[j] += f[j]; }
    for (let j = 0; j < D; j++) mean[j] /= n;
    for (let i = 0; i < n; i++) { const f = rowF(i); for (let j = 0; j < D; j++) { const u = f[j] - mean[j]; std[j] += u * u; } }
    let maxStd = 0;
    for (let j = 0; j < D; j++) { std[j] = Math.sqrt(std[j] / n); if (std[j] > maxStd) maxStd = std[j]; }
    if (!(maxStd > 1e-4)) return fail('degenerate data: features do not vary');
    const floor = Math.max(STD_FLOOR, 0.1 * maxStd);
    for (let j = 0; j < D; j++) std[j] = Math.max(std[j], floor);
    const X = new Float64Array(n * D);
    for (let i = 0; i < n; i++) { const f = rowF(i); for (let j = 0; j < D; j++) X[i * D + j] = (f[j] - mean[j]) / std[j]; }

    // 2. PCA
    const cov = matTmul(X, X, n, D, D, 1 / n);
    const { values, vectors } = jacobiEigen(cov, D);
    let total = 0;
    for (let j = 0; j < D; j++) total += Math.max(0, values[j]);
    if (!(total > 1e-12)) return fail('degenerate data: features do not vary');
    let supported = 0;
    for (let j = 0; j < D; j++) if (values[j] > 1e-6 * total) supported++;
    const cap = Math.max(1, Math.min(supported, n - 1, D));
    let k = Math.max(1, Math.min(Math.round(latentDim) || 1, cap));
    let cum = 0;
    for (let j = 0; j < k; j++) cum += values[j] / total;
    const kMax = Math.min(cap, Math.max(k, maxLatentDim));
    while (varianceTarget > 0 && cum < varianceTarget && k < kMax) { cum += values[k] / total; k++; }
    const comps = new Float64Array(k * D);     // row t = component t
    for (let t = 0; t < k; t++) for (let j = 0; j < D; j++) comps[t * D + j] = vectors[j * D + t];
    const explained = Array.from({ length: k }, (_, t) => Math.max(0, values[t]) / total);
    const Z = new Float64Array(n * k);
    for (let i = 0; i < n; i++) {
      for (let t = 0; t < k; t++) {
        let s = 0;
        for (let j = 0; j < D; j++) s += X[i * D + j] * comps[t * D + j];
        Z[i * k + t] = s;
      }
    }
    const zMin = new Float64Array(k).fill(Infinity);
    const zMax = new Float64Array(k).fill(-Infinity);
    for (let i = 0; i < n; i++) for (let t = 0; t < k; t++) {
      const z = Z[i * k + t];
      if (z < zMin[t]) zMin[t] = z;
      if (z > zMax[t]) zMax[t] = z;
    }
    const boxLo = new Float64Array(k);
    const boxHi = new Float64Array(k);
    for (let t = 0; t < k; t++) {
      const r = zMax[t] - zMin[t];
      boxLo[t] = zMin[t] - 0.25 * r;
      boxHi[t] = zMax[t] + 0.25 * r;
    }

    // 3a. ridge-linear trend on z (latent is centred: mean of Z = 0)
    const Y = new Float64Array(n * P);
    const ymean = new Float64Array(P);
    for (let i = 0; i < n; i++) { const p = rowP(i); for (let q = 0; q < P; q++) { Y[i * P + q] = p[q]; ymean[q] += p[q]; } }
    for (let q = 0; q < P; q++) ymean[q] /= n;
    for (let i = 0; i < n; i++) for (let q = 0; q < P; q++) Y[i * P + q] -= ymean[q];
    const ZtZ = matTmul(Z, Z, n, k, k, 1 / n);
    let zvar = 0;
    for (let t = 0; t < k; t++) zvar += ZtZ[t * k + t];
    zvar /= k;
    for (let t = 0; t < k; t++) ZtZ[t * k + t] += linearLambda * zvar + 1e-12;
    const W = solveSPD(ZtZ, k, matTmul(Z, Y, n, k, P, 1 / n), P);   // k x P
    const R = new Float64Array(n * P);
    for (let i = 0; i < n; i++) {
      for (let q = 0; q < P; q++) {
        let s = Y[i * P + q];
        for (let t = 0; t < k; t++) s -= Z[i * k + t] * W[t * P + q];
        R[i * P + q] = s;
      }
    }

    // 3b. centres + bandwidth
    const km = kmeans(Z, n, k, Math.min(maxCentres, n), 12, rng(987));
    const m = km.m;
    const C = km.centres;
    let med;
    if (m > 1) {
      const ds = [];
      for (let a = 0; a < m; a++) for (let b = a + 1; b < m; b++) {
        let s = 0;
        for (let t = 0; t < k; t++) { const u = C[a * k + t] - C[b * k + t]; s += u * u; }
        ds.push(Math.sqrt(s));
      }
      ds.sort((x, y) => x - y);
      med = percentile(ds, 0.5);
    } else {
      med = Math.sqrt(zvar * k) || 1;
    }
    const sigma = Math.max(1e-3, bandwidth * med);
    const inv2s2 = 1 / (2 * sigma * sigma);
    const kappa = Math.exp(-0.5 * 2.5 * 2.5);      // gate: basis fades beyond ~2.5 sigma from every centre
    let r0 = 0;
    for (let i = 0; i < n; i++) r0 += km.d2[i];
    r0 = Math.sqrt(r0 / n);

    // 3c. gated normalised basis, ridge normal equations over all samples
    const Phi = new Float64Array(n * m);
    for (let i = 0; i < n; i++) {
      let sum = 0;
      for (let j = 0; j < m; j++) {
        let s = 0;
        for (let t = 0; t < k; t++) { const u = Z[i * k + t] - C[j * k + t]; s += u * u; }
        const v = Math.exp(-s * inv2s2);
        Phi[i * m + j] = v;
        sum += v;
      }
      const g = 1 / (sum + kappa);
      for (let j = 0; j < m; j++) Phi[i * m + j] *= g;
    }
    const AtA = matTmul(Phi, Phi, n, m, m, 1 / n);
    let tr = 0;
    for (let j = 0; j < m; j++) tr += AtA[j * m + j];
    const ridge = lambda * (tr / m) + 1e-12;
    for (let j = 0; j < m; j++) AtA[j * m + j] += ridge;
    const alpha = solveSPD(AtA, m, matTmul(Phi, R, n, m, P, 1 / n), P);   // m x P

    // training predictions -> error and contrast ranges
    let se = 0;
    const cols = Array.from({ length: P }, () => new Float64Array(n));
    for (let i = 0; i < n; i++) {
      for (let q = 0; q < P; q++) {
        let y = ymean[q] + Y[i * P + q] - R[i * P + q];   // = ymean + linear part
        for (let j = 0; j < m; j++) y += Phi[i * m + j] * alpha[j * P + q];
        y = y < 0 ? 0 : y > 1 ? 1 : y;
        const e = y - (Y[i * P + q] + ymean[q]);
        se += e * e;
        cols[q][i] = Y[i * P + q] + ymean[q];
      }
    }
    const error = Math.sqrt(se / (n * P));

    const cMin = new Float64Array(P);
    const cGain = new Float64Array(P).fill(1);
    const cLo = new Float64Array(P);
    const c = Math.max(1, Number.isFinite(contrast) ? contrast : 1);
    for (let q = 0; q < P; q++) {
      const s = cols[q].sort();
      const lo = percentile(s, 0.02);
      const hi = percentile(s, 0.98);
      const span = hi - lo;
      cMin[q] = lo; cLo[q] = lo;
      if (c > 1 && span > 0.05) {
        const ns = Math.min(1, c * span);
        let nlo = (lo + hi) / 2 - ns / 2;
        if (nlo < 0) nlo = 0;
        if (nlo + ns > 1) nlo = 1 - ns;
        cGain[q] = ns / span;
        cLo[q] = nlo;
      }
    }

    this._model = {
      k, mean, std, comps, explained, zMin, zMax, boxLo, boxHi, ymean, W,
      m, C, sigma, kappa, r0, alpha, cMin, cGain, cLo, error, contrast: c,
    };
    this._allocScratch();
    const ms = (globalThis.performance ?? Date).now() - t0;
    return { ok: true, latentDim: k, explained, error, centres: m, ms };
  }

  _allocScratch() {
    const M = this._model;
    this._x = new Float64Array(D);
    this._z = new Float64Array(M.k);
    this._kv = new Float64Array(M.m);
    this._y = new Float64Array(P);
  }

  /** writes latent into this._z */
  _project(features) {
    const M = this._model;
    const x = this._x;
    for (let j = 0; j < D; j++) {
      const v = features && j < features.length ? features[j] : 0;
      x[j] = ((Number.isFinite(v) ? v : 0) - M.mean[j]) / M.std[j];
    }
    for (let t = 0; t < M.k; t++) {
      let s = 0;
      const o = t * D;
      for (let j = 0; j < D; j++) s += x[j] * M.comps[o + j];
      this._z[t] = s;
    }
  }

  /**
   * Map a face feature vector to synth params. If untrained, falls back to
   * defaultMap() with confidence 0 and an empty latent.
   * @param {ArrayLike<number>} features
   * @returns {{ params: Record<string, number>, latent: number[], confidence: number }}
   */
  predict(features) {
    const M = this._model;
    if (!M) return { params: defaultMap(features), latent: [], confidence: 0 };
    this._project(features);
    const z = this._z, y = this._y, kv = this._kv;
    const k = M.k, m = M.m;
    for (let q = 0; q < P; q++) y[q] = M.ymean[q];
    for (let t = 0; t < k; t++) {
      let zt = z[t];
      if (zt < M.boxLo[t]) zt = M.boxLo[t]; else if (zt > M.boxHi[t]) zt = M.boxHi[t];
      const o = t * P;
      for (let q = 0; q < P; q++) y[q] += zt * M.W[o + q];
    }
    const inv2s2 = 1 / (2 * M.sigma * M.sigma);
    let sum = 0, dmin2 = Infinity;
    for (let j = 0; j < m; j++) {
      let s = 0;
      const o = j * k;
      for (let t = 0; t < k; t++) { const u = z[t] - M.C[o + t]; s += u * u; }
      if (s < dmin2) dmin2 = s;
      const v = Math.exp(-s * inv2s2);
      kv[j] = v;
      sum += v;
    }
    const g = 1 / (sum + M.kappa);
    for (let j = 0; j < m; j++) {
      const w = kv[j] * g;
      if (w < 1e-12) continue;
      const o = j * P;
      for (let q = 0; q < P; q++) y[q] += w * M.alpha[o + q];
    }
    const params = {};
    for (let q = 0; q < P; q++) {
      let v = M.cLo[q] + (y[q] - M.cMin[q]) * M.cGain[q];
      v = v < 0 ? 0 : v > 1 ? 1 : v;
      params[PARAM_IDS[q]] = Number.isFinite(v) ? v : M.ymean[q];
    }
    const excess = Math.max(0, Math.sqrt(dmin2) - M.r0) / M.sigma;
    let confidence = Math.exp(-0.5 * excess * excess);
    if (!Number.isFinite(confidence)) confidence = 0;
    return { params, latent: Array.from(z), confidence };
  }

  /**
   * Latent coordinates of a feature vector (first two dims are for the 2-D plot).
   * @param {ArrayLike<number>} features
   * @returns {number[]} empty if untrained
   */
  project(features) {
    if (!this._model) return [];
    this._project(features);
    return Array.from(this._z);
  }

  /**
   * Latents of the stored samples (projected with the current model).
   * @returns {{ latent: number[], params: Record<string, number> }[]} empty if untrained
   */
  sampleLatents() {
    if (!this._model) return [];
    return this._feat.map((f, i) => {
      const params = {};
      const p = this._par[i];
      for (let q = 0; q < P; q++) params[PARAM_IDS[q]] = p[q];
      return { latent: this.project(f), params };
    });
  }

  /**
   * Per-latent-dimension [min, max] of the training latents (for plot scaling).
   * @returns {[number, number][]} empty if untrained
   */
  get latentBounds() {
    const M = this._model;
    if (!M) return [];
    return Array.from({ length: M.k }, (_, t) => [M.zMin[t], M.zMax[t]]);
  }

  /** Training-set summary of the current model, or null. */
  get info() {
    const M = this._model;
    return M ? { latentDim: M.k, explained: M.explained.slice(), error: M.error, centres: M.m, contrast: M.contrast } : null;
  }

  /** Plain JSON: the trained model (exact) plus up to 3000 samples. */
  toJSON() {
    const N = this._feat.length;
    const keep = N > SAVE_CAP ? evenIndices(N, SAVE_CAP) : null;
    const pick = (arr) => (keep ? keep.map((i) => arr[i]) : arr).map((v) => Array.from(v));
    let model = null;
    const M = this._model;
    if (M) {
      model = {};
      for (const [key, v] of Object.entries(M)) model[key] = ArrayBuffer.isView(v) ? Array.from(v) : v;
    }
    return {
      type: 'ExpressionMapper', version: 1,
      featureCount: D, paramIds: PARAM_IDS.slice(),
      model,
      samples: { features: pick(this._feat), params: pick(this._par) },
    };
  }

  /**
   * @param {object} o output of toJSON()
   * @returns {ExpressionMapper}
   */
  static fromJSON(o) {
    const mp = new ExpressionMapper();
    if (!o || typeof o !== 'object') return mp;
    const sf = o.samples?.features || [];
    const sp = o.samples?.params || [];
    const ids = Array.isArray(o.paramIds) ? o.paramIds : PARAM_IDS;
    for (let i = 0; i < sf.length; i++) {
      const p = {};
      ids.forEach((id, q) => { if (sp[i]) p[id] = sp[i][q]; });
      mp.addSample(sf[i], p);
    }
    const sameLayout = o.featureCount === D && ids.length === P && ids.every((id, q) => id === PARAM_IDS[q]);
    if (o.model && sameLayout) {
      const M = {};
      const f64 = new Set(['mean', 'std', 'comps', 'zMin', 'zMax', 'boxLo', 'boxHi', 'ymean', 'W', 'C', 'alpha', 'cMin', 'cGain', 'cLo']);
      for (const [key, v] of Object.entries(o.model)) M[key] = f64.has(key) ? Float64Array.from(v) : v;
      mp._model = M;
      mp._allocScratch();
    }
    return mp;
  }
}

export { defaultMap };
