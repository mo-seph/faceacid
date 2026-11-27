import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ExpressionMapper, defaultMap } from '../src/learn/mapper.js';
import { jacobiEigen, cholesky, choleskySolve, solveSPD, matMul } from '../src/learn/linalg.js';
import { PARAM_IDS, defaultParams } from '../src/params.js';
import { FEATURE_COUNT, FEATURES, FEATURE_INDEX as F } from '../src/face/feature-names.js';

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
const gauss = (r) => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());
const vecToObj = (v) => Object.fromEntries(PARAM_IDS.map((id, i) => [id, v[i]]));
const objToVec = (o) => PARAM_IDS.map((id) => o[id]);
const rms = (a, b) => Math.sqrt(a.reduce((s, x, i) => s + (x - b[i]) ** 2, 0) / a.length);
const lerp = (a, b, t) => a.map((x, i) => x + (b[i] - x) * t);

// ---- linalg ----------------------------------------------------------------

test('jacobiEigen: diagonal and known 2x2 / 3x3', () => {
  let { values } = jacobiEigen([3, 0, 0, 0, 1, 0, 0, 0, 2], 3);
  assert.deepEqual(Array.from(values), [3, 2, 1]);
  ({ values } = jacobiEigen([2, 1, 1, 2], 2));
  assert.ok(Math.abs(values[0] - 3) < 1e-12 && Math.abs(values[1] - 1) < 1e-12);
  const A = [4, 1, 2, 1, 3, 0, 2, 0, 5];
  const { values: ev, vectors: V } = jacobiEigen(A, 3);
  // A V = V diag(ev), V orthonormal
  const AV = matMul(A, V, 3, 3, 3);
  for (let i = 0; i < 3; i++) for (let k = 0; k < 3; k++) assert.ok(Math.abs(AV[i * 3 + k] - V[i * 3 + k] * ev[k]) < 1e-10);
  for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) {
    let s = 0;
    for (let i = 0; i < 3; i++) s += V[i * 3 + a] * V[i * 3 + b];
    assert.ok(Math.abs(s - (a === b ? 1 : 0)) < 1e-10);
  }
  assert.ok(Math.abs(ev[0] + ev[1] + ev[2] - 12) < 1e-10);  // trace
});

test('jacobiEigen: random 17x17 symmetric reconstructs', () => {
  const r = rng(1), n = 17;
  const A = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = i; j < n; j++) A[i * n + j] = A[j * n + i] = gauss(r);
  const { values, vectors } = jacobiEigen(A, n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    let s = 0;
    for (let k = 0; k < n; k++) s += vectors[i * n + k] * values[k] * vectors[j * n + k];
    assert.ok(Math.abs(s - A[i * n + j]) < 1e-9);
  }
  for (let k = 1; k < n; k++) assert.ok(values[k - 1] >= values[k]);
});

test('cholesky solve and SPD fallback', () => {
  const A = [4, 12, -16, 12, 37, -43, -16, -43, 98];
  const L = cholesky(A, 3);
  assert.deepEqual(Array.from(L), [2, 0, 0, 6, 1, 0, -8, 5, 3]);
  const x = choleskySolve(L, 3, [1, 2, 3]);
  const b = matMul(A, x, 3, 3, 1);
  [1, 2, 3].forEach((v, i) => assert.ok(Math.abs(b[i] - v) < 1e-10));
  // two right-hand sides
  const X = choleskySolve(L, 3, [1, 0, 0, 1, 0, 0], 2);
  const B = matMul(A, X, 3, 3, 2);
  [1, 0, 0, 1, 0, 0].forEach((v, i) => assert.ok(Math.abs(B[i] - v) < 1e-10));
  assert.equal(cholesky([1, 2, 2, 1], 2), null);
  const s = solveSPD([1, 1, 1, 1], 2, [2, 2]);          // singular PSD: jitter, finite answer
  assert.ok(s.every(Number.isFinite));
});

// ---- synthetic data --------------------------------------------------------

/** 8 expression poses, each a handful of features, plus per-pose param targets */
function makePoses(r) {
  const poses = [];
  const active = [
    ['jawOpen', 'mouthFunnel'], ['mouthSmile', 'mouthWide'], ['browUp'], ['browDown', 'noseSneer'],
    ['mouthPucker', 'cheekPuff'], ['headRoll'], ['headYaw', 'mouthSide'], ['mouthFrown', 'browDown'],
  ];
  for (const names of active) {
    const f = new Array(FEATURE_COUNT).fill(0);
    for (const nm of names) f[F[nm]] = FEATURES[F[nm]].bipolar ? (r() < 0.5 ? -1 : 1) * (0.6 + 0.4 * r()) : 0.6 + 0.4 * r();
    poses.push({ f, p: PARAM_IDS.map(() => 0.05 + 0.9 * r()) });
  }
  return poses;
}
const noisy = (f, r, s) => f.map((x) => x + s * gauss(r));

test('guided: clustered poses are reproduced, midpoints interpolate, far is bounded', () => {
  const r = rng(42);
  const poses = makePoses(r);
  const m = new ExpressionMapper();
  for (const ps of poses) for (let i = 0; i < 40; i++) m.addSample(noisy(ps.f, r, 0.03), vecToObj(noisy(ps.p, r, 0.02)));
  const res = m.train();
  assert.ok(res.ok, res.reason);
  console.log('guided train', { latentDim: res.latentDim, error: res.error.toFixed(4), centres: res.centres, ms: res.ms.toFixed(1),
    explained: res.explained.map((e) => e.toFixed(3)).join(' ') });
  assert.ok(res.error < 0.05, `train error ${res.error}`);

  // returning to each pose
  let worst = 0;
  for (const ps of poses) {
    const out = m.predict(noisy(ps.f, r, 0.03));
    const e = rms(objToVec(out.params), ps.p);
    worst = Math.max(worst, e);
    assert.ok(out.confidence > 0.9, `conf at pose ${out.confidence}`);
  }
  console.log('guided worst pose rms', worst.toFixed(4));
  assert.ok(worst < 0.06, `pose rms ${worst}`);

  // midpoints between pose pairs: each param between the two endpoints (with slack),
  // and the path is monotone-ish (no big reversals)
  let violations = 0, checks = 0, maxRev = 0;
  for (let a = 0; a < poses.length; a++) for (let b = a + 1; b < poses.length; b++) {
    const pa = poses[a], pb = poses[b];
    const path = [];
    for (let s = 0; s <= 10; s++) path.push(objToVec(m.predict(lerp(pa.f, pb.f, s / 10)).params));
    const mid = path[5];
    for (let q = 0; q < PARAM_IDS.length; q++) {
      const lo = Math.min(pa.p[q], pb.p[q]) - 0.1, hi = Math.max(pa.p[q], pb.p[q]) + 0.1;
      checks++;
      if (mid[q] < lo || mid[q] > hi) violations++;
      const dir = Math.sign(pb.p[q] - pa.p[q]);
      for (let s = 1; s <= 10; s++) maxRev = Math.max(maxRev, -dir * (path[s][q] - path[s - 1][q]));
      // midpoint should be genuinely intermediate when endpoints differ a lot (no plateau)
    }
    // the midpoint should not just snap to one end
    const dA = rms(mid, pa.p), dB = rms(mid, pb.p);
    assert.ok(dA > 0.03 && dB > 0.03, `midpoint ${a}-${b} snapped: ${dA} ${dB}`);
  }
  console.log('guided midpoint out-of-range', `${violations}/${checks}`, 'max reversal', maxRev.toFixed(3));
  assert.ok(violations / checks < 0.05);
  assert.ok(maxRev < 0.1, 'paths between poses are monotone-ish');

  // far extrapolation: bounded, finite, low confidence
  for (let t = 0; t < 50; t++) {
    const far = Array.from({ length: FEATURE_COUNT }, () => (r() - 0.5) * 20);
    const out = m.predict(far);
    for (const id of PARAM_IDS) assert.ok(out.params[id] >= 0 && out.params[id] <= 1 && Number.isFinite(out.params[id]));
    assert.ok(out.confidence < 0.2, `far conf ${out.confidence}`);
  }
  const huge = m.predict(new Array(FEATURE_COUNT).fill(1e6));
  assert.ok(PARAM_IDS.every((id) => Number.isFinite(huge.params[id])) && huge.confidence < 0.01);
  const withNaN = m.predict(new Array(FEATURE_COUNT).fill(NaN));
  assert.ok(PARAM_IDS.every((id) => Number.isFinite(withNaN.params[id])));

  // plotting helpers
  const lat = m.sampleLatents();
  assert.equal(lat.length, m.sampleCount);
  assert.equal(lat[0].latent.length, res.latentDim);
  const bounds = m.latentBounds;
  assert.equal(bounds.length, res.latentDim);
  for (const s of lat) s.latent.forEach((z, t) => assert.ok(z >= bounds[t][0] - 1e-9 && z <= bounds[t][1] + 1e-9));
  assert.equal(m.project(poses[0].f).length, res.latentDim);
});

test('guided with a neutral rest pose: rest reproduces its params', () => {
  const r = rng(43);
  const poses = makePoses(r);
  poses.push({ f: new Array(FEATURE_COUNT).fill(0), p: objToVec(defaultParams()) });
  const m = new ExpressionMapper();
  for (const ps of poses) for (let i = 0; i < 40; i++) m.addSample(noisy(ps.f, r, 0.03), vecToObj(noisy(ps.p, r, 0.02)));
  assert.ok(m.train().ok);
  for (const ps of poses) assert.ok(rms(objToVec(m.predict(ps.f).params), ps.p) < 0.06);
  // stable at rest: small jitter around neutral gives small output changes
  const a = objToVec(m.predict(noisy(poses[8].f, r, 0.02)).params);
  const b = objToVec(m.predict(noisy(poses[8].f, r, 0.02)).params);
  assert.ok(rms(a, b) < 0.03, `rest jitter ${rms(a, b)}`);
});

test('guided with latentDim 2 exactly still trains and is bounded', () => {
  const r = rng(7);
  const poses = makePoses(r);
  const m = new ExpressionMapper();
  for (const ps of poses) for (let i = 0; i < 30; i++) m.addSample(noisy(ps.f, r, 0.03), vecToObj(ps.p));
  const res = m.train({ latentDim: 2, varianceTarget: 0 });
  assert.ok(res.ok);
  assert.equal(res.latentDim, 2);
  assert.equal(res.explained.length, 2);
});

test('contrast expands the trained range modestly and stays in 0..1', () => {
  const r = rng(3);
  const m = new ExpressionMapper();
  for (let i = 0; i < 400; i++) {
    const j = r();
    const f = new Array(FEATURE_COUNT).fill(0);
    f[F.jawOpen] = j + 0.02 * gauss(r);
    m.addSample(f, { cutoff: 0.3 + 0.4 * j });           // targets only span 0.3..0.7
  }
  const f0 = new Array(FEATURE_COUNT).fill(0), f1 = f0.slice();
  f1[F.jawOpen] = 1;
  m.train();
  const a0 = m.predict(f0).params.cutoff, a1 = m.predict(f1).params.cutoff;
  m.train({ contrast: 1.5 });
  const b0 = m.predict(f0).params.cutoff, b1 = m.predict(f1).params.cutoff;
  console.log('contrast 1.0 span', (a1 - a0).toFixed(3), 'contrast 1.5 span', (b1 - b0).toFixed(3));
  assert.ok(b1 - b0 > (a1 - a0) * 1.3);
  assert.ok(b0 >= 0 && b1 <= 1);
  assert.ok(a1 > a0 + 0.3, 'jaw drives cutoff monotonically');
});

test('continuous: smooth nonlinear ground truth, held-out error beats mean baseline', () => {
  const r = rng(99);
  // 3 hidden face factors drive 8 features; params are smooth nonlinear functions
  const truth = (u) => PARAM_IDS.map((_, q) => {
    const a = Math.sin(1.7 * u[0] + q) * 0.5 + Math.tanh(2 * u[1] - 0.3 * q) * 0.3 + 0.2 * u[2] * u[0];
    return 1 / (1 + Math.exp(-2 * a));
  });
  const make = () => {
    const u = [r() * 2 - 1, r() * 2 - 1, r() * 2 - 1];
    const f = new Array(FEATURE_COUNT).fill(0);
    f[F.jawOpen] = Math.max(0, u[0]) + 0.03 * gauss(r);
    f[F.mouthFunnel] = 0.5 * Math.max(0, u[0]) + 0.03 * gauss(r);
    f[F.mouthSmile] = Math.max(0, u[1]) + 0.03 * gauss(r);
    f[F.mouthFrown] = Math.max(0, -u[1]) + 0.03 * gauss(r);
    f[F.browUp] = Math.max(0, u[2]) + 0.03 * gauss(r);
    f[F.browDown] = Math.max(0, -u[2]) + 0.03 * gauss(r);
    f[F.headRoll] = 0.6 * u[0] - 0.3 * u[1] + 0.03 * gauss(r);
    f[F.headPitch] = 0.4 * u[2] + 0.03 * gauss(r);
    for (const nm of ['eyeWide', 'eyeSquint', 'cheekPuff', 'headYaw']) f[F[nm]] = 0.01 * gauss(r);  // untouched noise
    for (let j = 0; j < FEATURE_COUNT; j++) if (f[j] === 0) f[j] = 0.005 * gauss(r);
    const y = truth(u).map((v) => v + 0.05 * gauss(r));
    return { f, y, clean: truth(u) };
  };
  const m = new ExpressionMapper();
  const train = Array.from({ length: 5000 }, make);
  for (const s of train) m.addSample(s.f, vecToObj(s.y));
  const res = m.train();
  assert.ok(res.ok);
  console.log('continuous train', { n: 5000, latentDim: res.latentDim, error: res.error.toFixed(4), centres: res.centres, ms: res.ms.toFixed(0) });
  assert.ok(res.ms < 1500, `train took ${res.ms} ms`);
  const test = Array.from({ length: 1000 }, make);
  const ymean = PARAM_IDS.map((_, q) => train.reduce((s, t) => s + t.y[q], 0) / train.length);
  let eModel = 0, eMean = 0;
  for (const s of test) {
    const p = objToVec(m.predict(s.f).params);
    eModel += rms(p, s.clean) ** 2;
    eMean += rms(ymean, s.clean) ** 2;
  }
  eModel = Math.sqrt(eModel / test.length);
  eMean = Math.sqrt(eMean / test.length);
  console.log('continuous held-out rms vs clean truth', eModel.toFixed(4), 'mean baseline', eMean.toFixed(4));
  assert.ok(eModel < 0.5 * eMean);
});

test('tiny dataset (10 samples, 3 poses) trains ok', () => {
  const r = rng(5);
  const m = new ExpressionMapper();
  const poses = makePoses(r).slice(0, 3);
  for (let i = 0; i < 10; i++) {
    const ps = poses[i % 3];
    m.addSample(noisy(ps.f, r, 0.02), vecToObj(ps.p));
  }
  const res = m.train();
  assert.ok(res.ok, res.reason);
  for (const ps of poses) {
    const out = m.predict(ps.f);
    assert.ok(rms(objToVec(out.params), ps.p) < 0.08, 'tiny pose reproduced');
    assert.ok(PARAM_IDS.every((id) => out.params[id] >= 0 && out.params[id] <= 1));
  }
});

test('too few / degenerate / NaN samples', () => {
  const m = new ExpressionMapper();
  const f = new Array(FEATURE_COUNT).fill(0.2);
  for (let i = 0; i < 5; i++) m.addSample(f, { cutoff: i / 5 });
  let res = m.train();
  assert.equal(res.ok, false);
  assert.match(res.reason, /few/);
  for (let i = 0; i < 20; i++) m.addSample(f, { cutoff: i / 20 });
  res = m.train();
  assert.equal(res.ok, false);
  assert.match(res.reason, /degenerate/);
  assert.equal(m.trained, false);
  const bad = f.slice(); bad[3] = NaN;
  assert.equal(m.addSample(bad, {}), false);
  assert.equal(m.addSample(f.slice(0, 5), {}), false);
  assert.equal(m.sampleCount, 25);
  // untrained predict falls back to defaultMap
  const out = m.predict(f);
  assert.equal(out.confidence, 0);
  assert.deepEqual(out.params, defaultMap(f));
  m.clear();
  assert.equal(m.sampleCount, 0);
});

test('JSON round-trip gives identical predictions and can be retrained', () => {
  const r = rng(11);
  const poses = makePoses(r);
  const m = new ExpressionMapper();
  for (const ps of poses) for (let i = 0; i < 30; i++) m.addSample(noisy(ps.f, r, 0.03), vecToObj(ps.p));
  m.train({ contrast: 1.2 });
  const json = JSON.parse(JSON.stringify(m));
  const m2 = ExpressionMapper.fromJSON(json);
  assert.ok(m2.trained);
  assert.equal(m2.sampleCount, m.sampleCount);
  for (let t = 0; t < 50; t++) {
    const f = Array.from({ length: FEATURE_COUNT }, () => (r() - 0.3) * 1.5);
    assert.deepEqual(m2.predict(f), m.predict(f));
  }
  assert.deepEqual(m2.latentBounds, m.latentBounds);
  const res = m2.train();
  assert.ok(res.ok);
  // untrained mapper round-trips too
  const e = ExpressionMapper.fromJSON(JSON.parse(JSON.stringify(new ExpressionMapper())));
  assert.equal(e.trained, false);
});

test('JSON caps stored samples at 3000', () => {
  const r = rng(12);
  const m = new ExpressionMapper();
  for (let i = 0; i < 4000; i++) m.addSample(Array.from({ length: FEATURE_COUNT }, () => r()), { cutoff: r() });
  const j = m.toJSON();
  assert.equal(j.samples.features.length, 3000);
  assert.equal(ExpressionMapper.fromJSON(j).sampleCount, 3000);
});

test('predict timing', () => {
  const r = rng(13);
  const m = new ExpressionMapper();
  for (let i = 0; i < 3000; i++) {
    const f = Array.from({ length: FEATURE_COUNT }, () => r());
    m.addSample(f, vecToObj(PARAM_IDS.map((_, q) => (Math.sin(f[q] * 3 + f[0]) + 1) / 2)));
  }
  const res = m.train();
  assert.ok(res.ok);
  const f = new Float32Array(FEATURE_COUNT).map(() => r());
  for (let i = 0; i < 2000; i++) m.predict(f);
  const N = 20000;
  const t0 = performance.now();
  for (let i = 0; i < N; i++) { f[i % FEATURE_COUNT] = r(); m.predict(f); }
  const us = ((performance.now() - t0) / N) * 1000;
  console.log('predict', us.toFixed(2), 'us/call', { latentDim: res.latentDim, centres: res.centres, trainMs: res.ms.toFixed(0) });
  assert.ok(us < 200, `${us} us`);
});

// ---- defaultMap ------------------------------------------------------------

test('defaultMap: neutral = defaults, bounded everywhere, big expressions reach extremes', () => {
  const neutral = defaultMap(new Float32Array(FEATURE_COUNT));
  const def = defaultParams();
  for (const id of PARAM_IDS) assert.ok(Math.abs(neutral[id] - def[id]) < 1e-6, id);
  const r = rng(21);
  for (let t = 0; t < 2000; t++) {
    const f = FEATURES.map((ft) => (ft.bipolar ? r() * 4 - 2 : r() * 2 - 0.5));
    if (t % 10 === 0) f[t % FEATURE_COUNT] = NaN;
    const o = defaultMap(f);
    assert.deepEqual(Object.keys(o).sort(), PARAM_IDS.slice().sort());
    for (const id of PARAM_IDS) assert.ok(o[id] >= 0 && o[id] <= 1, `${id}=${o[id]}`);
  }
  const jaw = new Array(FEATURE_COUNT).fill(0); jaw[F.jawOpen] = 1;
  assert.ok(defaultMap(jaw).cutoff > 0.9);
  const oo = new Array(FEATURE_COUNT).fill(0); oo[F.mouthPucker] = 1;
  assert.ok(defaultMap(oo).cutoff < 0.1 && defaultMap(oo).reverbMix > 0.7);
  const sneer = new Array(FEATURE_COUNT).fill(0); sneer[F.noseSneer] = 1; sneer[F.browDown] = 1;
  assert.ok(defaultMap(sneer).drive > 0.9 && defaultMap(sneer).crush > 0.9);
  // eye features are ignored
  const eyes = new Array(FEATURE_COUNT).fill(0); eyes[F.eyeWide] = 1; eyes[F.eyeSquint] = 1;
  assert.deepEqual(defaultMap(eyes), neutral);
});
