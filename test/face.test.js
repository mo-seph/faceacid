// node --test test/face.test.js
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';

import { FEATURE_COUNT, FEATURE_INDEX as FI, FEATURES } from '../src/face/feature-names.js';
import { FeatureExtractor, rawFeatures, faceGeometry } from '../src/face/features.js';
import { OneEuroFilter, SignCorrelator } from '../src/face/filters.js';
import { poseFromMatrix } from '../src/face/tracker.js';

const DEG = Math.PI / 180;
const FPS = 30;

// ---- synthetic data --------------------------------------------------------

/** Deterministic PRNG + gaussian. */
function rng(seed = 1) {
  let s = seed >>> 0;
  const u = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  return { u, g: () => Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u()) };
}

function frame(t, bs = {}, pose = {}, landmarks = null) {
  return {
    present: true,
    t,
    blendshapes: { ...bs },
    pose: { yaw: 0, pitch: 0, roll: 0, ...pose },
    landmarks,
    width: 640,
    height: 480,
  };
}

/** Symmetric blendshape pair helper. */
const pair = (name, v) => ({ [name + 'Left']: v, [name + 'Right']: v });

/**
 * Minimal plausible landmark set: canonical face (IOD = 1, image y down),
 * optionally rotated, projected orthographically into normalised coords.
 */
function makeLandmarks({ gap = 0.02, width = 0.8, lift = 0, brow = 0, yaw = 0, pitch = 0, roll = 0 } = {}) {
  const pts = {
    33: [-0.65, 0, 0], 133: [-0.35, 0, 0], 263: [0.65, 0, 0], 362: [0.35, 0, 0],
    1: [0, 0.55, -0.35], 2: [0, 0.7, -0.2],
    61: [-width / 2, 1.0 - lift, -0.05], 291: [width / 2, 1.0 - lift, -0.05],
    13: [0, 0.98, -0.1], 14: [0, 0.98 + gap, -0.1],
    105: [-0.5, -0.35 - brow, -0.05], 66: [-0.3, -0.37 - brow, -0.05],
    334: [0.5, -0.35 - brow, -0.05], 296: [0.3, -0.37 - brow, -0.05],
  };
  const [cy, sy, cp, sp, cr, sr] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch), Math.cos(roll), Math.sin(roll)];
  const rot = ([x, y, z]) => {
    [x, y] = [x * cr - y * sr, x * sr + y * cr];
    [y, z] = [y * cp - z * sp, y * sp + z * cp];
    [x, z] = [x * cy + z * sy, -x * sy + z * cy];
    return [x, y, z];
  };
  const aspect = 640 / 480, s = 0.15;
  const out = [];
  for (let i = 0; i < 478; i++) {
    const [x, y, z] = rot(pts[i] || [0, 0.5, 0]);
    out.push({ x: (0.5 * aspect + s * x) / aspect, y: 0.4 + s * y, z: (s * z) / aspect });
  }
  return out;
}

/** Feed frames from gen(tSeconds) for `seconds`; returns [{t, out}]. */
function run(fx, seconds, gen, t0 = 0) {
  const res = [];
  const n = Math.round(seconds * FPS);
  for (let k = 0; k < n; k++) {
    const t = t0 + (k * 1000) / FPS;
    const f = gen(k / FPS, t);
    if (f) f.t = t;
    res.push({ t, out: fx.process(f ?? { present: false, t }) });
  }
  return res;
}
const endT = (r) => r[r.length - 1].t + 1000 / FPS;
const col = (r, i) => r.filter((x) => x.out).map((x) => x.out[i]);
const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
const std = (a) => Math.sqrt(mean(a.map((x) => (x - mean(a)) ** 2)));

// ---- tests -----------------------------------------------------------------

test('rawFeatures merges left/right and works with landmarks: null', () => {
  const r = rawFeatures(frame(0, { ...pair('mouthSmile', 0.4), mouthSmileLeft: 0.6, jawOpen: 0.3, browInnerUp: 0.2, ...pair('browOuterUp', 0.4) }));
  assert.equal(r.length, FEATURE_COUNT);
  assert.ok(Math.abs(r[FI.mouthSmile] - 0.5) < 1e-6);
  assert.ok(Math.abs(r[FI.jawOpen] - 0.3) < 1e-6);
  assert.ok(Math.abs(r[FI.browUp] - 0.3) < 1e-6);
  assert.equal(rawFeatures({ present: false, t: 0 }), null);
  const asym = rawFeatures(frame(0, { browOuterUpRight: 0.5, browOuterUpLeft: 0.1 }));
  assert.ok(asym[FI.browAsym] > 0.3, 'right brow higher -> positive browAsym');
});

test('landmark geometry is normalised and pose-compensated', () => {
  const g0 = faceGeometry(makeLandmarks(), 4 / 3);
  assert.ok(Math.abs(g0.mouthWidth - 0.8) < 1e-3);
  const gRef = faceGeometry(makeLandmarks({ gap: 0.3 }), 4 / 3);
  assert.ok(gRef.lipGap - g0.lipGap > 0.25);
  for (const pose of [{ yaw: 25 * DEG }, { pitch: -20 * DEG }, { roll: 15 * DEG }, { yaw: -20 * DEG, pitch: 15 * DEG, roll: -10 * DEG }]) {
    const g = faceGeometry(makeLandmarks({ gap: 0.3, ...pose }), 4 / 3);
    assert.ok(Math.abs(g.mouthWidth - 0.8) < 0.01, `width under ${JSON.stringify(pose)}: ${g.mouthWidth}`);
    assert.ok(Math.abs(g.lipGap - gRef.lipGap) < 0.01, `gap under ${JSON.stringify(pose)}: ${g.lipGap}`);
    assert.ok(Math.abs(g.browHeight - g0.browHeight) < 0.01);
  }
  // geometry is fused into jawOpen
  const closed = rawFeatures(frame(0, { jawOpen: 0.05 }, {}, makeLandmarks({ gap: 0.0 })));
  const open = rawFeatures(frame(0, { jawOpen: 0.05 }, {}, makeLandmarks({ gap: 0.35 })));
  assert.ok(open[FI.jawOpen] - closed[FI.jawOpen] > 0.3);
});

test('neutral capture subtracts a person-specific resting face', async () => {
  const R = rng(2);
  const rest = { ...pair('mouthSmile', 0.25), ...pair('browDown', 0.3), ...pair('eyeSquint', 0.5), jawOpen: 0.08, mouthPucker: 0.15 };
  const noisy = (b) => Object.fromEntries(Object.entries(b).map(([k, v]) => [k, v + 0.01 * R.g()]));
  const fx = new FeatureExtractor();
  assert.equal(fx.calibrated, false);
  const p = fx.captureNeutral(1000);
  let r = run(fx, 1.5, () => frame(0, noisy(rest), { yaw: 4 * DEG, pitch: -6 * DEG }, makeLandmarks()));
  await p;
  assert.equal(fx.calibrated, true);
  r = run(fx, 1.5, () => frame(0, noisy(rest), { yaw: 4 * DEG, pitch: -6 * DEG }, makeLandmarks()), endT(r));
  const last = r[r.length - 1].out;
  for (let i = 0; i < FEATURE_COUNT; i++) assert.ok(Math.abs(last[i]) < 0.06, `${FEATURES[i].name} at rest = ${last[i]}`);
  r = run(fx, 1, () => frame(0, noisy({ ...rest, ...pair('mouthSmile', 0.7) }), { yaw: 4 * DEG, pitch: -6 * DEG }, makeLandmarks()), endT(r));
  assert.ok(r[r.length - 1].out[FI.mouthSmile] > 0.5);
});

test('uncalibrated: automatic baseline still gives ~0 at rest', () => {
  const rest = { ...pair('mouthSmile', 0.3), ...pair('browDown', 0.35), jawOpen: 0.1 };
  const fx = new FeatureExtractor();
  let r = run(fx, 3, () => frame(0, rest, { pitch: 8 * DEG }));
  const last = r[r.length - 1].out;
  for (let i = 0; i < FEATURE_COUNT; i++) assert.ok(Math.abs(last[i]) < 0.06, `${FEATURES[i].name} = ${last[i]}`);
  r = run(fx, 1, () => frame(0, { ...rest, jawOpen: 0.6 }, { pitch: 8 * DEG }), endT(r));
  assert.ok(r[r.length - 1].out[FI.jawOpen] > 0.7);
});

function smilePerson(maxDelta) {
  const base = 0.05;
  return (s) => {
    const cyc = s % 4.1; // 2 s rest, 0.3 ramp, 1.5 hold, 0.3 down
    let a = 0;
    if (cyc < 2) a = 0;
    else if (cyc < 2.3) a = (cyc - 2) / 0.3;
    else if (cyc < 3.8) a = 1;
    else a = 1 - (cyc - 3.8) / 0.3;
    return frame(0, pair('mouthSmile', base + a * maxDelta));
  };
}

test('range adaptation: weak and strong smilers both reach ~1 at their own max', async () => {
  for (const maxDelta of [0.2, 0.9]) {
    const fx = new FeatureExtractor();
    const gen = smilePerson(maxDelta);
    const p = fx.captureNeutral(1000);
    let r = run(fx, 1.5, () => frame(0, pair('mouthSmile', 0.05)));
    await p;
    const first = run(fx, 4.1, gen, endT(r));
    const firstPeak = Math.max(...col(first, FI.mouthSmile));
    r = run(fx, 4.1 * 12, gen, endT(first));
    const last = run(fx, 4.1, gen, endT(r));
    const holds = last.filter((x) => { const c = (x.t / 1000 - endT(r) / 1000) % 4.1; return c > 2.8 && c < 3.7; }).map((x) => x.out[FI.mouthSmile]);
    const m = mean(holds);
    assert.ok(m >= 0.85 && m <= 1, `maxDelta ${maxDelta}: hold output ${m.toFixed(3)} (first peak ${firstPeak.toFixed(3)})`);
    if (maxDelta < 0.5) assert.ok(firstPeak < 0.75, `weak smiler should start below 1 (prior range), got ${firstPeak}`);
    // rest still maps to ~0
    const rests = last.filter((x) => { const c = (x.t / 1000 - endT(r) / 1000) % 4.1; return c > 1 && c < 1.9; }).map((x) => x.out[FI.mouthSmile]);
    assert.ok(mean(rests) < 0.05);
  }
});

test('ranges never collapse to noise', () => {
  const R = rng(3);
  const fx = new FeatureExtractor();
  const r = run(fx, 120, () => frame(0, { jawOpen: 0.05 + 0.01 * R.g(), cheekPuff: Math.abs(0.01 * R.g()) }));
  const outs = col(r.slice(-300), FI.jawOpen);
  assert.ok(Math.max(...outs) < 0.1, 'noise at rest stays near 0 after a long time');
  assert.ok(fx.debug.ranges[FI.jawOpen] >= 0.15);
});

test('outputs are bounded and finite for garbage input', () => {
  const R = rng(4);
  const fx = new FeatureExtractor();
  const names = ['jawOpen', 'mouthSmileLeft', 'mouthSmileRight', 'browInnerUp', 'eyeWideLeft', 'cheekPuff', 'mouthLeft', 'mouthRight', 'browOuterUpLeft'];
  const r = run(fx, 20, () => {
    const bs = {};
    for (const n of names) bs[n] = R.u() < 0.02 ? NaN : R.u() * 3 - 1;
    const lms = R.u() < 0.5 ? makeLandmarks({ gap: R.u(), width: R.u() * 2, yaw: (R.u() - 0.5) * 2, pitch: (R.u() - 0.5) * 2 }) : null;
    return frame(0, bs, { yaw: (R.u() - 0.5) * 7, pitch: R.u() < 0.02 ? NaN : (R.u() - 0.5) * 7, roll: (R.u() - 0.5) * 7 }, lms);
  });
  for (const { out } of r) {
    assert.ok(out);
    for (let i = 0; i < FEATURE_COUNT; i++) {
      const lo = FEATURES[i].bipolar ? -1 : 0;
      assert.ok(Number.isFinite(out[i]) && out[i] >= lo && out[i] <= 1, `${FEATURES[i].name} = ${out[i]}`);
    }
  }
});

test('smoothing reduces jitter but follows fast moves', () => {
  const R = rng(5);
  const noise = Array.from({ length: 400 }, () => 0.03 * R.g());
  const gen = (s) => {
    const k = Math.round(s * FPS);
    return frame(0, { jawOpen: (s < 2 ? 0.05 : 0.4) + noise[k % 400] });
  };
  const outs = {};
  for (const smoothing of [true, false]) {
    const fx = new FeatureExtractor({ smoothing });
    const p = fx.captureNeutral(500);
    const r0 = run(fx, 0.6, () => frame(0, { jawOpen: 0.05 }));
    outs[smoothing] = run(fx, 8, gen, endT(r0));
  }
  const tail = (r) => col(r.slice(-120), FI.jawOpen);
  const sOn = std(tail(outs[true]));
  const sOff = std(tail(outs[false]));
  assert.ok(sOn < 0.5 * sOff, `jitter smoothed ${sOn.toFixed(4)} vs raw ${sOff.toFixed(4)}`);
  // step response: within 200 ms of the step the smoothed output covers most of the move
  const after = outs[true].filter((x) => x.t >= 600 + 2000 + 200 && x.t < 600 + 2000 + 240)[0].out[FI.jawOpen];
  const settled = mean(tail(outs[true]));
  assert.ok(after > 0.75 * settled, `step response ${after.toFixed(3)} vs settled ${settled.toFixed(3)}`);
});

test('glasses: eye features are heavily damped and nothing else depends on them', () => {
  const R = rng(6);
  const base = { jawOpen: 0.3, ...pair('mouthSmile', 0.3), browInnerUp: 0.2 };
  const runWith = (eyeNoise) => {
    const fx = new FeatureExtractor();
    const RR = rng(7);
    return run(fx, 6, (s) => {
      const bs = { ...base };
      if (s > 1) bs.jawOpen = 0.3 + 0.2 * Math.sin(s * 3);
      if (eyeNoise) {
        const blink = RR.u() < 0.05 ? 1 : 0;
        Object.assign(bs, pair('eyeWide', Math.max(0, 0.05 + 0.06 * R.g())), pair('eyeSquint', blink ? 0.9 : 0.3 + 0.06 * R.g()), pair('eyeBlink', blink));
      }
      return frame(0, bs);
    });
  };
  const clean = runWith(false);
  const dirty = runWith(true);
  for (let k = 0; k < clean.length; k++) {
    for (let i = 0; i < FEATURE_COUNT; i++) {
      if (i === FI.eyeWide || i === FI.eyeSquint) continue;
      assert.ok(Math.abs(clean[k].out[i] - dirty[k].out[i]) < 1e-6, `${FEATURES[i].name} depends on eye blendshapes`);
    }
  }
  const tail = dirty.slice(-90);
  assert.ok(Math.max(...col(tail, FI.eyeSquint)) < 0.2, 'blinks/reflection noise do not show up as squint');
  assert.ok(Math.max(...col(tail, FI.eyeWide)) < 0.2, 'reflection noise does not show up as eyeWide');
});

test('dropouts: hold last output < 400 ms, then null', () => {
  const fx = new FeatureExtractor();
  const r = run(fx, 2, () => frame(0, { jawOpen: 0.6 }));
  const last = r[r.length - 1].out;
  const t = r[r.length - 1].t;
  const held = fx.process({ present: false, t: t + 200 });
  assert.deepEqual(Array.from(held), Array.from(last));
  assert.equal(fx.process({ present: false, t: t + 500 }), null);
  assert.equal(fx.process(null), null);
  const back = fx.process(frame(t + 600, { jawOpen: 0.6 }));
  assert.ok(back && back.length === FEATURE_COUNT);
});

test('head pose: resting pose is the baseline; ±25° yaw/pitch, ±20° roll map to ±1', async () => {
  const fx = new FeatureExtractor();
  const restPose = { yaw: 6 * DEG, pitch: -8 * DEG, roll: 3 * DEG };
  const p = fx.captureNeutral(1000);
  let r = run(fx, 1.2, () => frame(0, {}, restPose));
  await p;
  r = run(fx, 1.5, () => frame(0, {}, { yaw: 31 * DEG, pitch: -20.5 * DEG, roll: 23 * DEG }), endT(r));
  const o = r[r.length - 1].out;
  assert.ok(Math.abs(o[FI.headYaw] - 1) < 0.03, `yaw ${o[FI.headYaw]}`);
  assert.ok(Math.abs(o[FI.headPitch] + 0.5) < 0.04, `pitch ${o[FI.headPitch]}`);
  assert.ok(Math.abs(o[FI.headRoll] - 1) < 0.03, `roll ${o[FI.headRoll]}`);
  r = run(fx, 1.5, () => frame(0, {}, { yaw: -60 * DEG }), endT(r));
  assert.equal(r[r.length - 1].out[FI.headYaw], -1);
});

test('state round-trips through JSON', async () => {
  const fx = new FeatureExtractor();
  const p = fx.captureNeutral(800);
  let r = run(fx, 1, () => frame(0, { ...pair('mouthSmile', 0.2), jawOpen: 0.05 }, { yaw: 0.1 }));
  await p;
  r = run(fx, 30, smilePerson(0.3), endT(r));
  const s = JSON.parse(JSON.stringify(fx.getState()));
  const fx2 = new FeatureExtractor();
  fx2.setState(s);
  assert.equal(fx2.calibrated, true);
  assert.deepEqual(fx2.getState(), s);
  const gen = (t) => frame(0, { ...pair('mouthSmile', 0.2 + 0.25 * Math.abs(Math.sin(t))), jawOpen: 0.05 }, { yaw: 0.1 + 0.2 * Math.sin(t) });
  const fx3 = new FeatureExtractor();
  fx3.setState(s);
  const o2 = run(fx2, 3, gen, 1e6);
  const o3 = run(fx3, 3, gen, 1e6);
  assert.deepEqual(o2.map((x) => Array.from(x.out)), o3.map((x) => Array.from(x.out)));
  // a fresh extractor with the restored state differs from an uncalibrated one
  const o4 = run(new FeatureExtractor(), 3, gen, 1e6);
  assert.notDeepEqual(o2.map((x) => Array.from(x.out)), o4.map((x) => Array.from(x.out)));
  fx2.resetCalibration();
  assert.equal(fx2.calibrated, false);
  fx2.setState({ junk: true }); // tolerated
});

function gestureRun(gen, seconds) {
  const fx = new FeatureExtractor();
  const got = [];
  fx.on('gesture', (e) => got.push(e.type));
  run(fx, seconds, gen);
  return got;
}
const ramp = (s, a, b) => Math.min(1, Math.max(0, (s - a) / (b - a)));

test('gesture: browFlash fires once on a fast flash, not on a slow raise', () => {
  const brow = (v) => ({ browInnerUp: v, ...pair('browOuterUp', v) });
  const fast = gestureRun((s) => {
    let v = 0.05;
    if (s >= 2 && s < 2.1) v = 0.05 + 0.75 * ramp(s, 2, 2.1);
    else if (s >= 2.1 && s < 2.25) v = 0.8;
    else if (s >= 2.25 && s < 2.4) v = 0.8 - 0.75 * ramp(s, 2.25, 2.4);
    return frame(0, brow(v));
  }, 4.5);
  assert.deepEqual(fast, ['browFlash']);
  const slow = gestureRun((s) => {
    let v = 0.05;
    if (s >= 2 && s < 4) v = 0.05 + 0.75 * ramp(s, 2, 4);
    else if (s >= 4 && s < 6) v = 0.8;
    else if (s >= 6 && s < 8) v = 0.8 - 0.75 * ramp(s, 6, 8);
    return frame(0, brow(v));
  }, 10);
  assert.deepEqual(slow, []);
  const held = gestureRun((s) => frame(0, brow(s >= 2 ? 0.8 : 0.05)), 5); // fast raise, held
  assert.deepEqual(held, []);
});

test('gesture: mouthPop on a fast open from closed, not on a slow open or talking-like motion', () => {
  const pop = gestureRun((s) => frame(0, { jawOpen: s < 2 ? 0.03 : 0.03 + 0.67 * ramp(s, 2, 2.08) }), 3.5);
  assert.deepEqual(pop, ['mouthPop']);
  const slow = gestureRun((s) => frame(0, { jawOpen: 0.03 + 0.67 * ramp(s, 2, 3.5) }), 4.5);
  assert.deepEqual(slow, []);
  // ordinary talking: jaw 0.05..0.3 at ~4 Hz with brief closures
  const talk = gestureRun((s) => frame(0, { jawOpen: s < 2 ? 0.03 : 0.175 - 0.125 * Math.cos(2 * Math.PI * 4 * (s - 2)) }), 5);
  assert.deepEqual(talk, []);
});

test('gesture: headShake and nod from fast oscillations, not from ordinary turns', () => {
  const shake = gestureRun((s) => frame(0, {}, { yaw: s >= 2 && s < 3.2 ? 12 * DEG * Math.sin(2 * Math.PI * 2.5 * (s - 2)) : 0 }), 5);
  assert.deepEqual(shake, ['headShake']);
  const nod = gestureRun((s) => frame(0, {}, { pitch: s >= 2 && s < 2.8 ? -10 * DEG * Math.sin(2 * Math.PI * 2.5 * (s - 2)) : 0 }), 4);
  assert.deepEqual(nod, ['nod']);
  const turn = gestureRun((s) => frame(0, {}, { yaw: 30 * DEG * Math.sin(Math.PI * ramp(s, 2, 3.5)), pitch: 8 * DEG * Math.sin(Math.PI * ramp(s, 4, 5)) }), 6);
  assert.deepEqual(turn, []);
});

test('OneEuroFilter and SignCorrelator basics', () => {
  const f = new OneEuroFilter({ minCutoff: 1, beta: 0 });
  assert.equal(f.filter(1, 0), 1);
  const y = f.filter(0, 33);
  assert.ok(y > 0 && y < 1);
  const sc = new SignCorrelator({ evidence: 0.5 });
  for (let k = 0; k < 300; k++) sc.update(-Math.sin(k / 10), Math.sin(k / 10), 1 / 30);
  assert.equal(sc.sign, -1);
  assert.equal(sc.locked, true);
});

/** Column-major 4x4 for R = Ry(a) Rx(b) Rz(c), translation (0,0,-50). */
function matrix(a, b, c, rowMajor = false) {
  const Ry = [[Math.cos(a), 0, Math.sin(a)], [0, 1, 0], [-Math.sin(a), 0, Math.cos(a)]];
  const Rx = [[1, 0, 0], [0, Math.cos(b), -Math.sin(b)], [0, Math.sin(b), Math.cos(b)]];
  const Rz = [[Math.cos(c), -Math.sin(c), 0], [Math.sin(c), Math.cos(c), 0], [0, 0, 1]];
  const mul = (A, B) => A.map((row, i) => B[0].map((_, j) => row.reduce((s, _, k) => s + A[i][k] * B[k][j], 0)));
  const R = mul(mul(Ry, Rx), Rz);
  const M = [[...R[0], 0], [...R[1], 0], [...R[2], -50], [0, 0, 0, 1]];
  const d = [];
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) d.push(rowMajor ? M[i][j] : M[j][i]);
  return d;
}

test('poseFromMatrix: decomposition and sign conventions', () => {
  for (const rowMajor of [false, true]) {
    const p = poseFromMatrix(matrix(0.3, -0.2, 0.1, rowMajor));
    // nose toward image-right (+x) = subject turned to their LEFT = negative yaw
    assert.ok(Math.abs(p.yaw + 0.3) < 1e-6, `yaw ${p.yaw}`);
    // Rx(-0.2) tips the forward vector up (+y) = chin up = positive pitch
    assert.ok(Math.abs(p.pitch - 0.2) < 1e-6, `pitch ${p.pitch}`);
    assert.ok(Math.abs(p.roll - 0.1) < 1e-6, `roll ${p.roll}`);
  }
  assert.equal(poseFromMatrix(null), null);
});

test('vendored MediaPipe bundle exports FaceLandmarker and FilesetResolver', async () => {
  const url = new URL('../vendor/mediapipe/vision_bundle.mjs', import.meta.url);
  if (!fs.existsSync(url)) {
    console.warn('vendor/ missing — run npm run fetch-vendor');
    return;
  }
  const m = await import(url.href);
  assert.equal(typeof m.FaceLandmarker?.createFromOptions, 'function');
  assert.equal(typeof m.FilesetResolver?.forVisionTasks, 'function');
  assert.equal(typeof m.FaceLandmarker.prototype.detectForVideo, 'function');
  for (const f of ['wasm/vision_wasm_internal.js', 'wasm/vision_wasm_internal.wasm', 'wasm/vision_wasm_nosimd_internal.js', 'wasm/vision_wasm_nosimd_internal.wasm']) {
    assert.ok(fs.statSync(new URL(`../vendor/mediapipe/${f}`, import.meta.url)).size > 100_000, f);
  }
  assert.ok(fs.statSync(new URL('../vendor/models/face_landmarker.task', import.meta.url)).size > 1_000_000);
});
