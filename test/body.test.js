import test from 'node:test';
import assert from 'node:assert/strict';
import { BodyExtractor, rawBody, defaultBodyMap } from '../src/body/body-features.js';
import { BODY_COUNT, BODY_INDEX as BI } from '../src/body/body-feature-names.js';
import { INPUT_COUNT, FACE_COUNT } from '../src/inputs.js';
import { ExpressionMapper } from '../src/learn/mapper.js';
import { defaultParams, PARAM_IDS } from '../src/params.js';

/** Synthetic pose: 33 landmarks, un-mirrored image coords (subject's left = image right). */
function pose({ cx = 0.5, width = 0.3, tilt = 0, shrug = 0, handR = null, handL = null, scale = 1 } = {}) {
  const lm = Array.from({ length: 33 }, () => ({ x: 0.5, y: 2, z: 0, visibility: 0 }));
  const w = width * scale;
  const set = (i, x, y) => { lm[i] = { x, y, z: 0, visibility: 0.95 }; };
  const shY = 0.7;
  set(11, cx + w / 2, shY + tilt - shrug * 0.05); // left shoulder
  set(12, cx - w / 2, shY - tilt - shrug * 0.05); // right shoulder
  set(7, cx + 0.05 * scale, 0.42); // ears stay put when shrugging
  set(8, cx - 0.05 * scale, 0.42);
  if (handR) set(16, handR[0], handR[1]);
  if (handL) set(15, handL[0], handL[1]);
  return { landmarks: lm };
}

function settle(ex, p, t0 = 0, n = 60) {
  let out = null;
  for (let i = 0; i < n; i++) out = ex.process(p, t0 + i * 33);
  return out;
}

test('rawBody needs visible shoulders', () => {
  assert.equal(rawBody(null), null);
  const p = pose();
  p.landmarks[11].visibility = 0.1;
  assert.equal(rawBody(p.landmarks), null);
  assert.ok(rawBody(pose().landmarks));
});

test('resting posture gives zeros, output has BODY_COUNT bounded values', () => {
  const ex = new BodyExtractor();
  const out = settle(ex, pose());
  assert.equal(out.length, BODY_COUNT);
  for (const v of out) assert.ok(Math.abs(v) < 0.02, `expected ~0, got ${v}`);
});

test('each posture moves its own feature with the right sign', () => {
  const ex = new BodyExtractor();
  settle(ex, pose());
  let t = 3000;
  const go = (p) => { const o = settle(ex, p, t, 45); t += 3000; return o; };
  assert.ok(go(pose({ cx: 0.4 }))[BI.bodyLean] > 0.4, 'image-left = subject right = positive sway');
  assert.ok(go(pose({ cx: 0.6 }))[BI.bodyLean] < -0.4);
  assert.ok(go(pose({ scale: 1.3 }))[BI.bodyNear] > 0.5, 'bigger shoulders = leaning in');
  assert.ok(go(pose({ scale: 0.75 }))[BI.bodyNear] < -0.5);
  assert.ok(go(pose({ shrug: 1 }))[BI.shrug] > 0.5);
  assert.ok(Math.abs(go(pose({ tilt: 0.03 }))[BI.bodyTilt]) > 0.3);
  const up = go(pose({ handR: [0.3, 0.2] }));
  assert.ok(up[BI.handRUp] > 0.8 && up[BI.handLUp] === 0);
  const out = go(pose({ handL: [0.95, 0.7] }));
  assert.ok(out[BI.handLOut] > 0.4 && out[BI.handROut] === 0);
  for (const v of out) assert.ok(v >= -1 && v <= 1);
});

test('distance to camera does not change hand height', () => {
  const near = settle(new BodyExtractor(), pose({ handR: [0.3, 0.4] }));
  const far = settle(new BodyExtractor(), pose({ scale: 0.6, handR: [0.3, 0.7 - 0.3 * 0.6] }));
  assert.ok(Math.abs(near[BI.handRUp] - far[BI.handRUp]) < 0.05);
});

test('dropout holds briefly then returns null; state round-trips', () => {
  const ex = new BodyExtractor();
  ex.captureNeutral(500);
  settle(ex, pose({ cx: 0.45 }));
  assert.ok(ex.calibrated);
  assert.ok(ex.process(null, 60 * 33 + 100));
  assert.equal(ex.process(null, 60 * 33 + 900), null);
  const ex2 = new BodyExtractor();
  ex2.setState(JSON.parse(JSON.stringify(ex.getState())));
  assert.ok(ex2.calibrated);
  const o = settle(ex2, pose({ cx: 0.45 }), 10000);
  assert.ok(Math.abs(o[BI.bodyLean]) < 0.02, 'restored baseline is the calibrated posture');
});

test('defaultBodyMap stays in range and raises cutoff with the right hand', () => {
  const b = new Float32Array(BODY_COUNT);
  b[BI.handRUp] = 1;
  const p = defaultBodyMap(defaultParams(), b);
  assert.ok(p.cutoff > defaultParams().cutoff + 0.3);
  for (const id of PARAM_IDS) assert.ok(p[id] >= 0 && p[id] <= 1);
});

test('mapper learns from body features and pads face-only vectors', () => {
  const m = new ExpressionMapper();
  const mk = (hand) => { const f = new Float32Array(INPUT_COUNT); f[FACE_COUNT + BI.handRUp] = hand + (Math.random() - 0.5) * 0.04; f[0] = Math.random() * 0.03; return f; };
  for (let i = 0; i < 40; i++) {
    m.addSample(mk(0), { ...defaultParams(), cutoff: 0.1 });
    m.addSample(mk(1), { ...defaultParams(), cutoff: 0.9 });
  }
  assert.ok(m.addSample(new Float32Array(FACE_COUNT), defaultParams()), 'face-only vector accepted');
  assert.equal(m.addSample(new Float32Array(3), defaultParams()), false);
  assert.ok(m.train().ok);
  assert.ok(m.predict(mk(1)).params.cutoff > 0.75);
  assert.ok(m.predict(mk(0)).params.cutoff < 0.25);
  assert.ok(Number.isFinite(m.predict(new Float32Array(FACE_COUNT)).params.cutoff));
});
