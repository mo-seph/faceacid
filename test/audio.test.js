// Offline tests for the audio DSP core: node --test test/audio.test.js
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { AcidDSP, EV_BAR, EV_STEP, DEFAULT_PATTERN } from '../src/audio/dsp.js';
import { AUDIO_PARAM_IDS, defaultParams, toValue } from '../src/params.js';

const FS = 48000;
const BLOCK = 128;

/** deterministic PRNG */
function mulberry(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** busy pattern: slides, accents, rests, octave jumps */
const BUSY = {
  length: 16,
  steps: [
    [36, 1, 1, 0], [48, 1, 0, 1], [36, 1, 0, 0], [0, 0, 0, 0],
    [39, 1, 1, 1], [51, 1, 1, 0], [36, 1, 0, 1], [24, 1, 0, 1],
    [60, 1, 1, 0], [36, 0, 0, 0], [43, 1, 0, 0], [46, 1, 1, 1],
    [34, 1, 1, 1], [36, 1, 0, 0], [0, 0, 0, 0], [72, 1, 1, 1],
  ].map(([note, g, a, s]) => ({ note: note || 36, gate: !!g, accent: !!a, slide: !!s })),
};
const BUSY_DRUMS = {
  length: 16,
  kick: [1, 0, 0, 0, 1, 0, 0, 0.5, 1, 0, 0, 0, 1, 0, 1, 0],
  clap: [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0.6],
  closedHat: Array.from({ length: 16 }, (_, i) => (i % 2 ? 0.4 : 0.8)),
  openHat: [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1],
};

/**
 * Render offline. Returns L/R plus all events with absolute frame numbers.
 * @param {object} o
 */
function render({ params = {}, secs = 3, pattern = null, drums = null, tempo = 126, swing = 0, snap = true, onBlock = null } = {}) {
  const d = new AcidDSP(FS);
  d.setParams({ ...defaultParams(), ...params });
  if (pattern) d.setPattern(pattern);
  if (drums) d.setDrumPattern(drums);
  d.setTempo(tempo);
  d.setSwing(swing);
  if (snap) d.snapParams();
  d.start();
  const n = Math.floor(secs * FS);
  const L = new Float32Array(n), R = new Float32Array(n);
  const events = [];
  for (let i = 0; i < n; i += BLOCK) {
    const m = Math.min(BLOCK, n - i);
    if (onBlock) onBlock(d, i);
    const c = d.process(L.subarray(i, i + m), R.subarray(i, i + m), m);
    for (let e = 0; e < c; e++) {
      events.push({
        kind: d.evKind[e], frame: i + d.evFrame[e], step: d.evStep[e], bar: d.evBar[e],
        note: d.evNote[e], gate: !!d.evGate[e], accent: !!d.evAccent[e], slide: !!d.evSlide[e],
      });
    }
  }
  return { L, R, events, dsp: d };
}

function stats(x, skip = 0.25) {
  let s = 0, p = 0, n = 0, finite = true;
  for (let i = Math.floor(skip * FS); i < x.length; i++) {
    const v = x[i];
    if (!Number.isFinite(v)) finite = false;
    s += v * v; n++;
    const a = Math.abs(v); if (a > p) p = a;
  }
  return { rms: Math.sqrt(s / Math.max(1, n)), peak: p, finite };
}

function assertSane(L, R, label) {
  for (let i = 0; i < L.length; i++) {
    if (!Number.isFinite(L[i]) || !Number.isFinite(R[i])) assert.fail(`${label}: non-finite sample at ${i}`);
    if (Math.abs(L[i]) > 1 || Math.abs(R[i]) > 1) assert.fail(`${label}: |x|>1 at ${i}: ${L[i]}, ${R[i]}`);
  }
}

// --- radix-2 FFT magnitude spectrum averaged over frames
function spectrum(x, N = 4096, skip = 0.5) {
  const mag = new Float64Array(N / 2);
  const re = new Float64Array(N), im = new Float64Array(N);
  for (let off = Math.floor(skip * FS); off + N <= x.length; off += N) {
    for (let i = 0; i < N; i++) { re[i] = x[off + i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N)); im[i] = 0; }
    for (let i = 1, j = 0; i < N; i++) {
      let b = N >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b;
      if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (let len = 2; len <= N; len <<= 1) {
      const ang = (-2 * Math.PI) / len, h = len >> 1;
      for (let i = 0; i < N; i += len) for (let k = 0; k < h; k++) {
        const c = Math.cos(ang * k), s = Math.sin(ang * k);
        const a = i + k, b = a + h;
        const xr = re[b] * c - im[b] * s, xi = re[b] * s + im[b] * c;
        re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
      }
    }
    for (let k = 0; k < N / 2; k++) mag[k] += Math.hypot(re[k], im[k]);
  }
  return mag;
}
function centroid(x) {
  const m = spectrum(x);
  let a = 0, b = 0;
  for (let k = 1; k < m.length; k++) { a += k * m[k]; b += m[k]; }
  return ((a / b) * FS) / 4096;
}

const DRY = { drumLevel: 0, delayMix: 0, reverbMix: 0 };

// ---------------------------------------------------------------------------

test('default params: finite, bounded, sensible loudness', () => {
  const { L, R } = render({ secs: 6 });
  assertSane(L, R, 'default');
  const s = stats(L);
  assert.ok(s.rms > 0.15 && s.rms < 0.45, `default rms ${s.rms}`);
  assert.ok(s.peak > 0.4 && s.peak <= 0.99, `default peak ${s.peak}`);
});

test('start() before any pattern plays the built-in pattern (never silent)', () => {
  const d = new AcidDSP(FS);
  d.setParams({ drumLevel: 0 });
  d.snapParams();
  d.start();
  const L = new Float32Array(FS), R = new Float32Array(FS);
  for (let i = 0; i < FS; i += BLOCK) d.process(L.subarray(i, i + BLOCK), R.subarray(i, i + BLOCK), Math.min(BLOCK, FS - i));
  assert.ok(stats(L, 0.05).rms > 0.05);
  assert.equal(d.pat.length, DEFAULT_PATTERN.length);
});

test('random and extreme parameter settings with busy pattern stay sane and audible', () => {
  const rnd = mulberry(1234);
  const sets = [];
  const all = (v) => Object.fromEntries(AUDIO_PARAM_IDS.map((id) => [id, v]));
  sets.push(all(0), all(1), { ...all(1), drumLevel: 0 }, { ...all(0), drumLevel: 0 });
  sets.push({ resonance: 1, cutoff: 0, envMod: 0, drive: 1, drumLevel: 0 });
  sets.push({ resonance: 1, cutoff: 1, envMod: 1, accent: 1, drive: 1, crush: 1, delayMix: 1, delayFb: 1, reverbMix: 1 });
  sets.push({ resonance: 1, cutoff: 0.5, envMod: 1, decay: 1, accent: 1, wave: 1 });
  sets.push({ crush: 1, cutoff: 0, envMod: 0, resonance: 0, drumLevel: 0 });
  for (let i = 0; i < 24; i++) {
    const p = {};
    for (const id of AUDIO_PARAM_IDS) { const r = rnd(); p[id] = r < 0.2 ? 0 : r > 0.8 ? 1 : rnd(); }
    sets.push(p);
  }
  for (const [i, p] of sets.entries()) {
    const { L, R } = render({ params: p, secs: 2.5, pattern: BUSY, drums: BUSY_DRUMS, tempo: 60 + rnd() * 140, swing: rnd() });
    assertSane(L, R, `set ${i}`);
    const s = stats(L, 0.3);
    assert.ok(s.rms > 0.03, `set ${i} too quiet: rms ${s.rms} ${JSON.stringify(p)}`);
    assert.ok(s.rms < 0.6, `set ${i} too loud: rms ${s.rms}`);
  }
});

test('wild per-block parameter modulation (face jitter) stays sane', () => {
  const rnd = mulberry(99);
  const { L, R } = render({
    secs: 5, pattern: BUSY, drums: BUSY_DRUMS, snap: false,
    onBlock: (d, i) => {
      if ((i / BLOCK) % 6 === 0) for (const id of AUDIO_PARAM_IDS) d.setParam(id, rnd() < 0.5 ? 0 : 1);
      if ((i / BLOCK) % 97 === 0) d.setTempo(60 + rnd() * 140);
    },
  });
  assertSane(L, R, 'wild');
  assert.ok(stats(L).rms > 0.03);
});

test('garbage input is ignored and never produces NaN', () => {
  const d = new AcidDSP(FS);
  d.setParam('cutoff', NaN); d.setParam('resonance', Infinity); d.setParam('nope', 1);
  d.setParams({ drive: 'abc', crush: undefined });
  d.setTempo(NaN); d.setSwing(-5);
  d.setPattern({ length: 999, steps: [{ note: NaN, gate: 1 }, null, {}] });
  d.setDrumPattern({ length: -3, kick: 'x', clap: [NaN, 2, -1] });
  d.handleMessage(null); d.handleMessage({ type: 'zzz' });
  d.start();
  const L = new Float32Array(FS), R = new Float32Array(FS);
  for (let i = 0; i < FS; i += BLOCK) d.process(L.subarray(i, i + BLOCK), R.subarray(i, i + BLOCK), BLOCK);
  assertSane(L, R, 'garbage');
});

test('step/bar events arrive in order with the right count for the tempo', () => {
  for (const tempo of [120, 126, 174]) {
    const secs = 8;
    const { events } = render({ secs, tempo, params: DRY });
    const dur = (FS * 60) / (tempo * 4);
    const N = Math.floor(secs * FS);
    let expected = 0;
    while (Math.ceil(expected * dur - 1e-6) < N) expected++;
    const steps = events.filter((e) => e.kind === EV_STEP);
    const bars = events.filter((e) => e.kind === EV_BAR);
    assert.equal(steps.length, expected, `tempo ${tempo} step count`);
    assert.equal(bars.length, Math.ceil(expected / 16), `tempo ${tempo} bar count`);
    let lastFrame = -1;
    steps.forEach((e, k) => {
      assert.equal(e.step, k % 16);
      assert.equal(e.bar, Math.floor(k / 16));
      assert.ok(e.frame > lastFrame);
      assert.ok(Math.abs(e.frame - k * dur) <= 1, `step ${k} timing ${e.frame} vs ${k * dur}`);
      lastFrame = e.frame;
    });
    // each bar event directly precedes the step-0 event of that bar
    events.forEach((e, k) => {
      if (e.kind === EV_BAR) {
        const nxt = events[k + 1];
        assert.ok(nxt && nxt.kind === EV_STEP && nxt.step === 0 && nxt.bar === e.bar && nxt.frame === e.frame);
      }
    });
    assert.deepEqual(bars.map((b) => b.bar), bars.map((_, i) => i));
  }
});

test('swing lengthens even steps and shortens odd ones', () => {
  const { events } = render({ secs: 3, tempo: 120, swing: 1, params: DRY });
  const steps = events.filter((e) => e.kind === EV_STEP);
  const d0 = steps[1].frame - steps[0].frame, d1 = steps[2].frame - steps[1].frame;
  assert.ok(d0 > d1 * 1.5, `swing ${d0} ${d1}`);
  assert.ok(Math.abs(steps[2].frame - 2 * 6000) <= 1); // pairs stay on the grid
});

test('queued pattern swap happens exactly at the next bar boundary', () => {
  const B = { length: 16, steps: Array.from({ length: 16 }, () => ({ note: 60, gate: true, accent: false, slide: false })) };
  let queuedAt = -1;
  const { events } = render({
    secs: 5, tempo: 126, params: DRY,
    onBlock: (d, i) => { if (queuedAt < 0 && d.stepInBar === 5 && d.globalStep >= 0) { d.setPattern(B); queuedAt = d.globalStep; } },
  });
  const steps = events.filter((e) => e.kind === EV_STEP);
  assert.ok(queuedAt >= 5 && queuedAt < 16);
  for (const e of steps) {
    if (e.bar === 0) assert.equal(e.note, DEFAULT_PATTERN.steps[e.step].note, `bar0 step ${e.step}`);
    else assert.equal(e.note, 60, `bar ${e.bar} step ${e.step}`);
  }
  // when stopped, setPattern applies immediately
  const d = new AcidDSP(FS);
  d.setPattern(B);
  assert.equal(d.pat.note[0], 60);
  assert.equal(d.patPending, false);
});

test('drum pattern swap is also queued to the bar boundary', () => {
  const d = new AcidDSP(FS);
  d.start();
  const L = new Float32Array(BLOCK), R = new Float32Array(BLOCK);
  d.process(L, R, BLOCK);
  d.setDrumPattern({ length: 16, kick: new Array(16).fill(0), clap: [], closedHat: [], openHat: [] });
  assert.equal(d.drm.kick[0], 1);
  assert.equal(d.drmPending, true);
  for (let i = 0; i < 2000 && d.drmPending; i++) d.process(L, R, BLOCK);
  assert.equal(d.drmPending, false);
  assert.equal(d.drm.kick[0], 0);
  assert.equal(d.stepInBar, 0);
});

test('slide holds the gate and does not retrigger envelopes', () => {
  const mk = (slideFn) => ({
    length: 16,
    steps: Array.from({ length: 16 }, (_, i) => ({ note: i % 2 ? 48 : 36, gate: true, accent: false, slide: slideFn(i) })),
  });
  const secs = 2 * 16 * (60 / 126 / 4) - 0.01; // just under two bars
  const legato = render({ secs, pattern: mk((i) => i !== 15), params: DRY });
  assert.equal(legato.dsp.triggerCount, 2, 'only step 0 of each bar triggers');
  const plain = render({ secs, pattern: mk(() => false), params: DRY });
  assert.equal(plain.dsp.triggerCount, 32);
  // slide into a rest: the slid-from note triggers, the rest step does not
  const rest = { length: 16, steps: Array.from({ length: 16 }, (_, i) => ({ note: 36, gate: i % 2 === 0, accent: false, slide: true })) };
  assert.equal(render({ secs, pattern: rest, params: DRY }).dsp.triggerCount, 16);
  // amplitude does not drop to zero at slid step boundaries (gate held)
  const { L } = legato;
  const dur = (FS * 60) / (126 * 4);
  for (let k = 2; k < 14; k++) {
    const f = Math.round(k * dur);
    let e = 0; for (let i = f - 200; i < f + 200; i++) e += L[i] * L[i];
    assert.ok(Math.sqrt(e / 400) > 0.02, `gap at slid step ${k}`);
  }
  // pitch glides (is between notes shortly after a slid step starts)
  const d = new AcidDSP(FS);
  d.setPattern(mk((i) => i !== 15)); d.setParams(DRY); d.snapParams(); d.start();
  const bl = new Float32Array(BLOCK), br = new Float32Array(BLOCK);
  let mid = false;
  for (let i = 0; i < 200; i++) {
    d.process(bl, br, BLOCK);
    if (d.globalStep === 1 && d.stepElapsed > 300 && d.stepElapsed < 1500 && d.pitch > 37 && d.pitch < 47) mid = true;
  }
  assert.ok(mid, 'pitch should be mid-glide shortly after a slide starts');
});

test('stop: no more events, voice and FX tails decay to silence', () => {
  const d = new AcidDSP(FS);
  d.start();
  const L = new Float32Array(BLOCK), R = new Float32Array(BLOCK);
  for (let i = 0; i < 400; i++) d.process(L, R, BLOCK);
  d.stop();
  let events = 0, lastRms = 1;
  for (let i = 0; i < (FS * 8) / BLOCK; i++) {
    events += d.process(L, R, BLOCK);
    let e = 0; for (let j = 0; j < BLOCK; j++) e += L[j] * L[j];
    lastRms = Math.sqrt(e / BLOCK);
  }
  assert.equal(events, 0);
  assert.ok(lastRms < 1e-3, `tail rms ${lastRms}`);
});

// ---------------- parameter response checks ----------------

const HOLD = { length: 16, steps: Array.from({ length: 16 }, () => ({ note: 36, gate: true, accent: false, slide: true })) };

test('spectral centroid rises with cutoff', () => {
  let prev = 0;
  for (const c of [0, 0.25, 0.5, 0.75, 1]) {
    const { L } = render({ params: { ...DRY, drive: 0, envMod: 0, resonance: 0.2, cutoff: c }, secs: 2 });
    const cen = centroid(L);
    assert.ok(cen > prev * 1.2, `cutoff ${c}: centroid ${cen} vs ${prev}`);
    prev = cen;
  }
});

test('resonance produces a peak at the cutoff frequency', () => {
  const fc = toValue('cutoff', 0.5); // 600 Hz
  const peakRatio = (r) => {
    const { L } = render({ params: { ...DRY, drive: 0, envMod: 0, cutoff: 0.5, resonance: r }, secs: 2, pattern: HOLD });
    const m = spectrum(L);
    const bin = (f) => Math.round((f * 4096) / FS);
    let near = 0; for (let k = bin(fc * 0.85); k <= bin(fc * 1.15); k++) near = Math.max(near, m[k]);
    let low = 0; for (let k = bin(50); k <= bin(80); k++) low = Math.max(low, m[k]); // fundamental (65 Hz)
    return near / low;
  };
  const r0 = peakRatio(0), r9 = peakRatio(0.9);
  assert.ok(r9 > r0 * 4, `resonant peak ratio ${r9} vs ${r0}`);
});

test('envMod and decay make the filter sweep brighter / longer', () => {
  const c = (p) => centroid(render({ params: { ...DRY, drive: 0, ...p }, secs: 2.5, pattern: BUSY }).L);
  assert.ok(c({ envMod: 1 }) > c({ envMod: 0 }) * 1.5);
  assert.ok(c({ decay: 1 }) > c({ decay: 0 }) * 1.3);
  assert.ok(c({ accent: 1 }) > c({ accent: 0 }) * 1.1);
});

test('drive and crush add harmonics while level stays compensated', () => {
  const r = (p) => render({ params: { ...DRY, ...p }, secs: 2.5, pattern: BUSY }).L;
  const clean = r({ drive: 0 }), hot = r({ drive: 1 }), crushed = r({ drive: 0, crush: 1 });
  assert.ok(centroid(hot) > centroid(clean) * 1.5);
  assert.ok(centroid(crushed) > centroid(clean) * 1.5);
  const db = (x) => 20 * Math.log10(stats(x).rms);
  assert.ok(Math.abs(db(hot) - db(clean)) < 4, `drive level ${db(hot)} vs ${db(clean)}`);
  assert.ok(Math.abs(db(crushed) - db(clean)) < 4, `crush level ${db(crushed)} vs ${db(clean)}`);
  for (const res of [0, 1]) {
    const lo = db(r({ resonance: res, cutoff: 0.35 }));
    assert.ok(lo > -24 && lo < -8, `resonance ${res} level ${lo}`);
  }
});

test('delay, reverb and drums respond', () => {
  const side = (p) => {
    const { L, R } = render({ params: { drumLevel: 0, ...p }, secs: 3 });
    let e = 0; for (let i = FS; i < L.length; i++) e += (L[i] - R[i]) ** 2;
    return Math.sqrt(e / (L.length - FS));
  };
  assert.ok(side({ delayMix: 0, reverbMix: 0 }) < 1e-6, 'dry acid is mono');
  assert.ok(side({ delayMix: 0.6, reverbMix: 0 }) > 0.01, 'ping-pong delay is stereo');
  assert.ok(side({ delayMix: 0, reverbMix: 0.6 }) > 0.01, 'reverb is stereo');
  const lv = (dl) => stats(render({ params: { drumLevel: dl, delayMix: 0, reverbMix: 0 }, secs: 3 }).L).rms;
  assert.ok(lv(1) > lv(0) * 1.4, 'drums add level');
});

test('kick ducks the acid line', () => {
  const kickOnly = { length: 16, kick: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], clap: [], closedHat: [], openHat: [] };
  const { dsp } = render({ params: { drumLevel: 1 }, drums: kickOnly, secs: 0.05 });
  assert.ok(dsp.duck > 0.3 && dsp.duckDepth > 0.3);
});

test('render speed: 10 s at 48 kHz well under 2 s', () => {
  const t0 = performance.now();
  render({ secs: 10, pattern: BUSY, drums: BUSY_DRUMS, params: { delayMix: 0.5, reverbMix: 0.5, drive: 0.7, crush: 0.3 } });
  const ms = performance.now() - t0;
  console.log(`# render 10 s @48k: ${ms.toFixed(0)} ms`);
  assert.ok(ms < 2000, `render took ${ms} ms`);
});

test('engine.js imports in Node and filters non-audio params before init', async () => {
  const { AcidEngine } = await import('../src/audio/engine.js');
  const e = new AcidEngine();
  e.setParams({ cutoff: 0.2, density: 0.9, bogus: 1 });
  e.setParam('chaos', 1);
  e.setTempo(500);
  assert.deepEqual(e._params, { cutoff: 0.2 });
  assert.equal(e._tempo, 200);
  assert.equal(e.running, false);
  assert.equal(e.getAnalyser(), null);
});
