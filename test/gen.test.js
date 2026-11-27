import { test } from 'node:test';
import assert from 'node:assert/strict';
import { AcidGenerator, patternToString } from '../src/gen/pattern.js';
import { Autopilot, SCENES, lerpParams } from '../src/gen/autopilot.js';
import { Rng } from '../src/gen/rng.js';
import { PARAM_IDS } from '../src/params.js';

const SECTIONS = new Set(['groove', 'variation', 'breakdown', 'build', 'fill']);

function checkBar(out) {
  const { pattern, drums, info } = out;
  assert.equal(pattern.length, 16);
  assert.equal(pattern.steps.length, 16);
  for (const s of pattern.steps) {
    assert.ok(Number.isInteger(s.note), `note ${s.note}`);
    assert.ok(s.note >= 24 && s.note <= 72, `note range ${s.note}`);
    assert.equal(typeof s.gate, 'boolean');
    assert.equal(typeof s.accent, 'boolean');
    assert.equal(typeof s.slide, 'boolean');
    if (!s.gate) { assert.equal(s.accent, false); assert.equal(s.slide, false); }
  }
  pattern.steps.forEach((s, i) => {
    if (s.slide) { assert.ok(i < 15); assert.ok(pattern.steps[i + 1].gate); }
  });
  assert.equal(drums.length, 16);
  for (const k of ['kick', 'clap', 'closedHat', 'openHat']) {
    assert.equal(drums[k].length, 16);
    for (const v of drums[k]) assert.ok(Number.isFinite(v) && v >= 0 && v <= 1, `${k} ${v}`);
  }
  assert.ok(Number.isInteger(info.bar));
  assert.ok(Number.isInteger(info.root));
  assert.equal(typeof info.rootName, 'string');
  assert.equal(typeof info.scale, 'string');
  assert.ok(SECTIONS.has(info.section), info.section);
}

const gateCount = (p) => p.steps.filter((s) => s.gate).length;
const sameLine = (a, b) => JSON.stringify(a.steps) === JSON.stringify(b.steps);

test('valid shape over thousands of bars with varied and extreme params', () => {
  const r = new Rng(1);
  const extremes = [0, 1];
  let bars = 0;
  for (let seed = 0; seed < 6; seed++) {
    const g = new AcidGenerator({ seed });
    for (let b = 0; b < 500; b++) {
      const p = {};
      for (const id of ['density', 'slide', 'accentProb', 'range', 'chaos']) {
        p[id] = seed % 2 === 0 ? r.next() : r.pick(extremes);
      }
      if (b % 97 === 0) g.fill();
      if (b === 250) g.reseed(seed + 100);
      checkBar(g.next(p));
      bars++;
    }
  }
  // garbage params fall back to defaults
  const g = new AcidGenerator({ seed: 3 });
  checkBar(g.next({ density: NaN, slide: -5, accentProb: 7, range: undefined }));
  checkBar(g.next());
  assert.ok(bars >= 3000);
});

test('deterministic for a fixed seed', () => {
  const run = (seed) => {
    const g = new AcidGenerator({ seed });
    const out = [];
    for (let b = 0; b < 300; b++) {
      out.push(g.next({ density: 0.7, slide: 0.3, accentProb: 0.4, range: (b % 10) / 10, chaos: 0.5 }));
    }
    return JSON.stringify(out);
  };
  assert.equal(run(42), run(42));
  assert.equal(run('acid'), run('acid'));
  assert.notEqual(run(42), run(43));
});

test('density thins the same line monotonically (same bar state)', () => {
  const densities = [1, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1, 0];
  for (let seed = 0; seed < 40; seed++) {
    const history = 10 + (seed % 23);
    let section;
    const lines = densities.map((d) => {
      const g = new AcidGenerator({ seed });
      for (let b = 0; b < history; b++) g.next({ density: 0.6, chaos: 0.4 });
      const out = g.next({ density: d, chaos: 0.4, slide: 0.3, accentProb: 0.3, range: 0.4 });
      section = out.info.section;
      return out.pattern;
    });
    for (let i = 1; i < lines.length; i++) {
      assert.ok(gateCount(lines[i]) <= gateCount(lines[i - 1]), `seed ${seed}`);
      // subset: every note at lower density exists at higher density with same pitch
      lines[i].steps.forEach((s, k) => {
        if (s.gate) {
          assert.ok(lines[i - 1].steps[k].gate);
          assert.equal(lines[i - 1].steps[k].note, s.note);
        }
      });
    }
    if (section === 'groove') {
      assert.ok(gateCount(lines[0]) >= 14, 'dense at density 1');
      assert.ok(gateCount(lines[lines.length - 1]) <= 3, 'sparse at density 0');
    }
  }
});

test('slide / accent / range act monotonically on a stable ordering', () => {
  const at = (seed, p) => {
    const g = new AcidGenerator({ seed });
    for (let b = 0; b < 5; b++) g.next({ chaos: 0.3 });
    return g.next({ density: 0.8, chaos: 0.3, slide: 0.3, accentProb: 0.3, range: 0.4, ...p }).pattern;
  };
  for (let seed = 0; seed < 30; seed++) {
    let prev = null;
    for (const v of [0, 0.25, 0.5, 0.75, 1]) {
      const pa = at(seed, { accentProb: v });
      const ps = at(seed, { slide: v });
      const pr = at(seed, { range: v });
      const cur = {
        a: pa.steps.filter((s) => s.accent).length,
        s: ps.steps.filter((s) => s.slide).length,
        r: pr.steps.reduce((t, s) => t + s.note, 0),
      };
      if (prev) {
        assert.ok(cur.a >= prev.a, 'accents grow');
        assert.ok(cur.s >= prev.s, 'slides grow');
        assert.ok(cur.r >= prev.r, 'range raises octaves');
      }
      if (v === 0) { assert.equal(cur.a, 0); assert.equal(cur.s, 0); }
      prev = cur;
    }
  }
});

function identicalFraction(chaos, seeds = 10, bars = 200) {
  let same = 0, n = 0;
  for (let seed = 0; seed < seeds; seed++) {
    const g = new AcidGenerator({ seed });
    let prev = null;
    for (let b = 0; b < bars; b++) {
      const { pattern } = g.next({ density: 0.7, slide: 0.3, accentProb: 0.35, range: 0.4, chaos });
      if (prev) { n++; if (sameLine(prev, pattern)) same++; }
      prev = pattern;
    }
  }
  return same / n;
}

test('low chaos repeats, high chaos varies', () => {
  const lo = identicalFraction(0.05);
  const hi = identicalFraction(1);
  assert.ok(lo > 0.6, `low chaos identical fraction ${lo}`);
  assert.ok(hi < 0.45, `high chaos identical fraction ${hi}`);
  assert.ok(lo - hi > 0.25);
});

test('phrase structure: sections, breakdowns without kick, transpositions, fill()', () => {
  const g = new AcidGenerator({ seed: 5 });
  const seen = new Set();
  let transposed = 0, keys = new Set();
  for (let b = 0; b < 2000; b++) {
    const { drums, info } = g.next({ chaos: 0.4 });
    seen.add(info.section);
    keys.add(info.key);
    if (info.transpose) transposed++;
    if (info.section === 'breakdown' || info.section === 'build') {
      assert.equal(drums.kick.reduce((a, v) => a + v, 0), 0);
    }
    if (info.section === 'groove') {
      for (const i of [0, 4, 8, 12]) assert.ok(drums.kick[i] > 0.5);
    }
  }
  for (const s of SECTIONS) assert.ok(seen.has(s), `section ${s}`);
  assert.ok(transposed > 0);
  assert.ok(keys.size > 1);
  g.fill();
  assert.equal(g.next({}).info.section, 'fill');
});

test('notes mostly in the bass register', () => {
  const g = new AcidGenerator({ seed: 9 });
  let inReg = 0, n = 0;
  for (let b = 0; b < 1000; b++) {
    for (const s of g.next({ range: 0.4 }).pattern.steps) {
      if (!s.gate) continue;
      n++; if (s.note >= 31 && s.note <= 60) inReg++;
    }
  }
  assert.ok(inReg / n > 0.9, `${inReg / n}`);
});

test('SCENES complete, distinct and spanning', () => {
  assert.ok(SCENES.length >= 8 && SCENES.length <= 10);
  const names = new Set(SCENES.map((s) => s.name));
  assert.equal(names.size, SCENES.length);
  for (const s of SCENES) {
    for (const id of PARAM_IDS) {
      const v = s.params[id];
      assert.ok(Number.isFinite(v) && v >= 0 && v <= 1, `${s.name}.${id}`);
    }
    assert.equal(Object.keys(s.params).length, PARAM_IDS.length);
  }
  for (const id of PARAM_IDS) {
    const xs = SCENES.map((s) => s.params[id]);
    const m = xs.reduce((a, b) => a + b, 0) / xs.length;
    const sd = Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / xs.length);
    assert.ok(sd >= 0.15, `spread of ${id} = ${sd.toFixed(3)}`);
  }
  for (let i = 0; i < SCENES.length; i++) {
    for (let j = i + 1; j < SCENES.length; j++) {
      const d = Math.hypot(...PARAM_IDS.map((id) => SCENES[i].params[id] - SCENES[j].params[id]));
      assert.ok(d > 0.6, `${SCENES[i].name} vs ${SCENES[j].name}: ${d}`);
    }
  }
});

test('lerpParams', () => {
  const a = SCENES[0].params, b = SCENES[1].params;
  const m = lerpParams(a, b, 0.5);
  for (const id of PARAM_IDS) assert.ok(Math.abs(m[id] - (a[id] + b[id]) / 2) < 1e-12);
  assert.deepEqual(lerpParams(a, b, 0), { ...a });
});

test('Autopilot: 30 simulated minutes, continuous and in bounds', () => {
  const ap = new Autopilot({ seed: 11 });
  const dt = 1 / 60;
  let prev = ap.step(dt);
  let maxJump = 0;
  const scenes = new Set();
  const mins = {}, maxs = {};
  for (const id of PARAM_IDS) { mins[id] = 1; maxs[id] = 0; }
  const N = 30 * 60 * 60;
  for (let i = 0; i < N; i++) {
    if (i === N / 3) ap.jump();
    const o = ap.step(dt);
    for (const id of PARAM_IDS) {
      const v = o[id];
      assert.ok(Number.isFinite(v) && v >= 0 && v <= 1);
      const j = Math.abs(v - prev[id]);
      if (j > maxJump) maxJump = j;
      if (v < mins[id]) mins[id] = v;
      if (v > maxs[id]) maxs[id] = v;
    }
    scenes.add(ap.sceneName);
    prev = o;
  }
  assert.ok(maxJump < 0.05, `max jump ${maxJump}`);
  assert.ok(scenes.size >= 6, `visited ${scenes.size} scenes`);
  for (const id of ['cutoff', 'resonance', 'envMod']) {
    assert.ok(maxs[id] - mins[id] > 0.5, `${id} lively: ${mins[id]}..${maxs[id]}`);
  }
  assert.equal(Object.keys(prev).length, PARAM_IDS.length);
});

test('Autopilot: deterministic, robust to odd dt', () => {
  const run = () => {
    const ap = new Autopilot({ seed: 'x' });
    const out = [];
    for (let i = 0; i < 2000; i++) out.push(ap.step(i % 50 === 0 ? 0.5 : 1 / 60));
    return JSON.stringify(out);
  };
  assert.equal(run(), run());
  const ap = new Autopilot({ seed: 1 });
  for (const dt of [0, -1, NaN, Infinity, 5, 120]) {
    const o = ap.step(dt);
    for (const id of PARAM_IDS) assert.ok(o[id] >= 0 && o[id] <= 1);
  }
});

test('patternToString renders', () => {
  const s = patternToString(new AcidGenerator({ seed: 1 }).next({}).pattern);
  assert.equal(typeof s, 'string');
  assert.ok(s.length > 16);
});
