// AcidGenerator: an infinite, phrase-structured TB-303 style pattern generator.
//
// Design
// ------
// A *motif* is 16 steps, each with a pitch (semitones above the root) and five
// stable random "priority" values:
//   gp  gate priority    -> note if gp < f(density)          (thins/thickens the same line)
//   ap  accent priority  -> accent if ap < f(accentProb)
//   sp  slide priority   -> slide if sp < f(slide)
//   op  octave priority  -> +12 (and +24 at extremes) if op < f(range)
//   fp  fold priority    -> at very low range, octave colour notes fold down
// Rendering a bar is a PURE function of (motif state, section, params), so the
// four "shape" params (density, slide, accentProb, range) are reversible and
// monotonic: moving density down and up again gives back exactly the same line.
// Only `chaos` touches the random stream (mutation / replacement rates), and
// the per-bar structural draws never depend on the other params.
//
// Above the motif sits a phrase planner: 8/16/32-bar phrases made of groups of
// 4 or 8 bars (A A A B / AAAAAAAB), a fill at the phrase end, occasional
// transposition for 2-4 bars, and now-and-then a breakdown phrase (sparse line,
// no kick) followed by a build (clap roll, rising density) and a drop.

import { Rng, randomSeed } from './rng.js';
import { PARAM_BY_ID } from '../params.js';

const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];

/** Scales as semitone sets above the root. */
export const SCALES = {
  minor: [0, 2, 3, 5, 7, 8, 10],
  phrygian: [0, 1, 3, 5, 7, 8, 10],
  blues: [0, 3, 5, 6, 7, 10],
  dorian: [0, 2, 3, 5, 7, 9, 10],
};
const SCALE_NAMES = Object.keys(SCALES);
const SCALE_WEIGHTS = [4, 3, 2, 1.5];

/** Good acid keys (MIDI roots in the bass register): G1 A1 B1 C2 D2 E2 F2 */
const ROOTS = [31, 33, 35, 36, 38, 40, 41];
const ROOT_WEIGHTS = [1, 4, 0.7, 3, 2.5, 3, 2];

const NOTE_MIN = 24;
const NOTE_MAX = 72;

/** MIDI note -> name like "A1" / "C#2". */
export function noteName(midi) {
  return NOTE_NAMES[((midi % 12) + 12) % 12] + (Math.floor(midi / 12) - 1);
}

/** Pitch-class name of a MIDI note. */
export function pitchClassName(midi) {
  return NOTE_NAMES[((midi % 12) + 12) % 12];
}

const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);

function sanitizeParams(p) {
  const o = {};
  for (const id of ['density', 'slide', 'accentProb', 'range', 'chaos']) {
    const v = p ? p[id] : undefined;
    o[id] = typeof v === 'number' && Number.isFinite(v) ? clamp01(v) : PARAM_BY_ID[id].def;
  }
  return o;
}

// ---------------------------------------------------------------- motifs

/** Candidate colour notes (semitones from root) and weights, filtered by scale. */
function colourCandidates(scale) {
  const s = new Set(SCALES[scale]);
  const c = [];
  const add = (deg, w, need = deg) => { if (s.has(((need % 12) + 12) % 12)) c.push([deg, w]); };
  add(3, 9); add(7, 9); add(10, 7); add(12, 9, 0); add(5, 4); add(1, 6);
  add(-2, 4, 10); add(-5, 2.5, 7); add(8, 3); add(6, 4); add(2, 1.5); add(9, 2); add(15, 2, 3);
  return c;
}

function pickPalette(rng, scale) {
  const cand = colourCandidates(scale);
  const n = rng.chance(0.55) ? 2 : 3;
  const out = [];
  const pool = cand.slice();
  while (out.length < n && pool.length) {
    const i = rng.weighted(pool.map((_, k) => k), pool.map((x) => x[1]));
    out.push(pool[i][0]);
    pool.splice(i, 1);
  }
  if (!out.includes(12) && rng.chance(0.6)) out[out.length - 1] = 12;
  return out;
}

function pickDeg(rng, palette, step, rootBias = 0) {
  const onBeat = step % 4 === 0;
  const rootW = (onBeat ? 0.55 : 0.3) + rootBias;
  if (rng.chance(rootW)) return 0;
  const w = palette.map((_, k) => (k === 0 ? 1.6 : 1));
  return rng.weighted(palette, w);
}

function posWeight(i) {
  if (i % 4 === 0) return 0.55;
  if (i % 2 === 0) return 0.85;
  return 1.0;
}

function fillPriorities(rng, m, i, from = null) {
  const j = 0.035;
  if (from != null) {
    // later tiles come in slightly later as density rises
    const tile = Math.floor(i / m.cellLen);
    m.gp[i] = Math.min(0.99, Math.max(0.001, m.gp[from] + 0.03 * tile + rng.range(-0.02, 0.02)));
    m.ap[i] = clamp01(m.ap[from] + rng.range(-j, j));
    m.sp[i] = clamp01(m.sp[from] + rng.range(-j, j));
    m.op[i] = clamp01(m.op[from] + rng.range(-j, j));
    m.fp[i] = m.fp[from];
    return;
  }
  m.gp[i] = rng.next() * posWeight(i);
  let a = rng.next();
  if (m.deg[i] >= 12) a *= 0.45; // high notes like accents
  if (i % 4 === 2 || i % 4 === 3) a *= 0.85; // off-beat accents are funky
  m.ap[i] = a;
  m.op[i] = clamp01(0.55 * rng.next() + 0.45 * a + (m.deg[i] === 0 ? -0.05 : 0.08));
  m.fp[i] = rng.next();
  m.sp[i] = rng.next(); // re-biased in finishSlides
}

/** Slides into or out of accents / octave notes become more likely. */
function finishSlides(m) {
  for (let i = 0; i < 16; i++) {
    const nxt = (i + 1) % 16;
    const near = Math.min(m.ap[i], m.ap[nxt], m.op[nxt] + 0.1);
    m.sp[i] = clamp01(0.72 * m.sp[i] + 0.28 * near);
  }
}

function emptyMotif() {
  return {
    deg: new Array(16).fill(0),
    gp: new Array(16).fill(0),
    ap: new Array(16).fill(0),
    sp: new Array(16).fill(0),
    op: new Array(16).fill(0),
    fp: new Array(16).fill(0),
    palette: [],
    cellLen: 16,
    varOps: [],
  };
}

function makeVarOps(rng, m) {
  const ops = [];
  const n = 1 + rng.int(3);
  for (let k = 0; k < n; k++) {
    const step = rng.chance(0.65) ? 12 + rng.int(4) : 8 + rng.int(8);
    const kind = rng.weighted(['pitch', 'gate', 'accent', 'oct', 'rest'], [4, 3, 2, 2, 1]);
    ops.push({ step, kind, deg: rng.pick(m.palette) });
  }
  return ops;
}

function makeMotif(rng, scale) {
  const m = emptyMotif();
  m.palette = pickPalette(rng, scale);
  m.cellLen = rng.weighted([4, 8, 16], [1, 5, 3]);
  const L = m.cellLen;
  for (let i = 0; i < L; i++) {
    m.deg[i] = i === 0 ? 0 : pickDeg(rng, m.palette, i);
    fillPriorities(rng, m, i);
  }
  // root-heavy, but never only the root: at least a quarter colour notes
  const minColour = Math.max(1, Math.ceil(L * 0.25));
  for (let guard = 0; guard < 32; guard++) {
    let n = 0;
    for (let i = 1; i < L; i++) if (m.deg[i] !== 0) n++;
    if (n >= minColour) break;
    const s = 1 + rng.int(L - 1);
    if (m.deg[s] === 0) m.deg[s] = rng.pick(m.palette);
  }
  m.op[0] = Math.max(m.op[0], 0.75);
  // one or two syncopated anchors so even sparse lines have funk
  const anchors = 1 + rng.int(2);
  for (let k = 0; k < anchors; k++) {
    const s = 1 + 2 * rng.int(L / 2); // odd step within the cell
    if (s < L) m.gp[s] *= 0.35;
  }
  // make sure a colour note is among the more important steps
  const colourSteps = [];
  for (let i = 1; i < L; i++) if (m.deg[i] !== 0) colourSteps.push(i);
  if (colourSteps.length) { const c = rng.pick(colourSteps); m.gp[c] *= 0.4; }
  m.gp[0] = -1; // the one is sacred
  rankUniform(m.gp, L);
  for (let i = L; i < 16; i++) {
    m.deg[i] = m.deg[i % L];
    fillPriorities(rng, m, i, i % L);
  }
  // the "answer": change one or two notes at the end of the bar
  if (rng.chance(0.75)) {
    const n = 1 + rng.int(2);
    for (let k = 0; k < n; k++) {
      const s = 12 + rng.int(4);
      m.deg[s] = pickDeg(rng, m.palette, s, -0.25);
    }
  }
  finishSlides(m);
  m.varOps = makeVarOps(rng, m);
  return m;
}

/** Replace the first L values by evenly spaced ranks in (0,1), step 0 -> 0. */
function rankUniform(arr, L) {
  const idx = [];
  for (let i = 0; i < L; i++) idx.push(i);
  idx.sort((a, b) => arr[a] - arr[b]);
  idx.forEach((i, r) => { arr[i] = r === 0 && i === 0 ? 0 : (r + 0.5) / L; });
}

function cloneMotif(m) {
  return {
    deg: m.deg.slice(), gp: m.gp.slice(), ap: m.ap.slice(), sp: m.sp.slice(),
    op: m.op.slice(), fp: m.fp.slice(), palette: m.palette.slice(), cellLen: m.cellLen,
    varOps: m.varOps.map((o) => ({ ...o })),
  };
}

/** A relative of an existing motif: keep the rhythm or keep the notes. */
function relatedMotif(rng, old, scale) {
  const m = cloneMotif(old);
  if (rng.chance(0.5)) {
    // keep rhythm, re-voice ~40% of the notes with a fresh palette
    m.palette = pickPalette(rng, scale);
    for (let i = 1; i < 16; i++) if (rng.chance(0.4)) m.deg[i] = pickDeg(rng, m.palette, i);
  } else {
    // keep notes, new rhythm/accents
    const fresh = makeMotif(rng, scale);
    m.gp = fresh.gp; m.ap = fresh.ap; m.op = fresh.op; m.sp = fresh.sp;
  }
  m.varOps = makeVarOps(rng, m);
  return m;
}

/** Small in-place drift (chaos-driven). */
function mutateMotif(rng, m) {
  const kind = rng.weighted(['pitch', 'swap', 'accent', 'slide', 'oct'], [4, 3, 2, 2, 1.5]);
  const s = 1 + rng.int(15);
  switch (kind) {
    case 'pitch': m.deg[s] = pickDeg(rng, m.palette, s); break;
    case 'swap': { // swap gate priorities: same note count, new rhythm
      const t = 1 + rng.int(15);
      const g = m.gp[s]; m.gp[s] = m.gp[t]; m.gp[t] = g;
      break;
    }
    case 'accent': m.ap[s] = rng.next(); break;
    case 'slide': m.sp[s] = rng.next(); break;
    case 'oct': m.op[s] = rng.next(); break;
  }
}

// ---------------------------------------------------------------- generator

/**
 * Infinite acid pattern generator. Call next() once per bar, forever.
 */
export class AcidGenerator {
  /** @param {{seed?: number|string}} [opts] */
  constructor({ seed } = {}) {
    this.bar = 0;
    this.reseed(seed);
  }

  /**
   * Jump to a fresh idea immediately (new key, scale, motif, phrase).
   * @param {number|string} [seed] defaults to a time/Math.random seed
   */
  reseed(seed) {
    this.seed = seed ?? randomSeed();
    this.rng = new Rng(this.seed);
    const r = this.rng;
    this.keyRoot = r.weighted(ROOTS, ROOT_WEIGHTS);
    this.scale = r.weighted(SCALE_NAMES, SCALE_WEIGHTS);
    this.motif = makeMotif(r, this.scale);
    this.drumStyle = this._makeDrumStyle();
    this.phrase = null;
    this.phraseBar = 0;
    this.phraseCount = 0;
    this.phrasesSinceBreak = 0;
    this._fillNext = false;
    this._fillSpec = null;
    this._drumRand = [];
  }

  /** Make the next bar a fill / variation burst. */
  fill() { this._fillNext = true; }

  /**
   * Generate the next bar.
   * @param {{density?:number, slide?:number, accentProb?:number, range?:number, chaos?:number}} patternParams 0..1
   * @returns {{pattern: {length:16, steps: {note:number, gate:boolean, accent:boolean, slide:boolean}[]},
   *            drums: {length:16, kick:number[], clap:number[], closedHat:number[], openHat:number[]},
   *            info: {bar:number, root:number, rootName:string, scale:string, section:string,
   *                   key:number, transpose:number, phraseBar:number, phraseLength:number, motifId:number}}}
   */
  next(patternParams = {}) {
    const p = sanitizeParams(patternParams);
    const st = this._advance(p.chaos);
    const pattern = this._renderLine(p, st);
    const drums = this._renderDrums(st);
    const root = this.keyRoot + st.transpose;
    const info = {
      bar: this.bar,
      root,
      rootName: pitchClassName(root),
      scale: this.scale,
      section: st.section,
      key: this.keyRoot,
      transpose: st.transpose,
      phraseBar: st.phraseBar,
      phraseLength: st.phraseLength,
      motifId: this._motifId | 0,
    };
    this.bar++;
    return { pattern, drums, info };
  }

  // ---- structure ----------------------------------------------------------

  _makeDrumStyle() {
    const r = this.rng;
    return {
      hat: r.weighted(['offbeat', 'sixteenths', 'open'], [3, 3, 2]),
      clapGhost: r.chance(0.35),
      kickGhost: r.chance(0.3),
      shuffle: r.next(),
    };
  }

  _changeKey() {
    const r = this.rng;
    const cur = this.keyRoot;
    const options = ROOTS.filter((x) => x !== cur);
    // prefer fourths/fifths/minor thirds away
    const w = options.map((x) => {
      const d = (((x - cur) % 12) + 12) % 12;
      return d === 5 || d === 7 ? 4 : d === 3 || d === 9 ? 2.5 : 1;
    });
    this.keyRoot = r.weighted(options, w);
    if (r.chance(0.4)) this.scale = r.weighted(SCALE_NAMES, SCALE_WEIGHTS);
  }

  _newMotif(fresh) {
    this.motif = fresh ? makeMotif(this.rng, this.scale) : relatedMotif(this.rng, this.motif, this.scale);
    this._motifId = (this._motifId | 0) + 1;
  }

  _newPhrase(chaos) {
    const r = this.rng;
    const prev = this.phrase;
    this.phraseCount++;
    this.phraseBar = 0;

    const wantBreak = prev && prev.type === 'main' && this.phrasesSinceBreak >= 2 &&
      r.chance(0.2 + 0.12 * chaos);
    if (wantBreak) {
      this.phrasesSinceBreak = 0;
      const nb = r.weighted([4, 8], [2, 1]);
      const nbu = nb === 4 ? 4 : r.weighted([2, 4], [1, 2]);
      const sections = [], transpose = [], progress = [];
      for (let i = 0; i < nb; i++) { sections.push('breakdown'); transpose.push(0); progress.push(i / nb); }
      for (let i = 0; i < nbu; i++) { sections.push('build'); transpose.push(0); progress.push((i + 1) / nbu); }
      this.phrase = { type: 'breakdown', len: nb + nbu, sections, transpose, progress };
      return;
    }

    this.phrasesSinceBreak++;
    if (prev) {
      const afterBreak = prev.type === 'breakdown';
      const keyP = 0.05 + 0.18 * chaos + (afterBreak ? 0.12 : 0);
      const motifP = 0.12 + 0.5 * chaos + (afterBreak ? 0.35 : 0);
      const x = r.next();
      if (x < keyP) {
        this._changeKey();
        this._newMotif(r.chance(0.5));
        if (r.chance(0.5)) this.drumStyle = this._makeDrumStyle();
      } else if (x < keyP + motifP) {
        this._newMotif(r.chance(0.35));
        if (r.chance(0.25)) this.drumStyle = this._makeDrumStyle();
      }
    }

    const len = chaos < 0.5 ? r.weighted([8, 16, 32], [1, 3, 1.5]) : r.weighted([8, 16, 32], [3, 3, 0.5]);
    const groupLen = r.chance(0.25 + 0.6 * chaos) ? 4 : 8;
    const sections = [], transpose = new Array(len).fill(0), progress = new Array(len).fill(0);
    for (let b = 0; b < len; b++) sections.push(b % groupLen === groupLen - 1 ? 'variation' : 'groove');
    if (len === 32 && r.chance(0.5)) sections[15] = 'fill';
    sections[len - 1] = r.chance(0.75) ? 'fill' : 'variation';

    if (len >= 16 && r.chance(0.22 + 0.35 * chaos)) {
      const tlen = r.weighted([2, 4], [1, 2]);
      const starts = [];
      for (let s = len / 2; s + tlen <= len - 1; s += 4) starts.push(s);
      if (starts.length) {
        const s0 = r.pick(starts);
        const iv = r.weighted([5, 3, 7, -2, 2, -4], [4, 3, 1, 2, 1, 1]);
        for (let b = s0; b < s0 + tlen; b++) transpose[b] = iv;
      }
    }
    this.phrase = { type: 'main', len, sections, transpose, progress };
  }

  _advance(chaos) {
    const r = this.rng;
    if (!this.phrase || this.phraseBar >= this.phrase.len) this._newPhrase(chaos);
    const ph = this.phrase;
    const bi = this.phraseBar++;
    let section = ph.sections[bi];
    const transpose = ph.transpose[bi];
    const progress = ph.progress[bi];

    if (this._fillNext) { section = 'fill'; this._fillNext = false; }

    // chaos: slow drift of the motif itself, and (high chaos) mid-phrase replacement
    if (section === 'groove' || section === 'variation') {
      const pm = 0.06 * chaos + 0.6 * chaos * chaos;
      if (r.chance(pm)) {
        const n = 1 + Math.floor(chaos * 2.5 * r.next());
        for (let k = 0; k < n; k++) mutateMotif(r, this.motif);
      }
      if (chaos > 0.5 && bi % 4 === 0 && bi > 0 && r.chance((chaos - 0.5) * 0.6)) {
        this._newMotif(r.chance(0.3));
      }
      if (section === 'variation' && r.chance(0.15 + 0.6 * chaos)) {
        this.motif.varOps = makeVarOps(r, this.motif);
      }
    }

    this._fillSpec = null;
    if (section === 'fill') {
      this._fillSpec = {
        type: r.weighted(['roll', 'octave', 'stutter', 'drop', 'climb'], [3, 3, 2, 1.5, 2]),
        start: r.chance(0.7) ? 12 : 8,
        deg: r.pick([0, 0, ...this.motif.palette]),
        drum: r.weighted(['clapRoll', 'kickRoll', 'gap', 'hats'], [4, 2, 1.2, 1.5]),
      };
      if (this._fillSpec.type === 'drop') this._fillSpec.drum = 'gap';
    }
    // a few per-bar random numbers for drum colour (independent of params)
    this._drumRand = [r.next(), r.next(), r.next(), r.next()];

    return { section, transpose, progress, phraseBar: bi, phraseLength: ph.len, chaos };
  }

  // ---- rendering (pure w.r.t. the random stream) --------------------------

  _renderLine(p, st) {
    const m = this.motif;
    const deg = m.deg.slice();
    const gp = m.gp.slice();
    const ap = m.ap.slice();
    const op = m.op.slice();
    const sp = m.sp.slice();
    const { section } = st;

    if (section === 'variation' || section === 'fill') {
      for (const o of m.varOps) {
        if (o.kind === 'pitch') deg[o.step] = o.deg;
        else if (o.kind === 'gate') gp[o.step] = Math.min(gp[o.step], 0.05);
        else if (o.kind === 'accent') ap[o.step] = Math.min(ap[o.step], 0.03);
        else if (o.kind === 'oct') op[o.step] = Math.min(op[o.step], 0.03);
        else if (o.kind === 'rest') gp[o.step] = 2;
      }
    }

    const d = p.density;
    let gThr = 0.06 + 0.94 * d;
    let aThr = p.accentProb * 0.75;
    let sThr = p.slide * 0.6;
    if (section === 'breakdown') {
      gThr = 0.04 + 0.4 * d;
      aThr *= 0.6;
      sThr = Math.min(0.75, sThr + 0.12);
    } else if (section === 'build') {
      const lo = 0.04 + 0.4 * d;
      gThr = lo + (0.06 + 0.94 * d - lo) * st.progress + 0.08 * st.progress;
      aThr += 0.25 * st.progress;
    }

    const gate = new Array(16), forced = new Array(16).fill(false);
    for (let i = 0; i < 16; i++) gate[i] = gp[i] < gThr;
    const octAdd = new Array(16).fill(0);

    const fs = this._fillSpec;
    if (fs) {
      for (let i = fs.start; i < 16; i++) {
        const k = i - fs.start;
        switch (fs.type) {
          case 'roll':
            gate[i] = true; forced[i] = true; deg[i] = fs.deg;
            if (k % 2 === 1) octAdd[i] = 12;
            if (i >= 14) ap[i] = 0;
            break;
          case 'octave':
            gate[i] = gate[i] || gp[i] < gThr + 0.35; forced[i] = gate[i];
            octAdd[i] = k % 2 === 1 ? 12 : 0;
            if (k % 4 === 3) ap[i] = 0;
            break;
          case 'stutter': {
            const src = i % 4;
            gate[i] = gp[src] < gThr + 0.2; deg[i] = deg[src];
            ap[i] = ap[src] * 0.6; sp[i] = 1;
            break;
          }
          case 'drop':
            if (i >= 12) gate[i] = i === 15 && d > 0.2;
            if (i === 15) { deg[i] = 12; ap[i] = 0; sp[i] = 1; }
            break;
          case 'climb': {
            const cl = [0, 3, 5, 7, 10, 12, 15, 17];
            gate[i] = true; forced[i] = true;
            deg[i] = cl[Math.min(cl.length - 1, Math.floor(k * cl.length / (16 - fs.start)))];
            if (i === 15) ap[i] = 0;
            sp[i] = Math.min(sp[i], 0.5);
            break;
          }
        }
      }
    }

    // range: octave displacement on a stable ordering, folding at very low range
    const rg = p.range;
    const oThr = Math.pow(rg, 1.15) * 0.55;
    const o2Thr = (rg - 0.78) * 0.45;
    const root = this.keyRoot + st.transpose;
    const steps = new Array(16);
    for (let i = 0; i < 16; i++) {
      let dg = deg[i];
      if (rg < 0.15 && dg >= 12 && !forced[i] && m.fp[i] > rg / 0.15) dg -= 12;
      let note = root + dg + octAdd[i];
      if (!octAdd[i]) {
        if (op[i] < o2Thr) note += 24;
        else if (op[i] < oThr) note += 12;
      }
      while (note > NOTE_MAX) note -= 12;
      while (note < NOTE_MIN) note += 12;
      steps[i] = { note, gate: gate[i], accent: false, slide: false };
    }
    for (let i = 0; i < 16; i++) {
      const s = steps[i];
      if (!s.gate) continue;
      s.accent = ap[i] < aThr;
      // slide into the next step; never across the bar line, never into a rest
      s.slide = i < 15 && steps[i + 1].gate && sp[i] < sThr;
    }
    return { length: 16, steps };
  }

  _renderDrums(st) {
    const z = () => new Array(16).fill(0);
    const kick = z(), clap = z(), closedHat = z(), openHat = z();
    const ds = this.drumStyle;
    const { section, progress } = st;
    const dr = this._drumRand;

    const baseHats = (scale = 1) => {
      for (let i = 0; i < 16; i++) {
        const off = i % 4 === 2;
        if (ds.hat === 'offbeat') {
          if (off) closedHat[i] = 0.8 * scale;
          else if (i % 2 === 1) closedHat[i] = 0.18 * scale * (ds.shuffle > 0.5 ? 1 : 0);
        } else if (ds.hat === 'sixteenths') {
          closedHat[i] = [0.4, 0.22, 0.85, 0.3][i % 4] * scale;
        } else {
          if (off) openHat[i] = 0.65 * scale;
          else if (i % 2 === 1) closedHat[i] = 0.35 * scale;
          else closedHat[i] = 0.2 * scale;
        }
      }
    };
    const fourFloor = (v = 1) => { for (let i = 0; i < 16; i += 4) kick[i] = i === 0 ? v : v * 0.95; };
    const claps = (v = 0.85) => {
      clap[4] = v; clap[12] = v;
      if (ds.clapGhost) clap[15] = 0.3;
    };

    if (section === 'groove' || section === 'variation' || section === 'fill') {
      fourFloor();
      if (ds.kickGhost) kick[7] = 0.4;
      claps();
      baseHats();
      if (section === 'variation') {
        if (dr[0] < 0.5) kick[14] = 0.55; else kick[10] = 0.5;
        if (dr[1] < 0.5) clap[15] = 0.45; else clap[7] = 0.35;
        if (dr[2] < 0.4) openHat[14] = 0.6;
      }
      if (section === 'fill') {
        const fs = this._fillSpec;
        const s0 = fs ? fs.start : 12;
        const type = fs ? fs.drum : 'clapRoll';
        if (type === 'clapRoll') {
          for (let i = s0; i < 16; i++) clap[i] = 0.4 + 0.6 * (i - s0 + 1) / (16 - s0);
          kick[14] = 0;
        } else if (type === 'kickRoll') {
          for (let i = 12; i < 16; i++) kick[i] = 0.55 + 0.1 * (i - 12);
          clap[13] = 0.5; clap[15] = 0.8;
        } else if (type === 'gap') {
          for (let i = 12; i < 16; i++) { kick[i] = 0; clap[i] = 0; openHat[i] = 0; closedHat[i] = i === 14 ? 0.3 : 0; }
        } else {
          for (let i = s0; i < 16; i++) closedHat[i] = 0.5 + 0.03 * (i - s0);
          openHat[14] = 0.8; closedHat[14] = 0;
        }
      }
    } else if (section === 'breakdown') {
      // no kick; light hats, the odd clap
      for (let i = 2; i < 16; i += 4) closedHat[i] = 0.45;
      if (dr[0] < 0.5) openHat[14] = 0.4;
      if (st.phraseBar % 2 === 1) clap[12] = 0.5;
    } else if (section === 'build') {
      const spacing = progress <= 0.34 ? 4 : progress <= 0.67 ? 2 : 1;
      for (let i = 0; i < 16; i += spacing) clap[i] = Math.min(1, 0.3 + 0.45 * progress + 0.25 * (i / 15) * progress);
      for (let i = 0; i < 16; i++) closedHat[i] = (i % 2 === 0 ? 0.25 : 0.15) + 0.45 * progress;
      if (progress >= 0.5) for (let i = 2; i < 16; i += 4) openHat[i] = 0.3 + 0.3 * progress;
      if (progress >= 1) {
        // pre-drop gap
        for (let i = 14; i < 16; i++) { clap[i] = 0; closedHat[i] = 0; openHat[i] = 0; }
      }
    }
    // never both open and closed hat on the same step
    for (let i = 0; i < 16; i++) if (openHat[i] > 0) closedHat[i] = 0;
    return { length: 16, kick, clap, closedHat, openHat };
  }
}

/**
 * Text rendering of a pattern for debugging, e.g. "A1> . C2^ ...".
 * `^` accent, `~` slide into next, `.` rest.
 */
export function patternToString(pattern) {
  return pattern.steps
    .map((s) => (s.gate ? (noteName(s.note) + (s.accent ? '^' : '') + (s.slide ? '~' : '')).padEnd(6) : '.'.padEnd(6)))
    .join('');
}
