// FaceAcid — pure DSP core (no AudioWorklet / DOM globals, runs in Node).
//
// AcidDSP renders a complete track: TB-303-style voice (polyBLEP saw/square,
// 2x-oversampled nonlinear ZDF ladder with 303-ish feedback high-pass,
// filter env + accent sweep accumulation, exponential slide, asymmetric
// drive), bit/sample-rate crusher, kick-sidechain ducking, tempo-synced
// ping-pong delay, small FDN reverb, synthesised 909-ish drums, soft limiter.
//
// All parameters arrive NORMALISED (0..1) and are converted with toValue()
// from params.js (single source of ranges), then smoothed internally.
// The sequencer clock lives here (sample accurate). Step / bar events are
// collected per process() call into preallocated typed arrays.

import { AUDIO_PARAM_IDS, PARAM_BY_ID, toValue, clamp01 } from '../params.js';

const MAX_STEPS = 64;
const VOICE_GAIN = 1.05;
const RES_KNEE = 0.85; // resonance norm where the ladder reaches k = 4
const BAR_STEPS = 16;
const CTRL_BLOCK = 32; // control-rate sub-block (frames)
const MAX_EVENTS = 256;
const LN2 = Math.LN2;
const TWO_PI = Math.PI * 2;

/** Event kinds stored in AcidDSP#evKind */
export const EV_STEP = 0;
export const EV_BAR = 1;

/** Built-in pattern so start() is never silent. */
export const DEFAULT_PATTERN = {
  length: 16,
  steps: [
    [36, 1, 1, 0], [36, 1, 0, 0], [48, 1, 0, 1], [36, 1, 0, 0],
    [39, 1, 1, 0], [36, 0, 0, 0], [36, 1, 0, 0], [43, 1, 0, 1],
    [46, 1, 0, 0], [36, 1, 1, 0], [48, 1, 0, 0], [36, 0, 0, 0],
    [39, 1, 0, 1], [41, 1, 1, 0], [36, 1, 0, 0], [51, 1, 1, 0],
  ].map(([note, g, a, s]) => ({ note, gate: !!g, accent: !!a, slide: !!s })),
};

/** Built-in drum pattern. */
export const DEFAULT_DRUMS = {
  length: 16,
  kick:      [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
  clap:      [0, 0, 0, 0, 0.9, 0, 0, 0, 0, 0, 0, 0, 0.9, 0, 0, 0],
  closedHat: [0.6, 0.3, 0, 0.4, 0.6, 0.3, 0, 0.4, 0.6, 0.3, 0, 0.4, 0.6, 0.3, 0, 0.5],
  openHat:   [0, 0, 0.75, 0, 0, 0, 0.75, 0, 0, 0, 0.75, 0, 0, 0, 0.75, 0],
};

// parameter slot indices
const IDS = [...AUDIO_PARAM_IDS, 'volume'];
const NP = IDS.length;
const IX = Object.fromEntries(IDS.map((id, i) => [id, i]));
const I_CUT = IX.cutoff, I_RES = IX.resonance, I_ENV = IX.envMod, I_DEC = IX.decay;
const I_ACC = IX.accent, I_WAVE = IX.wave, I_DRIVE = IX.drive, I_CRUSH = IX.crush;
const I_DMIX = IX.delayMix, I_DFB = IX.delayFb, I_RMIX = IX.reverbMix, I_DRUM = IX.drumLevel;
const I_VOL = IX.volume;

/** fast tanh-like soft clipper, exact ±1 beyond |x|>=3, slope 1 at 0 */
function sat(x) {
  if (x > 3) return 1;
  if (x < -3) return -1;
  const x2 = x * x;
  return (x * (27 + x2)) / (27 + 9 * x2);
}

function polyBlep(t, dt) {
  if (t < dt) { t /= dt; return t + t - t * t - 1; }
  if (t > 1 - dt) { t = (t - 1) / dt; return t * t + t + t + 1; }
  return 0;
}

const fin = (x, d) => (typeof x === 'number' && Number.isFinite(x) ? x : d);

/** RBJ biquad coefficient helper -> [b0,b1,b2,a1,a2] (a0-normalised) */
function biquad(type, f, q, fs) {
  const w = (TWO_PI * Math.min(f, fs * 0.49)) / fs;
  const cw = Math.cos(w), sw = Math.sin(w), al = sw / (2 * q);
  let b0, b1, b2;
  if (type === 'lp') { b0 = (1 - cw) / 2; b1 = 1 - cw; b2 = b0; }
  else if (type === 'hp') { b0 = (1 + cw) / 2; b1 = -(1 + cw); b2 = b0; }
  else { b0 = al; b1 = 0; b2 = -al; } // band-pass, 0 dB peak
  const a0 = 1 + al;
  return new Float64Array([b0 / a0, b1 / a0, b2 / a0, (-2 * cw) / a0, (1 - al) / a0]);
}

/**
 * Pure acid-track renderer.
 */
export class AcidDSP {
  /** @param {number} sampleRate */
  constructor(sampleRate = 48000) {
    const fs = (this.fs = sampleRate);
    const fs2 = (this.fs2 = sampleRate * 2);

    // ---------- parameters (normalised targets + smoothed) ----------
    this.target = new Float64Array(NP);
    this.cur = new Float64Array(NP);
    for (const id of AUDIO_PARAM_IDS) this.target[IX[id]] = this.cur[IX[id]] = PARAM_BY_ID[id].def;
    this.target[I_VOL] = this.cur[I_VOL] = 0.8;
    this.kSmooth = 1 - Math.exp(-CTRL_BLOCK / (0.025 * fs));
    this.bpm = 126;
    this.swing = 0;

    // derived control values (updated per sub-block)
    this.cutLog = 8; this.k = 3; this.envOct = 3; this.envOff = 0.5; this.accAmt = 0.6;
    this.wave = 0; this.dg = 1; this.dBias = 0; this.dComp = 1; this.dToneC = 0.5;
    this.crush = 0; this.delayWet = 0.2; this.delayFb = 0.4; this.revWet = 0.1;
    this.drumGain = 0.8; this.duckDepth = 0.3; this.vol = 0.8; this.voiceGain = 1;
    this.fenvCoef = 0.999; this.fenvCoefAcc = 0.999; this.resComp = 1;

    // ---------- patterns (double-buffered typed arrays) ----------
    const mkPat = () => ({ length: 16, note: new Float64Array(MAX_STEPS), gate: new Uint8Array(MAX_STEPS), accent: new Uint8Array(MAX_STEPS), slide: new Uint8Array(MAX_STEPS) });
    const mkDrm = () => ({ length: 16, kick: new Float64Array(MAX_STEPS), clap: new Float64Array(MAX_STEPS), closedHat: new Float64Array(MAX_STEPS), openHat: new Float64Array(MAX_STEPS) });
    this.pat = mkPat(); this.patQ = mkPat(); this.patPending = false;
    this.drm = mkDrm(); this.drmQ = mkDrm(); this.drmPending = false;
    this._copyPattern(DEFAULT_PATTERN, this.pat);
    this._copyDrums(DEFAULT_DRUMS, this.drm);

    // ---------- sequencer ----------
    this.running = false;
    this.globalStep = -1;
    this.stepInBar = 0;
    this.bar = 0;
    this.stepElapsed = 0;
    this.stepDur = 1;
    this.gateOffAt = -1;
    this.gateLen = 0.55;

    // ---------- events ----------
    this.evCount = 0;
    this.evKind = new Uint8Array(MAX_EVENTS);
    this.evFrame = new Int32Array(MAX_EVENTS);
    this.evStep = new Int32Array(MAX_EVENTS);
    this.evBar = new Int32Array(MAX_EVENTS);
    this.evNote = new Float32Array(MAX_EVENTS);
    this.evGate = new Uint8Array(MAX_EVENTS);
    this.evAccent = new Uint8Array(MAX_EVENTS);
    this.evSlide = new Uint8Array(MAX_EVENTS);

    // ---------- voice ----------
    this.phase = 0;
    this.pitch = 36; this.pitchTarget = 36;
    this.slideCoef = 1 - Math.exp(-1 / (0.03 * fs2));
    this.voiceGate = false;
    this.slideHeld = false;
    this.accentActive = false;
    this.fenv = 0;
    this.fenvC = 0.999;
    this.accLevel = 0;
    this.accLevelCoef = Math.exp(-1 / (0.35 * fs2));
    this.vca = 0;
    this.vcaAtt = 1 - Math.exp(-1 / (0.0015 * fs2));
    this.vcaRel = 1 - Math.exp(-1 / (0.006 * fs2));
    this.ampSlow = 1;
    this.ampSlowCoef = Math.exp(-1 / (2.5 * fs2));
    this.accGain = 1;
    this.accGainC = 1 - Math.exp(-1 / (0.003 * fs2));
    this.triggerCount = 0;
    // ladder states
    this.s1 = 0; this.s2 = 0; this.s3 = 0; this.s4 = 0; this.sh = 0;
    this.ghp = Math.tan((Math.PI * 90) / fs2); // feedback high-pass (303-ish)
    this.Ghp = this.ghp / (1 + this.ghp);
    this.bhp = 1 / (1 + this.ghp);
    // drive tone LP state, decimator biquads (2x -> 1x)
    this.toneS = 0;
    this.dec1 = biquad('lp', Math.min(0.21 * fs2, 21000), 0.5412, fs2);
    this.dec2 = biquad('lp', Math.min(0.21 * fs2, 21000), 1.3066, fs2);
    this.d1z1 = 0; this.d1z2 = 0; this.d2z1 = 0; this.d2z2 = 0;
    // voice DC blocker (base rate)
    this.dcR = Math.exp((-TWO_PI * 25) / fs);
    this.dcX = 0; this.dcY = 0;

    // ---------- crusher ----------
    this.crPhase = 0; this.crHeld = 0;

    // ---------- ducking ----------
    this.duckT = 0; this.duck = 0;
    this.duckTC = Math.exp(-1 / (0.11 * fs));
    this.duckAC = 1 - Math.exp(-1 / (0.004 * fs));

    // ---------- noise ----------
    this.rng = 0x9e3779b9 | 0;

    // ---------- drums ----------
    this.kPhase = 0; this.kEnv = 0; this.kPEnv = 0; this.kClick = 0; this.kVel = 0;
    this.kEnvC = Math.exp(-1 / (0.24 * fs));
    this.kPEnvC = Math.exp(-1 / (0.028 * fs));
    this.kClickC = Math.exp(-1 / (0.0018 * fs));
    this.kAtk = 0; this.kAtkC = 1 - Math.exp(-1 / (0.0004 * fs));
    this.cT = 1e9; this.cBurst = 0; this.cTail = 0; this.cVel = 0;
    this.cBurstLen = Math.round(0.0095 * fs);
    this.cBurstC = Math.exp(-1 / (0.0028 * fs));
    this.cTailC = Math.exp(-1 / (0.075 * fs));
    this.cBP = biquad('bp', 1150, 1.3, fs);
    this.cHP = biquad('hp', 600, 0.7, fs);
    this.cz = new Float64Array(4);
    this.hPh = new Float64Array(6);
    this.hInc = new Float64Array([205.3, 304.4, 369.6, 522.7, 540.0, 800.0].map((f) => (f * 1.47) / fs));
    this.chEnv = 0; this.ohEnv = 0; this.chVel = 0; this.ohVel = 0;
    this.chC = Math.exp(-1 / (0.022 * fs));
    this.ohC = Math.exp(-1 / (0.16 * fs));
    this.hHP = biquad('hp', 7000, 0.8, fs);
    this.hBP = biquad('bp', 10000, 0.9, fs);
    this.hz = new Float64Array(4);

    // ---------- delay (ping-pong, dotted 8th) ----------
    this.dlN = Math.ceil(fs * 1.6) + 8;
    this.dlL = new Float32Array(this.dlN);
    this.dlR = new Float32Array(this.dlN);
    this.dlW = 0;
    this.dlTime = this._delayTarget();
    this.dlLpL = 0; this.dlLpR = 0; this.dlHpL = 0; this.dlHpR = 0;
    this.dlLpC = 1 - Math.exp((-TWO_PI * 3200) / fs);
    this.dlHpC = 1 - Math.exp((-TWO_PI * 180) / fs);
    this.dlTimeC = 1 - Math.exp(-CTRL_BLOCK / (0.15 * fs));

    // ---------- reverb (4-line FDN + 2 input allpasses) ----------
    const sc = fs / 48000;
    this.rvLen = [1777, 1999, 2297, 2593].map((n) => Math.max(16, Math.round(n * sc)));
    this.rvBuf = this.rvLen.map((n) => new Float32Array(n));
    this.rvP = new Int32Array(4);
    this.rvLp = new Float64Array(4);
    const rt60 = 1.5;
    this.rvG = new Float64Array(this.rvLen.map((n) => Math.pow(10, (-3 * n) / (rt60 * fs))));
    this.rvDampC = 1 - Math.exp((-TWO_PI * 5000) / fs);
    this.apLen = [Math.round(142 * sc) + 1, Math.round(379 * sc) + 1];
    this.apBuf = this.apLen.map((n) => new Float32Array(n));
    this.apP = new Int32Array(2);
    this.rvHp = 0;
    this.rvHpC = 1 - Math.exp((-TWO_PI * 220) / fs);
    this.rvPreN = Math.round(0.012 * fs) + 1;
    this.rvPre = new Float32Array(this.rvPreN);
    this.rvPreP = 0;

    // ---------- master ----------
    this.limEnv = 0;
    this.limAtt = 1 - Math.exp(-1 / (0.0008 * fs));
    this.limRel = 1 - Math.exp(-1 / (0.14 * fs));
    this.limThr = 0.72;
    this.volS = 0.8;

    this.filterIn = 0.6;
    this.kMax = 6.2;
    this.ctrlCount = 0;
    this._updateControl(true);
  }

  // ======================================================================
  // public control API
  // ======================================================================

  /** Set a normalised audio param (ids from params.js, plus 'volume'). Unknown ids ignored. */
  setParam(id, norm) {
    const i = IX[id];
    if (i === undefined) return;
    const v = Number(norm);
    if (!Number.isFinite(v)) return;
    this.target[i] = clamp01(v);
  }

  /** Set several normalised params at once. */
  setParams(obj) {
    if (!obj) return;
    for (const id in obj) this.setParam(id, obj[id]);
  }

  /** Snap smoothed values to their targets (used by tests / offline renders). */
  snapParams() {
    this.cur.set(this.target);
    this._updateControl(true);
  }

  setTempo(bpm) {
    const v = Number(bpm);
    if (Number.isFinite(v)) this.bpm = Math.min(200, Math.max(60, v));
  }

  setSwing(amount) {
    const v = Number(amount);
    if (Number.isFinite(v)) this.swing = clamp01(v);
  }

  setVolume(norm) { this.setParam('volume', norm); }

  /** Queue a pattern; applied at the next bar boundary (immediately if stopped). */
  setPattern(p) {
    if (!p || !Array.isArray(p.steps)) return;
    if (this.running) { this._copyPattern(p, this.patQ); this.patPending = true; }
    else { this._copyPattern(p, this.pat); this.patPending = false; }
  }

  /** Queue a drum pattern; same rule as setPattern. */
  setDrumPattern(d) {
    if (!d) return;
    if (this.running) { this._copyDrums(d, this.drmQ); this.drmPending = true; }
    else { this._copyDrums(d, this.drm); this.drmPending = false; }
  }

  /** Restart transport at step 0 / bar 0. */
  start() {
    this.running = true;
    this.globalStep = -1;
    this.bar = 0;
    this.stepElapsed = 0;
    this.stepDur = 0; // forces step 0 on the next frame
    this.gateOffAt = -1;
    this.slideHeld = false;
  }

  /** Stop transport; voice releases, FX tails ring out. */
  stop() {
    this.running = false;
    this.voiceGate = false;
    this.slideHeld = false;
    this.gateOffAt = -1;
  }

  /** Dispatch a message object (the worklet port protocol). */
  handleMessage(m) {
    if (!m || typeof m !== 'object') return;
    switch (m.type) {
      case 'param': this.setParam(m.id, m.value); break;
      case 'params': this.setParams(m.values); break;
      case 'tempo': this.setTempo(m.bpm); break;
      case 'swing': this.setSwing(m.amount); break;
      case 'volume': this.setVolume(m.value); break;
      case 'pattern': this.setPattern(m.pattern); break;
      case 'drums': this.setDrumPattern(m.drums); break;
      case 'start': this.start(); break;
      case 'stop': this.stop(); break;
      default: break;
    }
  }

  // ======================================================================
  // internals
  // ======================================================================

  _copyPattern(p, dst) {
    const steps = p.steps;
    const len = Math.max(1, Math.min(MAX_STEPS, Math.floor(fin(p.length, steps.length) || steps.length || 16)));
    dst.length = len;
    for (let i = 0; i < len; i++) {
      const s = steps[i % Math.max(1, steps.length)] || {};
      dst.note[i] = Math.min(108, Math.max(12, fin(s.note, 36)));
      dst.gate[i] = s.gate ? 1 : 0;
      dst.accent[i] = s.accent ? 1 : 0;
      dst.slide[i] = s.slide ? 1 : 0;
    }
  }

  _copyDrums(d, dst) {
    const len = Math.max(1, Math.min(MAX_STEPS, Math.floor(fin(d.length, 16))));
    dst.length = len;
    for (const k of ['kick', 'clap', 'closedHat', 'openHat']) {
      const src = Array.isArray(d[k]) || ArrayBuffer.isView(d[k]) ? d[k] : null;
      const out = dst[k];
      for (let i = 0; i < len; i++) out[i] = src ? clamp01(fin(Number(src[i]), 0)) : 0;
    }
  }

  _delayTarget() {
    return Math.min(this.dlN - 4, (3 * this.fs * 60) / (this.bpm * 4)); // dotted 8th
  }

  _noise() {
    let x = this.rng;
    x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
    this.rng = x;
    return (x | 0) / 2147483648;
  }

  /** smooth params and recompute derived coefficients (once per CTRL_BLOCK) */
  _updateControl(snap) {
    const c = this.cur, t = this.target;
    if (!snap) {
      const k = this.kSmooth;
      for (let i = 0; i < NP; i++) c[i] += (t[i] - c[i]) * k;
    }
    const fs2 = this.fs2;
    this.cutLog = Math.log2(toValue('cutoff', c[I_CUT]));
    const r = c[I_RES];
    this.k = r < RES_KNEE ? 4 * Math.pow(r / RES_KNEE, 1.1) : 4 + ((r - RES_KNEE) / (1 - RES_KNEE)) * (this.kMax - 4);
    const e = c[I_ENV];
    this.envOct = 5.5 * e;
    this.envOff = 0.9 * e;
    const decSec = toValue('decay', c[I_DEC]);
    const tau = decSec * 0.6;
    this.fenvCoef = Math.exp(-1 / (tau * fs2));
    this.accAmt = c[I_ACC];
    const tauA = tau + (Math.min(tau, 0.09) - tau) * this.accAmt;
    this.fenvCoefAcc = Math.exp(-1 / (tauA * fs2));
    this.wave = c[I_WAVE];
    // drive: 0..30 dB pre-gain, asymmetric bias, level compensation, tone
    const d = c[I_DRIVE];
    this.dg = Math.pow(10, (d * 30) / 20);
    this.dBias = 0.35 * d;
    const ref = 0.32;
    this.dComp = ref / Math.max(1e-6, sat(this.dg * ref + this.dBias) - sat(this.dBias)) * driveCorr(d);
    this.dToneC = 1 - Math.exp((-TWO_PI * (16000 - 9500 * d)) / fs2);
    this.crush = c[I_CRUSH];
    this.delayFb = toValue('delayFb', c[I_DFB]);
    const fb = this.delayFb;
    this.delayWet = 0.7 * c[I_DMIX] * Math.sqrt(1 - 0.9 * fb * fb);
    this.revWet = 1.0 * c[I_RMIX];
    const dl = c[I_DRUM];
    this.drumGain = 1.25 * Math.pow(dl, 1.3);
    this.duckDepth = 0.45 * Math.min(1, dl * 1.5);
    this.vol = c[I_VOL];
    // voice output compensation: resonance thins / peaks, low cutoff dulls
    this.resComp = 1 + 0.3 * r * Math.sqrt(r);
    const cn = c[I_CUT];
    const ic = 1 - cn, ic2 = ic * ic, ic8 = ic2 * ic2 * ic2 * ic2;
    this.voiceGain = VOICE_GAIN * this.resComp * (1 + (0.9 * ic2 + 1.2 * ic8) * (1 - 0.6 * e));
    const dt = this._delayTarget();
    if (snap) this.dlTime = dt; else this.dlTime += (dt - this.dlTime) * this.dlTimeC;
  }

  _emit(kind, frame) {
    const n = this.evCount;
    if (n >= MAX_EVENTS) return;
    const p = this.pat, i = this.stepInBar % p.length;
    this.evKind[n] = kind;
    this.evFrame[n] = frame;
    this.evStep[n] = this.stepInBar;
    this.evBar[n] = this.bar;
    this.evNote[n] = p.note[i];
    this.evGate[n] = p.gate[i];
    this.evAccent[n] = p.accent[i];
    this.evSlide[n] = p.slide[i];
    this.evCount = n + 1;
  }

  _advanceStep(frame) {
    this.globalStep++;
    const sib = (this.stepInBar = this.globalStep % BAR_STEPS);
    const base = (this.fs * 60) / (this.bpm * 4);
    const sw = this.swing * 0.33;
    this.stepDur = base * ((sib & 1) === 0 ? 1 + sw : 1 - sw);
    if (sib === 0) {
      this.bar = Math.floor(this.globalStep / BAR_STEPS);
      if (this.patPending) { const t = this.pat; this.pat = this.patQ; this.patQ = t; this.patPending = false; }
      if (this.drmPending) { const t = this.drm; this.drm = this.drmQ; this.drmQ = t; this.drmPending = false; }
      this._emit(EV_BAR, frame);
    }
    // ---- acid voice
    const p = this.pat, i = sib % p.length;
    if (p.gate[i]) {
      const note = p.note[i], acc = p.accent[i] === 1;
      if (this.slideHeld && this.voiceGate) {
        this.pitchTarget = note; // glide, no retrigger
        this.accentActive = acc;
      } else {
        this.pitch = this.pitchTarget = note;
        this.fenv = 1;
        this.accentActive = acc;
        this.fenvC = acc ? this.fenvCoefAcc : this.fenvCoef;
        if (acc) this.accLevel = Math.min(1.5, this.accLevel * 0.8 + 0.6);
        this.ampSlow = 1;
        this.triggerCount++;
      }
      this.voiceGate = true;
      this.slideHeld = p.slide[i] === 1;
      this.gateOffAt = this.slideHeld ? -1 : this.stepDur * this.gateLen;
    } else {
      this.voiceGate = false;
      this.slideHeld = false;
      this.gateOffAt = -1;
    }
    // ---- drums
    const d = this.drm, j = sib % d.length;
    const kv = d.kick[j], cv = d.clap[j], chv = d.closedHat[j], ohv = d.openHat[j];
    if (kv > 0) {
      this.kVel = kv; this.kEnv = 1; this.kPEnv = 1; this.kClick = 1; this.kAtk = 0; this.kPhase = 0.0;
      this.duckT = Math.max(this.duckT, kv);
    }
    if (cv > 0) { this.cVel = cv; this.cT = 0; this.cBurst = 1; this.cTail = 0; }
    if (chv > 0) { this.chVel = chv; this.chEnv = 1; this.ohEnv = 0; }
    if (ohv > 0) { this.ohVel = ohv; this.ohEnv = 1; }
    this._emit(EV_STEP, frame);
  }

  _resetVoice() {
    this.s1 = this.s2 = this.s3 = this.s4 = this.sh = 0;
    this.toneS = 0; this.d1z1 = this.d1z2 = this.d2z1 = this.d2z2 = 0;
    this.dcX = this.dcY = 0;
  }

  _resetFx() {
    this.dlL.fill(0); this.dlR.fill(0);
    this.dlLpL = this.dlLpR = this.dlHpL = this.dlHpR = 0;
    for (const b of this.rvBuf) b.fill(0);
    for (const b of this.apBuf) b.fill(0);
    this.rvPre.fill(0);
    this.rvLp.fill(0); this.rvHp = 0;
    this.cz.fill(0); this.hz.fill(0);
    this.limEnv = 0;
  }

  /**
   * Render nFrames of stereo audio. Events (step/bar) produced during this
   * call are available afterwards in ev* arrays [0, evCount).
   * @param {Float32Array} outL
   * @param {Float32Array} outR
   * @param {number} nFrames
   * @returns {number} number of events collected
   */
  process(outL, outR, nFrames) {
    this.evCount = 0;
    const fs = this.fs;
    for (let f = 0; f < nFrames; f++) {
      if (this.ctrlCount <= 0) { this._updateControl(false); this.ctrlCount = CTRL_BLOCK; }
      this.ctrlCount--;

      // ---------------- sequencer ----------------
      if (this.running) {
        if (this.stepElapsed >= this.stepDur) {
          this.stepElapsed -= this.stepDur;
          if (this.stepElapsed < 0 || this.stepDur === 0) this.stepElapsed = 0;
          this._advanceStep(f);
        }
        if (this.gateOffAt >= 0 && this.stepElapsed >= this.gateOffAt) {
          this.voiceGate = false;
          this.gateOffAt = -1;
        }
        this.stepElapsed += 1;
      }

      // ---------------- acid voice @ 2x ----------------
      let vout = 0;
      {
        const fs2 = this.fs2;
        const k = this.k;
        const comp = 1 + 0.3 * k;
        const wave = this.wave;
        const accA = this.accAmt;
        const gTarget = this.voiceGate ? 1 : 0;
        const accTarget = this.accentActive ? 1 + 0.9 * accA : 1;
        let y = 0;
        for (let o = 0; o < 2; o++) {
          // pitch / slide
          this.pitch += (this.pitchTarget - this.pitch) * this.slideCoef;
          let fr = 440 * Math.exp(((this.pitch - 69) / 12) * LN2);
          if (fr > 8000) fr = 8000;
          const dt = fr / fs2;
          let ph = this.phase + dt;
          if (ph >= 1) ph -= 1;
          this.phase = ph;
          const saw = 2 * ph - 1 - polyBlep(ph, dt);
          let ph2 = ph + 0.5; if (ph2 >= 1) ph2 -= 1;
          const sq = (ph < 0.5 ? -1 : 1) - polyBlep(ph, dt) + polyBlep(ph2, dt);
          const osc = saw + (0.62 * sq - saw) * wave;

          // envelopes
          this.fenv *= this.fenvC;
          this.accLevel *= this.accLevelCoef;
          this.vca += (gTarget - this.vca) * (gTarget > this.vca ? this.vcaAtt : this.vcaRel);
          this.ampSlow *= this.ampSlowCoef;
          this.accGain += (accTarget - this.accGain) * this.accGainC;

          // cutoff
          let lf = this.cutLog - this.envOff + this.envOct * this.fenv + accA * this.accLevel * this.fenv * 2.2;
          let fc = Math.exp(lf * LN2);
          if (fc < 20) fc = 20;
          const fmax = Math.min(18000, 0.42 * fs2);
          if (fc > fmax) fc = fmax;
          const g = Math.tan((Math.PI * fc) / fs2);
          const G1 = g / (1 + g), b = 1 / (1 + g);
          const G = G1 * G1 * G1 * G1;
          const S = b * (G1 * G1 * G1 * this.s1 + G1 * G1 * this.s2 + G1 * this.s3 + this.s4);
          // feedback path contains a ZDF one-pole high-pass (303-ish bass retention)
          const Ghp = this.Ghp, bhp = this.bhp;
          const x = osc * this.filterIn * comp;
          let u = (x - k * ((1 - Ghp) * S - bhp * this.sh)) / (1 + k * (1 - Ghp) * G);
          u = sat(u);
          let v = (u - this.s1) * G1; let y1 = v + this.s1; this.s1 = y1 + v;
          v = (y1 - this.s2) * G1; let y2 = v + this.s2; this.s2 = y2 + v;
          v = (y2 - this.s3) * G1; let y3 = v + this.s3; this.s3 = y3 + v;
          v = (y3 - this.s4) * G1; const y4 = v + this.s4; this.s4 = y4 + v;
          v = (y4 - this.sh) * Ghp; const lp = v + this.sh; this.sh = lp + v;
          // NaN / blow-up guard (comparisons with NaN are false)
          if (!(this.s4 < 50 && this.s4 > -50 && this.s1 < 50 && this.s1 > -50 && this.sh < 50 && this.sh > -50)) {
            this._resetVoice();
          }

          // VCA, accent, drive
          let a = y4 * this.vca * this.accGain * (0.55 + 0.45 * this.ampSlow) * this.voiceGain;
          a = (sat(a * this.dg + this.dBias) - sat(this.dBias)) * this.dComp;
          this.toneS += (a - this.toneS) * this.dToneC;
          a = this.toneS;

          // decimation filter (2 biquads, DF2T)
          const c1 = this.dec1;
          let yo = c1[0] * a + this.d1z1;
          this.d1z1 = c1[1] * a - c1[3] * yo + this.d1z2;
          this.d1z2 = c1[2] * a - c1[4] * yo;
          const c2 = this.dec2;
          const yo2 = c2[0] * yo + this.d2z1;
          this.d2z1 = c2[1] * yo - c2[3] * yo2 + this.d2z2;
          this.d2z2 = c2[2] * yo - c2[4] * yo2;
          y = yo2;
        }
        if (!(y < 10 && y > -10)) { this._resetVoice(); y = 0; }
        // DC blocker
        const dc = y - this.dcX + this.dcR * this.dcY;
        this.dcX = y; this.dcY = dc;
        vout = dc;
      }

      // ---------------- crusher ----------------
      const cr = this.crush;
      if (cr > 0.002) {
        const ratio = Math.exp(-cr * 4.2 * LN2); // down to ~1/18 sample rate
        this.crPhase += ratio;
        if (this.crPhase >= 1) {
          this.crPhase -= 1;
          const levels = Math.exp((11 - 7.5 * cr) * LN2); // 2^(bits-1), bits 12 -> 4.5
          this.crHeld = Math.round(vout * levels) / levels;
        }
        const mix = cr * 4 > 1 ? 1 : cr * 4;
        vout += (this.crHeld - vout) * mix;
      }

      // ---------------- drums ----------------
      // kick
      let kick = 0;
      if (this.kEnv > 1e-5) {
        const kf = 48 + 150 * this.kPEnv + 300 * this.kClick;
        this.kPhase += kf / fs;
        if (this.kPhase >= 1) this.kPhase -= 1;
        this.kAtk += (1 - this.kAtk) * this.kAtkC;
        const body = Math.sin(TWO_PI * this.kPhase);
        kick = sat(1.7 * body * this.kEnv) * this.kAtk + this._noise() * this.kClick * 0.25;
        kick *= this.kVel;
        this.kEnv *= this.kEnvC; this.kPEnv *= this.kPEnvC; this.kClick *= this.kClickC;
      }
      // clap
      let clap = 0;
      if (this.cT < 0.6 * fs) {
        const t = this.cT;
        if (t > 0 && t < 3 * this.cBurstLen + 1 && t % this.cBurstLen === 0) {
          this.cBurst = 1;
          if (t === 3 * this.cBurstLen) { this.cBurst = 0; this.cTail = 1; }
        }
        const env = this.cBurst + this.cTail * 0.8;
        this.cBurst *= this.cBurstC; this.cTail *= this.cTailC;
        const n = this._noise();
        const cb = this.cBP, z = this.cz;
        let yb = cb[0] * n + z[0];
        z[0] = cb[1] * n - cb[3] * yb + z[1];
        z[1] = cb[2] * n - cb[4] * yb;
        const ch = this.cHP;
        const yh = ch[0] * yb + z[2];
        z[2] = ch[1] * yb - ch[3] * yh + z[3];
        z[3] = ch[2] * yb - ch[4] * yh;
        clap = yh * env * this.cVel * 2.4;
        this.cT++;
      }
      // hats (shared metallic source, two envelopes, closed chokes open)
      let chat = 0, ohat = 0;
      if (this.chEnv > 1e-4 || this.ohEnv > 1e-4) {
        let m = 0;
        const hp = this.hPh, hi = this.hInc;
        for (let q = 0; q < 6; q++) {
          let pq = hp[q] + hi[q]; if (pq >= 1) pq -= 1; hp[q] = pq;
          m += pq < 0.5 ? 1 : -1;
        }
        const src = m * 0.12 + this._noise() * 0.6;
        const hb = this.hHP, z = this.hz;
        let y1 = hb[0] * src + z[0];
        z[0] = hb[1] * src - hb[3] * y1 + z[1];
        z[1] = hb[2] * src - hb[4] * y1;
        const bb = this.hBP;
        const y2 = bb[0] * y1 + z[2];
        z[2] = bb[1] * y1 - bb[3] * y2 + z[3];
        z[3] = bb[2] * y1 - bb[4] * y2;
        const hs = y1 * 0.6 + y2 * 0.9;
        chat = hs * this.chEnv * this.chVel;
        ohat = hs * this.ohEnv * this.ohVel;
        this.chEnv *= this.chC; this.ohEnv *= this.ohC;
      }
      const dg = this.drumGain;
      kick *= 0.78 * dg; clap *= 0.42 * dg; chat *= 0.32 * dg; ohat *= 0.26 * dg;

      // ---------------- sidechain duck ----------------
      this.duckT *= this.duckTC;
      this.duck += (this.duckT - this.duck) * this.duckAC;
      const acid = vout * (1 - this.duckDepth * this.duck);

      // ---------------- delay ----------------
      const N = this.dlN;
      let rp = this.dlW - this.dlTime;
      if (rp < 0) rp += N;
      let ri = rp | 0; const fr = rp - ri; let ri2 = ri + 1; if (ri2 >= N) ri2 = 0;
      const dLo = this.dlL[ri] + (this.dlL[ri2] - this.dlL[ri]) * fr;
      const dRo = this.dlR[ri] + (this.dlR[ri2] - this.dlR[ri]) * fr;
      const fb = this.delayFb;
      let inL = (acid + clap * 0.3) + sat(dRo * fb * 1.1) / 1.1;
      let inR = sat(dLo * fb * 1.1) / 1.1;
      this.dlLpL += (inL - this.dlLpL) * this.dlLpC;
      this.dlHpL += (this.dlLpL - this.dlHpL) * this.dlHpC;
      inL = this.dlLpL - this.dlHpL;
      this.dlLpR += (inR - this.dlLpR) * this.dlLpC;
      this.dlHpR += (this.dlLpR - this.dlHpR) * this.dlHpC;
      inR = this.dlLpR - this.dlHpR;
      if (!(inL < 4 && inL > -4 && inR < 4 && inR > -4)) { inL = 0; inR = 0; this.dlLpL = this.dlLpR = this.dlHpL = this.dlHpR = 0; }
      this.dlL[this.dlW] = inL;
      this.dlR[this.dlW] = inR;
      if (++this.dlW >= N) this.dlW = 0;
      const wetD = this.delayWet;
      const delL = dLo * wetD, delR = dRo * wetD;

      // ---------------- reverb ----------------
      let rin = acid * 0.6 + clap * 0.9 + (chat + ohat) * 0.35 + (delL + delR) * 0.3;
      // pre-delay
      const pp = this.rvPreP;
      const pre = this.rvPre[pp];
      this.rvPre[pp] = rin;
      this.rvPreP = pp + 1 >= this.rvPreN ? 0 : pp + 1;
      this.rvHp += (pre - this.rvHp) * this.rvHpC;
      rin = pre - this.rvHp;
      // diffusers
      for (let q = 0; q < 2; q++) {
        const buf = this.apBuf[q], p = this.apP[q];
        const dd = buf[p];
        const vv = rin - 0.62 * dd;
        buf[p] = vv;
        rin = dd + 0.62 * vv;
        this.apP[q] = p + 1 >= this.apLen[q] ? 0 : p + 1;
      }
      const rb = this.rvBuf, rP = this.rvP, rl = this.rvLp, rg = this.rvG, rdc = this.rvDampC;
      const o0 = rb[0][rP[0]], o1 = rb[1][rP[1]], o2 = rb[2][rP[2]], o3 = rb[3][rP[3]];
      rl[0] += (o0 - rl[0]) * rdc; rl[1] += (o1 - rl[1]) * rdc;
      rl[2] += (o2 - rl[2]) * rdc; rl[3] += (o3 - rl[3]) * rdc;
      const A = rl[0] + rl[1], B = rl[0] - rl[1], C = rl[2] + rl[3], D = rl[2] - rl[3];
      let w0 = rin + 0.5 * (A + C) * rg[0];
      let w1 = rin * 0.9 + 0.5 * (B + D) * rg[1];
      let w2 = -rin * 0.8 + 0.5 * (A - C) * rg[2];
      let w3 = rin * 0.7 + 0.5 * (B - D) * rg[3];
      if (!(w0 < 8 && w0 > -8 && w1 < 8 && w1 > -8 && w2 < 8 && w2 > -8 && w3 < 8 && w3 > -8)) {
        w0 = w1 = w2 = w3 = 0; rl.fill(0);
      }
      rb[0][rP[0]] = w0; rb[1][rP[1]] = w1; rb[2][rP[2]] = w2; rb[3][rP[3]] = w3;
      for (let q = 0; q < 4; q++) { const p = rP[q] + 1; rP[q] = p >= this.rvLen[q] ? 0 : p; }
      const rw = this.revWet;
      const revL = (o0 + o2 * 0.7) * rw * 0.55, revR = (o1 + o3 * 0.7) * rw * 0.55;

      // ---------------- mix + master ----------------
      let L = acid + delL + revL + kick + clap + chat * 0.8 + ohat * 1.15;
      let R = acid + delR + revR + kick + clap + chat * 1.15 + ohat * 0.8;
      const pk = Math.max(L < 0 ? -L : L, R < 0 ? -R : R);
      this.limEnv += (pk - this.limEnv) * (pk > this.limEnv ? this.limAtt : this.limRel);
      if (!(this.limEnv < 1e3)) this.limEnv = 0; // NaN guard
      const lg = this.limEnv > this.limThr ? this.limThr / this.limEnv : 1;
      L = softClip(L * lg); R = softClip(R * lg);
      this.volS += (this.vol - this.volS) * 0.0015;
      L *= this.volS; R *= this.volS;
      if (!(L <= 1 && L >= -1)) { if (L > 1) L = 1; else if (L < -1) L = -1; else { L = 0; this._resetFx(); } }
      if (!(R <= 1 && R >= -1)) { if (R > 1) R = 1; else if (R < -1) R = -1; else { R = 0; this._resetFx(); } }
      outL[f] = L;
      outR[f] = R;
    }
    return this.evCount;
  }
}

/** empirical drive level-correction table (drive 0..1 in 10 steps) */
const DRIVE_CORR = new Float64Array([1.0, 1.026, 1.065, 1.093, 1.083, 1.02, 0.924, 0.834, 0.762, 0.7, 0.646]);
function driveCorr(d) {
  const x = d * 10, i = Math.min(9, Math.floor(x)), t = x - i;
  return DRIVE_CORR[i] + (DRIVE_CORR[i + 1] - DRIVE_CORR[i]) * t;
}

/** soft clip: linear below 0.6, smooth knee to a 0.98 ceiling */
function softClip(x) {
  const ax = x < 0 ? -x : x;
  if (ax <= 0.6) return x;
  const y = 0.6 + 0.38 * sat((ax - 0.6) / 0.38);
  return x < 0 ? -y : y;
}
