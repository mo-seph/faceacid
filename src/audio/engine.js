// FaceAcid — AcidEngine (main thread). Owns the AudioContext, the acid
// AudioWorklet (sequencer + synth + FX all inside the worklet), an analyser
// and a MediaStream tap of the master output.
//
// Parameters are passed to the worklet NORMALISED (0..1); the DSP converts
// them with toValue() from params.js and smooths them per sample block.

import { AUDIO_PARAM_IDS, clamp01 } from '../params.js';

const AUDIO_SET = new Set(AUDIO_PARAM_IDS);

/**
 * @typedef {{ note: number, gate: boolean, accent: boolean, slide: boolean }} AcidStep
 * @typedef {{ length: number, steps: AcidStep[] }} AcidPattern
 * @typedef {{ length: number, kick: number[], clap: number[], closedHat: number[], openHat: number[] }} DrumPattern
 * @typedef {{ step: number, bar: number, note: number, gate: boolean, accent: boolean, slide: boolean, time: number }} StepEvent
 * @typedef {{ bar: number, time: number }} BarEvent
 */

export class AcidEngine {
  constructor() {
    /** @type {AudioContext|null} */
    this._ctx = null;
    /** @type {AudioWorkletNode|null} */
    this._node = null;
    this._analyser = null;
    this._streamDest = null;
    this._initPromise = null;
    this._running = false;
    this._listeners = new Map();
    // state mirrored so calls made before init() are applied once ready
    this._params = {};
    this._tempo = 126;
    this._swing = 0;
    this._volume = 0.8;
    this._pattern = null;
    this._drums = null;
  }

  /**
   * Create the AudioContext and the worklet. Call once from a user gesture;
   * repeated calls return the same promise.
   * @returns {Promise<void>}
   */
  init() {
    if (this._initPromise) return this._initPromise;
    this._initPromise = (async () => {
      const Ctx = globalThis.AudioContext || globalThis.webkitAudioContext;
      const ctx = new Ctx({ latencyHint: 'interactive' });
      this._ctx = ctx;
      // resume early while we are still inside the user gesture
      if (ctx.state === 'suspended') ctx.resume().catch(() => {});
      await ctx.audioWorklet.addModule(new URL('./acid-processor.js', import.meta.url));
      const node = new AudioWorkletNode(ctx, 'acid-processor', {
        numberOfInputs: 0,
        numberOfOutputs: 1,
        outputChannelCount: [2],
      });
      this._node = node;
      node.port.onmessage = (e) => this._onMessage(e.data);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 2048;
      analyser.smoothingTimeConstant = 0.7;
      this._analyser = analyser;
      this._streamDest = ctx.createMediaStreamDestination();
      node.connect(analyser);
      analyser.connect(ctx.destination);
      node.connect(this._streamDest);
      // flush state set before init
      this._post({ type: 'params', values: this._params });
      this._post({ type: 'tempo', bpm: this._tempo });
      this._post({ type: 'swing', amount: this._swing });
      this._post({ type: 'volume', value: this._volume });
      if (this._pattern) this._post({ type: 'pattern', pattern: this._pattern });
      if (this._drums) this._post({ type: 'drums', drums: this._drums });
      if (this._running) this._post({ type: 'start' });
    })();
    return this._initPromise;
  }

  /**
   * Start the transport at step 0 (resumes the context). Plays a built-in
   * default pattern if none was set. Initialises lazily if needed.
   * @returns {Promise<void>}
   */
  async start() {
    this._running = true;
    if (!this._node) { await this.init(); return; } // init() posts 'start'
    if (this._ctx.state !== 'running') await this._ctx.resume().catch(() => {});
    this._post({ type: 'start' });
  }

  /** Stop the transport (FX tails ring out). */
  stop() {
    this._running = false;
    this._post({ type: 'stop' });
  }

  /** @returns {boolean} */
  get running() { return this._running; }

  /** @returns {AudioContext|null} */
  get context() { return this._ctx; }

  /**
   * @param {string} id audio-target param id from params.js (others ignored)
   * @param {number} norm 0..1
   */
  setParam(id, norm) {
    if (!AUDIO_SET.has(id)) return;
    const v = Number(norm);
    if (!Number.isFinite(v)) return;
    this._params[id] = clamp01(v);
    this._post({ type: 'param', id, value: this._params[id] });
  }

  /** @param {Record<string, number>} obj { id: norm }, non-audio ids ignored */
  setParams(obj) {
    if (!obj) return;
    const values = {};
    let any = false;
    for (const id in obj) {
      if (!AUDIO_SET.has(id)) continue;
      const v = Number(obj[id]);
      if (!Number.isFinite(v)) continue;
      values[id] = this._params[id] = clamp01(v);
      any = true;
    }
    if (any) this._post({ type: 'params', values });
  }

  /** @param {number} bpm 60..200 (default 126) */
  setTempo(bpm) {
    const v = Number(bpm);
    if (!Number.isFinite(v)) return;
    this._tempo = Math.min(200, Math.max(60, v));
    this._post({ type: 'tempo', bpm: this._tempo });
  }

  /** @param {number} amount 0..1, 0 = straight 16ths */
  setSwing(amount) {
    const v = Number(amount);
    if (!Number.isFinite(v)) return;
    this._swing = clamp01(v);
    this._post({ type: 'swing', amount: this._swing });
  }

  /** @param {number} norm master volume 0..1 (default 0.8), applied after the limiter */
  setVolume(norm) {
    const v = Number(norm);
    if (!Number.isFinite(v)) return;
    this._volume = clamp01(v);
    this._post({ type: 'volume', value: this._volume });
  }

  /** Queue a pattern; swapped in at the next bar boundary (immediately if stopped). @param {AcidPattern} pattern */
  setPattern(pattern) {
    if (!pattern || !Array.isArray(pattern.steps)) return;
    this._pattern = pattern;
    this._post({ type: 'pattern', pattern });
  }

  /** Queue a drum pattern (same rule as setPattern). @param {DrumPattern} drums */
  setDrumPattern(drums) {
    if (!drums) return;
    this._drums = drums;
    this._post({ type: 'drums', drums });
  }

  /**
   * @param {'step'|'bar'} event
   * @param {(e: StepEvent|BarEvent) => void} cb
   */
  on(event, cb) {
    if (!this._listeners.has(event)) this._listeners.set(event, new Set());
    this._listeners.get(event).add(cb);
  }

  off(event, cb) {
    const s = this._listeners.get(event);
    if (s) s.delete(cb);
  }

  /** @returns {AnalyserNode|null} analyser on the master output (fftSize 2048) */
  getAnalyser() { return this._analyser; }

  /** @returns {MediaStream|null} master output stream (for MediaRecorder) */
  getOutputStream() { return this._streamDest ? this._streamDest.stream : null; }

  // ---------------------------------------------------------------------

  _post(msg) {
    if (this._node) this._node.port.postMessage(msg);
  }

  _onMessage(m) {
    if (!m || (m.type !== 'step' && m.type !== 'bar')) return;
    const s = this._listeners.get(m.type);
    if (!s || s.size === 0) return;
    const { type, ...payload } = m;
    for (const cb of [...s]) {
      try { cb(payload); } catch (err) { console.error('[AcidEngine] listener error', err); }
    }
  }
}
