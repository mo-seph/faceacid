// Central parameter registry. Everything outside the audio engine speaks in
// NORMALISED values (0..1). Only the engine converts to real units via toValue().
//
// target: 'audio'   -> consumed by AcidEngine.setParam()
//         'pattern' -> consumed by AcidGenerator.next()

export const PARAMS = [
  // --- 303 voice ---
  { id: 'cutoff',     label: 'Cutoff',    group: 'synth',   target: 'audio',   min: 60,   max: 6000, curve: 'exp', unit: 'Hz', def: 0.35 },
  { id: 'resonance',  label: 'Reso',      group: 'synth',   target: 'audio',   min: 0,    max: 1,    curve: 'lin', unit: '',   def: 0.7 },
  { id: 'envMod',     label: 'Env Mod',   group: 'synth',   target: 'audio',   min: 0,    max: 1,    curve: 'lin', unit: '',   def: 0.55 },
  { id: 'decay',      label: 'Decay',     group: 'synth',   target: 'audio',   min: 0.03, max: 2.0,  curve: 'exp', unit: 's',  def: 0.4 },
  { id: 'accent',     label: 'Accent',    group: 'synth',   target: 'audio',   min: 0,    max: 1,    curve: 'lin', unit: '',   def: 0.6 },
  { id: 'wave',       label: 'Saw↔Sqr',   group: 'synth',   target: 'audio',   min: 0,    max: 1,    curve: 'lin', unit: '',   def: 0.0 },
  // --- crunchy FX ---
  { id: 'drive',      label: 'Drive',     group: 'fx',      target: 'audio',   min: 0,    max: 1,    curve: 'lin', unit: '',   def: 0.4 },
  { id: 'crush',      label: 'Crush',     group: 'fx',      target: 'audio',   min: 0,    max: 1,    curve: 'lin', unit: '',   def: 0.0 },
  { id: 'delayMix',   label: 'Delay',     group: 'fx',      target: 'audio',   min: 0,    max: 1,    curve: 'lin', unit: '',   def: 0.25 },
  { id: 'delayFb',    label: 'Feedback',  group: 'fx',      target: 'audio',   min: 0,    max: 0.92, curve: 'lin', unit: '',   def: 0.45 },
  { id: 'reverbMix',  label: 'Reverb',    group: 'fx',      target: 'audio',   min: 0,    max: 1,    curve: 'lin', unit: '',   def: 0.15 },
  { id: 'drumLevel',  label: 'Drums',     group: 'fx',      target: 'audio',   min: 0,    max: 1,    curve: 'lin', unit: '',   def: 0.7 },
  // --- pattern generator ---
  { id: 'density',    label: 'Density',   group: 'pattern', target: 'pattern', min: 0,    max: 1,    curve: 'lin', unit: '',   def: 0.7 },
  { id: 'slide',      label: 'Slide',     group: 'pattern', target: 'pattern', min: 0,    max: 1,    curve: 'lin', unit: '',   def: 0.3 },
  { id: 'accentProb', label: 'Accents',   group: 'pattern', target: 'pattern', min: 0,    max: 1,    curve: 'lin', unit: '',   def: 0.35 },
  { id: 'range',      label: 'Range',     group: 'pattern', target: 'pattern', min: 0,    max: 1,    curve: 'lin', unit: '',   def: 0.4 },
  { id: 'chaos',      label: 'Chaos',     group: 'pattern', target: 'pattern', min: 0,    max: 1,    curve: 'lin', unit: '',   def: 0.3 },
];

export const PARAM_IDS = PARAMS.map((p) => p.id);
export const PARAM_BY_ID = Object.fromEntries(PARAMS.map((p) => [p.id, p]));
export const AUDIO_PARAM_IDS = PARAMS.filter((p) => p.target === 'audio').map((p) => p.id);
export const PATTERN_PARAM_IDS = PARAMS.filter((p) => p.target === 'pattern').map((p) => p.id);

export const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);

/** normalised 0..1 -> real-unit value */
export function toValue(id, norm) {
  const p = PARAM_BY_ID[id];
  const n = clamp01(norm);
  if (p.curve === 'exp') return p.min * Math.pow(p.max / p.min, n);
  return p.min + (p.max - p.min) * n;
}

/** real-unit value -> normalised 0..1 */
export function toNorm(id, value) {
  const p = PARAM_BY_ID[id];
  if (p.curve === 'exp') return clamp01(Math.log(value / p.min) / Math.log(p.max / p.min));
  return clamp01((value - p.min) / (p.max - p.min));
}

/** { id: norm } object holding every param at its default */
export function defaultParams() {
  return Object.fromEntries(PARAMS.map((p) => [p.id, p.def]));
}

/** { id: norm } -> Float32Array in PARAM_IDS order (missing ids -> default) */
export function paramsToVector(obj) {
  const v = new Float32Array(PARAMS.length);
  PARAMS.forEach((p, i) => { v[i] = obj[p.id] ?? p.def; });
  return v;
}

/** array-like in PARAM_IDS order -> { id: norm } */
export function vectorToParams(vec) {
  const o = {};
  PARAMS.forEach((p, i) => { o[p.id] = clamp01(vec[i]); });
  return o;
}
