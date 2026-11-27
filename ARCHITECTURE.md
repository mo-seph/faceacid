# FaceAcid — architecture and module contracts

A browser app (Chrome first, no build step, plain ES modules, zero runtime npm
dependencies) served by `node server.js` at http://localhost:5173.

```
camera ─► FaceTracker ─► FeatureExtractor ─► ExpressionMapper ─┐
                                                               ├─► params {id: 0..1} ─► AcidEngine (audio params)
                         Autopilot (free play) ────────────────┘                    └─► AcidGenerator (pattern params)
AcidEngine 'bar' event ─► AcidGenerator.next() ─► engine.setPattern()/setDrumPattern()
```

Shared, already written — **do not change these without a very good reason**:

- `src/params.js` — parameter registry. All cross-module parameter values are
  normalised 0..1, keyed by id (`{cutoff: 0.4, ...}`).
- `src/face/feature-names.js` — the ordered face feature vector.

Rules for every module: ES modules, no dependencies, no bundler, JSDoc on the
public API, no DOM access except where stated. Pure-logic modules must run in
Node 20 and ship `node --test` tests in `test/<module>.test.js`.

## 1. Audio — `src/audio/` (owner: audio agent)

Files: `engine.js` (main thread), `acid-processor.js` (AudioWorkletProcessor),
`dsp.js` (pure DSP core, importable from both the worklet and Node tests).

```js
export class AcidEngine {
  async init()                 // create AudioContext + worklet. Called from a user gesture.
  start() / stop()             // transport. start() resumes the context and restarts at step 0.
  get running()
  get context()                // AudioContext
  setParam(id, norm)           // audio-target params from params.js; unknown ids ignored
  setParams(obj)               // { id: norm }, ignores non-audio ids
  setTempo(bpm)                // 60..200, default 126
  setSwing(amount)             // 0..1 (0 = straight)
  setVolume(norm)              // master, default 0.8
  setPattern(pattern)          // queued; swapped in at the next bar boundary (immediately if stopped)
  setDrumPattern(drums)        // same queuing rule
  on(event, cb) / off(event, cb)
  getAnalyser()                // AnalyserNode on the master output (fftSize 2048)
  getOutputStream()            // MediaStream of the master output (for MediaRecorder)
}
```

Events: `'step'` → `{ step, bar, note, gate, accent, slide }` fired as each
16th-note step starts (best-effort timing for UI); `'bar'` → `{ bar }` fired at
step 0 of each bar. The app answers `'bar'` N by sending the pattern for bar N+1.

The sequencer clock lives **inside the worklet** (sample accurate). Parameter
changes are smoothed in the worklet (no zipper noise) — they arrive at up to 60 Hz.

Pattern format:

```js
{ length: 16,
  steps: [ { note: 36, gate: true, accent: false, slide: false }, ... ] }  // note = MIDI number
```

`slide: true` on step N means: hold step N's gate through into step N+1 and
glide pitch to step N+1's note; step N+1 does not retrigger the envelopes (303 behaviour).
`gate: false` is a rest.

Drum pattern format (velocities 0..1, 0 = no hit):

```js
{ length: 16, kick: [...16], clap: [...16], closedHat: [...16], openHat: [...16] }
```

Sound: a convincing TB-303-style voice — band-limited saw/square (blend by
`wave`), a resonant ladder/diode-style lowpass with nonlinear feedback that
squelches and screams near self-oscillation, filter envelope with `envMod` and
`decay`, accent that boosts level *and* envelope depth and shortens decay
(with accent accumulation if feasible), exponential slide (~60 ms). Then FX:
`drive` (asymmetric overdrive / distortion, level compensated), `crush`
(bit + sample-rate reduction), tempo-synced stereo delay (dotted 8th / ping
pong; `delayMix`, `delayFb`), a small reverb (`reverbMix`), plus 909-ish
synthesised drums (`drumLevel`; kick, clap, closed/open hat) with a touch of
sidechain ducking of the acid line from the kick, and a soft limiter on the
master. Never output NaN/Inf; always stay within ±1.

## 2. Generator — `src/gen/` (owner: generator agent)

Files: `pattern.js`, `autopilot.js`, `rng.js`.

```js
export class AcidGenerator {
  constructor({ seed } = {})
  next(patternParams)   // { density, slide, accentProb, range, chaos } all 0..1
                        // -> { pattern, drums, info: { bar, root, rootName, scale, section } }
  reseed(seed?)         // jump to a fresh idea immediately
  fill()                // make the next bar a fill / variation burst
}
```

`next()` is called once per bar, forever. It must sound like an *evolving* acid
track, not random notes: motif-based 16-step lines in minor / phrygian /
blues-ish scales, repetition with mutation (amount ← `chaos`), 4/8/16-bar
phrase structure, occasional transpositions and key changes, octave jumps
(amount ← `range`), rests (← `density`), slides and accents (← `slide`,
`accentProb`). Low chaos = locked hypnotic groove; high chaos = restless.
Drums follow the phrase structure (four-on-the-floor base, hats, claps on 2/4,
fills at phrase ends, breakdown bars with no kick now and then).

```js
export class Autopilot {
  constructor({ seed } = {})
  step(dtSeconds)       // -> { id: norm } for EVERY id in params.js PARAM_IDS
  jump()                // move to a new scene now
  get sceneName()
}
export const SCENES     // [{ name, params: { id: norm, ... all PARAM_IDS } }] — 8..10 named,
                        // audibly distinct corners of the parameter space
                        // (e.g. 'Deep', 'Screamer', 'Rubber', 'Crushed', 'Space', ...)
```

Autopilot is the free-play brain: it glides between scenes, layers slow
coupled LFOs / random walks on top, and does musical gestures (long cutoff
sweeps, resonance builds, sudden drops). Output must be continuous (no jumps
larger than ~0.05 per 1/60 s step except deliberate drops), always within 0..1.

## 3. Face — `src/face/` (owner: face agent)

Files: `tracker.js`, `features.js`, `filters.js`; vendored MediaPipe under
`vendor/` fetched by `scripts/fetch-vendor.mjs`.

```js
export class FaceTracker {
  async init({ video })   // <video> element; opens the camera (640x480, user facing), loads the model
  start() / stop()
  on('frame', cb) / off   // cb(frame) once per processed video frame (~30 Hz)
  get ready()
}
// frame = { present: boolean, t: ms,
//           blendshapes: { [arkitName]: 0..1 } | null,
//           pose: { yaw, pitch, roll } radians | null,
//           landmarks: [{x,y,z}] (478, normalised image coords) | null }

export class FeatureExtractor {
  process(frame)          // -> Float32Array(FEATURE_COUNT) calibrated + smoothed, or null if !present
  captureNeutral(ms=1500) // async: averages the next ms of frames as this person's neutral face
  resetCalibration()
  get calibrated()
  getState() / setState(s)   // plain JSON for saving per-person profiles
  on('gesture', cb)       // cb({ type }) with type in: 'browFlash' | 'mouthPop' | 'headShake' | 'nod'
}
```

Uses MediaPipe Face Landmarker (blendshapes + facial transformation matrix),
vendored locally so the app works offline. Must be robust across people and
with glasses: per-person neutral baseline subtraction, adaptive per-feature
range normalisation (robust running percentiles so each person's own maximum
smile maps to ~1), left/right blendshapes merged into symmetric + asymmetry
features, lean on mouth / jaw / brow / head pose more than eye features (which
glasses and reflections degrade), fuse blendshapes with landmark geometry
normalised by face scale where that helps, One-Euro smoothing, and holding
the last value briefly through dropouts.

## 4. Mapper — `src/learn/` (owner: mapper agent)

Files: `mapper.js`, `linalg.js`, `default-map.js`.

```js
export class ExpressionMapper {
  addSample(features, params)   // Float32Array(FEATURE_COUNT), { id: norm }
  get sampleCount()
  clear()
  train({ latentDim = 4 } = {}) // -> { ok, latentDim, explained: number[], error: rms, reason? }
  get trained()
  predict(features)             // -> { params: {id: norm ... all PARAM_IDS}, latent: number[], confidence: 0..1 }
  project(features)             // -> latent number[] (first two dims are used for the 2-D plot)
  sampleLatents()               // -> [{ latent: number[], params }] of the training set, for plotting
  toJSON() / static fromJSON(o)
}
export function defaultMap(features) // hand-designed mapping -> { id: norm } for all PARAM_IDS
```

Learning: standardise features → PCA to a low-dimensional face latent space →
smooth nonlinear regression (e.g. RBF kernel ridge / Nadaraya-Watson blended
with a ridge-linear trend) from latent → the parameter vector (optionally PCA
on the parameter side too). Must behave sensibly with as few as ~20 samples
from 3–4 distinct poses and with thousands of continuous samples (subsample /
cluster to cap cost; `predict` must take well under 1 ms). Extrapolates
gracefully (confidence falls with distance from training data; outputs stay
in 0..1, never NaN). `defaultMap` gives an instantly playable mapping with no
training (jaw → cutoff, smile → resonance, brows → envMod, etc.).

## 4b. Body — `src/body/`, `src/inputs.js`

`FaceTracker.enableBody()` loads MediaPipe Pose Landmarker (lite) and adds
`frame.body = { landmarks, t } | null` to each frame (33 landmarks,
un-mirrored, with `visibility`; detected on alternate frames).
`BodyExtractor.process(frame.body, t, aspect)` returns
`Float32Array(BODY_COUNT)` in the order of `body-feature-names.js`, or null.
The mapper's input is the concatenation described by `src/inputs.js`
(`INPUT_COUNT` = face features then body features); vectors holding only the
face part are zero-padded, so face-only profiles and body-off sessions work.
`defaultBodyMap(params, bodyFeatures)` layers a built-in body mapping on `defaultMap`.

## 5. App — `index.html`, `src/main.js`, `src/ui/` (owner: main thread)

Modes (free / learn / respond), wiring, profiles, visuals.
