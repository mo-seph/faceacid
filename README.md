# FaceAcid

A squelchy acid machine you play with your face. Runs entirely in the browser
(Chrome recommended): a TB-303-style synth with crunchy effects and drums, an
endless acid pattern generator, and camera-based facial expression tracking.
Video is processed locally; nothing leaves the machine.

## Run

```bash
npm start
```

Then open http://localhost:5173 in Chrome and press **Start**. Allow the camera
when asked (free play works without it).

The face-tracking model and MediaPipe runtime live in `vendor/`. If that folder
is missing, fetch them once with `npm run fetch-vendor`.

## The three modes

It starts in **Respond**. With nobody in view the autopilot plays, so it sounds
like free play until someone sits down.

**1 · Free play** — the machine drives itself. The generator writes an endless,
evolving acid line with drums, and the autopilot glides between named sound
scenes with sweeps and builds. *Jump scene*, *New pattern* and *Fill* nudge it.

**2 · Learn** — teach it which face goes with which sound. Three ways to
capture, which can be mixed:

- **Guided session** (about a minute): it calibrates your neutral face, has you
  pull big faces to learn your range, then plays a series of contrasting sounds.
  For each, choose a face and hold it when it says HOLD. It trains automatically
  at the end. Run it again to refine.
- **Mirror**: the sound roams and you act it out continuously.
- **Snapshot (S)**: set the sliders by hand, pull a face, press S.

Training standardises the face features, reduces them to a low-dimensional
"expression space" (PCA; *Latent dims* is the minimum, and it adds dimensions
up to 8 until 90% of your face variance is covered), and fits a smooth regression from
that space to the 17 synth and pattern parameters. The plot shows the learned
faces in the first two dimensions, coloured by filter cutoff.

**3 · Respond** — your face plays the machine. Uses your trained mapping, or a
built-in one (jaw = filter wah, smile = resonance, brows = envelope…) if you
have not trained. Options:

- *Response* — snappy to smooth.
- *Face control* — blend between autopilot and your face.
- *Gestures* — brow flash = fill, head shake = new pattern, mouth pop = filter stab.
- *Autopilot takes over when nobody is there* — it keeps playing between visitors.

## Body posture

With **body** ticked (on by default) it also tracks your upper body with
MediaPipe Pose and adds eight posture features to what the mapper learns from:
side-to-side sway, shoulder tilt, leaning in or out, shrug, and the height and
outward reach of each hand. A guided session then suggests poses as well as
faces, and any mix works — a sound can be a face, a posture, or both.

- Torso features are relative to your resting posture (captured with the
  neutral face) and scaled by shoulder width, so distance to the camera does not matter.
- Hands read as zero when they are down or out of shot.
- The built-in mapping uses it too: right hand up opens the filter, left hand
  adds resonance, arms wide adds reverb and delay, leaning in adds drive.
- Pose runs on alternate video frames; untick **body** if tracking gets slow.
- Profiles saved before body tracking existed still load; their mapping is refitted.

## Different people, glasses

- Each person gets a neutral-face baseline (*Calibrate neutral*, or step one of a
  guided session) and the feature ranges adapt to how big their own expressions are.
- The features lean on mouth, jaw, brows and head pose; eye features, which
  glasses and reflections disturb, are heavily smoothed and nothing else depends on them.
- **Profiles** save a person's calibration and trained mapping in the browser
  (or export/import as a JSON file), so several people can each keep their own.

## Other bits

- Drag any slider to take that parameter over by hand; it locks until you click the lock.
- **● Rec** records the audio output to a `.webm` file.
- Keys: `1` `2` `3` modes · `Space` play/stop · `F` fill · `N` new pattern ·
  `J` jump scene · `C` calibrate · `S` snapshot.

## Code

See [ARCHITECTURE.md](ARCHITECTURE.md). No build step and no runtime
dependencies. `npm test` runs the module tests.
