// FaceAcid — app wiring: modes, learn flow, profiles, visuals.
import { PARAMS, PARAM_IDS, PATTERN_PARAM_IDS, defaultParams, toValue, clamp01 } from './params.js';
import { INPUTS, INPUT_COUNT, FACE_COUNT } from './inputs.js';
import { BodyExtractor, defaultBodyMap } from './body/body-features.js';
import { AcidEngine } from './audio/engine.js';
import { AcidGenerator } from './gen/pattern.js';
import { Autopilot, SCENES } from './gen/autopilot.js';
import { FeatureExtractor } from './face/features.js';
import { ExpressionMapper } from './learn/mapper.js';
import { defaultMap } from './learn/default-map.js';
import { drawPattern, drawScope, drawMesh, drawLatent, noteName } from './ui/views.js';

const $ = (sel) => document.querySelector(sel);
const PROFILE_KEY = 'faceacid.profiles.v1';

// Faces suggested during a guided session, so the poses end up distinct.
const FACE_HINTS = [
  'mouth wide open, like a shout',
  'the biggest grin you have',
  'eyebrows right up, surprised',
  'scowl — brows down, nose wrinkled',
  'kiss / pucker',
  'head tilted to one shoulder',
  'head tilted to the other shoulder',
  'jaw dropped and brows up together',
  'grin with your head turned to the side',
  'an “ooh” with your chin down',
];
// Offered on alternate steps when body tracking is on.
const BODY_HINTS = [
  'one hand high in the air',
  'both hands up',
  'lean right in to the camera',
  'arms spread wide',
  'shrug your shoulders up to your ears',
  'lean back, away from the screen',
  'sway over to one side',
  'the other hand up, with a grin',
  'tilt your shoulders like a see-saw',
  'hands up and mouth wide open',
];

// ---------------------------------------------------------------- state
const engine = new AcidEngine();
const generator = new AcidGenerator();
const autopilot = new Autopilot();
const extractor = new FeatureExtractor();
const body = new BodyExtractor();
let mapper = new ExpressionMapper();
let tracker = null;

const S = {
  mode: 'respond', // starts here: with nobody in view the autopilot plays, so it still sounds like free play
  started: false,
  cur: defaultParams(),
  target: defaultParams(),
  auto: defaultParams(),
  locked: new Set(),
  autopilotOn: true,
  // face
  features: null,
  featT: -1e9,
  landmarks: null,
  bodyLm: null,
  faceSeen: false,
  bodySeen: false,
  // sequencer display
  step: -1,
  playing: null, // { pattern, drums, info } currently sounding
  queued: null, // sent to the engine for the next bar
  // respond
  latent: null,
  trail: [],
  confidence: 0,
  stab: 0,
  // learn
  learn: { kind: 'idle', lastSampleT: 0 },
  latentPoints: [],
  latentBounds: [[-1, 1], [-1, 1]],
};

// ---------------------------------------------------------------- UI build
const paramEls = {};
function buildParams() {
  const host = $('#params');
  let group = null;
  const titles = { synth: '303', fx: 'FX + drums', pattern: 'Pattern' };
  for (const p of PARAMS) {
    if (p.group !== group) {
      group = p.group;
      const t = document.createElement('div');
      t.className = 'group-title';
      t.textContent = titles[group] || group;
      host.append(t);
    }
    const row = document.createElement('div');
    row.className = 'param';
    row.innerHTML = `<button class="lock" title="lock / unlock">🔒</button><label>${p.label}</label>
      <input type="range" min="0" max="1" step="0.001" value="${p.def}"><span class="val"></span>`;
    const input = row.querySelector('input');
    input.addEventListener('input', () => {
      S.locked.add(p.id);
      row.classList.add('locked');
      S.cur[p.id] = S.target[p.id] = Number(input.value);
    });
    row.querySelector('.lock').addEventListener('click', () => {
      S.locked.has(p.id) ? S.locked.delete(p.id) : S.locked.add(p.id);
      row.classList.toggle('locked', S.locked.has(p.id));
    });
    host.append(row);
    paramEls[p.id] = { row, input, val: row.querySelector('.val'), last: -1 };
  }
}

function fmt(id, norm) {
  const p = PARAMS.find((q) => q.id === id);
  const v = toValue(id, norm);
  if (p.unit === 'Hz') return v >= 1000 ? (v / 1000).toFixed(1) + 'k' : Math.round(v) + '';
  if (p.unit === 's') return v < 1 ? Math.round(v * 1000) + 'ms' : v.toFixed(1) + 's';
  return Math.round(norm * 100) + '';
}

const featEls = [];
function buildFeatures() {
  const host = $('#features');
  for (const f of INPUTS) {
    if (f.source === 'body' && !host.querySelector('.feat-title')) {
      const t = document.createElement('div');
      t.className = 'feat-title';
      t.textContent = 'Body';
      host.append(t);
    }
    const row = document.createElement('div');
    row.className = 'feat';
    row.innerHTML = `<span>${f.label}</span><div class="track"><div class="fill"></div></div>`;
    host.append(row);
    featEls.push({ fill: row.querySelector('.fill'), bipolar: f.bipolar });
  }
}

let toastTimer = 0;
function toast(msg, ms = 4000) {
  $('#toast').textContent = msg;
  clearTimeout(toastTimer);
  if (ms) toastTimer = setTimeout(() => ($('#toast').textContent = ''), ms);
}

function setPill(el, text, cls = '') {
  el.textContent = text;
  el.className = 'pill ' + cls;
}

// ---------------------------------------------------------------- audio / sequencer
function nextBar() {
  const pp = {};
  for (const id of PATTERN_PARAM_IDS) pp[id] = S.cur[id];
  return generator.next(pp);
}

function queueBar() {
  S.queued = nextBar();
  engine.setPattern(S.queued.pattern);
  engine.setDrumPattern(S.queued.drums);
}

async function startAudio() {
  await engine.init();
  engine.on('step', (e) => { S.step = e.step; });
  engine.on('bar', () => {
    // The bar that just started is the one we queued last time round.
    if (S.queued) S.playing = S.queued;
    queueBar();
    const i = S.playing && S.playing.info;
    if (i) $('#info-line').textContent = `${i.rootName ?? noteName(i.root ?? 36)} ${i.scale ?? ''} · ${i.section ?? ''} · bar ${i.bar ?? ''}`;
  });
  engine.setTempo(Number($('#tempo').value));
  engine.setSwing(Number($('#swing').value));
  engine.setVolume(Number($('#volume').value));
  engine.setParams(S.cur);
  queueBar();
  S.playing = S.queued;
  engine.start();
  S.started = true;
  $('#btn-play').textContent = '■ Stop';
}

function togglePlay() {
  if (!S.started) return;
  if (engine.running) {
    engine.stop();
    $('#btn-play').textContent = '▶ Play';
  } else {
    engine.start();
    $('#btn-play').textContent = '■ Stop';
  }
}

// recording
let recorder = null;
function toggleRecord() {
  if (recorder) { recorder.stop(); return; }
  const chunks = [];
  recorder = new MediaRecorder(engine.getOutputStream());
  recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  recorder.onstop = () => {
    const blob = new Blob(chunks, { type: recorder.mimeType });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `faceacid-${new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19)}.webm`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    recorder = null;
    $('#btn-rec').classList.remove('on');
    $('#btn-rec').textContent = '● Rec';
  };
  recorder.start();
  $('#btn-rec').classList.add('on');
  $('#btn-rec').textContent = '■ Saving on stop';
}

// ---------------------------------------------------------------- camera / face
async function startCamera() {
  const status = $('#face-status');
  setPill(status, 'loading…');
  try {
    const { FaceTracker } = await import('./face/tracker.js');
    tracker = new FaceTracker();
    await tracker.init({ video: $('#video') });
    tracker.on('frame', onFrame);
    tracker.start();
    setPill(status, 'looking for a face');
    if ($('#chk-body').checked) setBodyTracking(true);
  } catch (err) {
    console.error(err);
    tracker = null;
    const why = { 'camera-denied': 'camera permission denied', 'no-camera': 'no camera found', 'model-load': 'face model failed to load' }[err.code] || 'camera unavailable';
    setPill(status, why, 'warn');
    toast(`${why} — free play still works. (${err.message})`, 9000);
  }
}

async function setBodyTracking(on) {
  if (!tracker || tracker.simulated) return;
  if (!on) { tracker.disableBody(); return; }
  try {
    await tracker.enableBody();
  } catch (err) {
    console.error(err);
    $('#chk-body').checked = false;
    toast(`Body tracking unavailable (${err.message})`, 8000);
  }
}

/** One tracker frame -> the combined input vector (face features, then body features). */
function onFrame(frame) {
  S.landmarks = frame.present ? frame.landmarks : null;
  const bodyOn = $('#chk-body').checked;
  S.bodyLm = bodyOn && frame.body ? frame.body.landmarks : null;
  const f = extractor.process(frame);
  const aspect = frame.width > 0 && frame.height > 0 ? frame.width / frame.height : 4 / 3;
  const b = bodyOn ? body.process(frame.body, frame.t, aspect) : null;
  S.faceSeen = !!f;
  S.bodySeen = !!b;
  if (f || b) {
    const all = new Float32Array(INPUT_COUNT);
    if (f) all.set(f, 0);
    if (b) all.set(b, FACE_COUNT);
    S.features = all;
    S.featT = performance.now();
    learnOnFeatures(all);
  } else {
    S.features = null;
  }
}

const faceHere = () => S.features && performance.now() - S.featT < 400;

extractor.on('gesture', ({ type }) => {
  if (S.mode !== 'respond' || !$('#chk-gestures').checked || !S.started) return;
  if (type === 'browFlash') { generator.fill(); toast('brow flash → fill', 1500); }
  else if (type === 'headShake') { generator.reseed(); toast('head shake → new pattern', 1500); }
  else if (type === 'mouthPop') { S.stab = 1; toast('mouth pop → stab', 1200); }
});

async function calibrate() {
  if (!tracker) return toast('camera is not running');
  toast('Relax your face, sit naturally and look at the screen…', 0);
  body.captureNeutral(1500);
  try {
    await extractor.captureNeutral(1500);
    toast('Neutral face captured.');
  } catch (err) {
    if (err.code !== 'cancelled') toast('Could not see a face to calibrate — check the camera and lighting.', 6000);
  }
}

// ---------------------------------------------------------------- learn
function refreshSampleCount() {
  $('#sample-count').textContent = mapper.sampleCount;
}

function addSample(features, params) {
  mapper.addSample(features, { ...params });
  refreshSampleCount();
}

function train(quiet = false) {
  const res = mapper.train({ latentDim: Number($('#latent-dim').value), contrast: Number($('#contrast').value) });
  if (!res.ok) {
    $('#train-result').textContent = `not trained: ${res.reason || 'need more samples'}`;
    return res;
  }
  const ev = (res.explained || []).slice(0, 2).reduce((a, b) => a + b, 0);
  $('#train-result').textContent = `${res.latentDim}-D face space · fit error ${(res.error * 100).toFixed(1)}% · 2-D view shows ${(ev * 100).toFixed(0)}% of your face variance`;
  refreshLatentCache();
  if (!quiet) toast('Mapping trained — switch to Respond (3) and play.', 6000);
  return res;
}

function refreshLatentCache() {
  if (!mapper.trained) { S.latentPoints = []; return; }
  S.latentPoints = mapper.sampleLatents();
  let b = mapper.latentBounds;
  if (!b || !b.length) {
    b = [0, 1].map((d) => {
      const vals = S.latentPoints.map((p) => p.latent[d] ?? 0);
      return [Math.min(...vals), Math.max(...vals)];
    });
  }
  S.latentBounds = [b[0], b[1] || [-1, 1]];
}

// Guided session: neutral → stretch → one face per scene.
function startGuided() {
  if (!tracker) return toast('The guided session needs the camera.');
  if (S.learn.kind === 'guided') return stopLearn('Guided session cancelled.');
  stopLearn();
  const fresh = mapper.sampleCount === 0;
  const steps = [];
  const withBody = $('#chk-body').checked && tracker.bodyEnabled;
  const hintFor = (k) => (withBody && k % 2 === 1 ? BODY_HINTS[(k >> 1) % BODY_HINTS.length] : FACE_HINTS[(withBody ? k >> 1 : k) % FACE_HINTS.length]);
  steps.push({ kind: 'neutral', title: 'Relax', hint: withBody ? 'Neutral face, sitting naturally, hands down. Look at the screen.' : 'Neutral, relaxed face. Look at the screen.', params: defaultParams(), listen: fresh ? 3.2 : 2, hold: 2, calibrate: fresh });
  if (fresh) steps.push({ kind: 'stretch', title: 'Warm up', hint: 'Pull your BIGGEST faces: mouth wide, huge grin, brows up and down, pucker, tilt and turn your head. This teaches it your range.' + (withBody ? ' Move your body too: lean, sway, shrug, wave your arms.' : ''), params: defaultParams(), listen: 8, hold: 0 });
  const order = SCENES.map((s, i) => ({ s, i })).sort(() => Math.random() - 0.5);
  order.forEach(({ s }, k) => steps.push({ kind: 'scene', title: s.name, hint: `Pick a ${withBody ? 'face or pose' : 'face'} for this sound. Stuck? Try: ${hintFor(k)}.`, params: { ...defaultParams(), ...s.params }, listen: 3.5, hold: 2.5 }));
  S.learn = { kind: 'guided', steps, idx: -1, phase: 'listen', t: 0, lastSampleT: 0, counts: [] };
  $('#guide-box').hidden = false;
  $('#btn-guided').textContent = 'Cancel session';
  advanceGuided();
}

function advanceGuided() {
  const L = S.learn;
  L.idx++;
  if (L.idx >= L.steps.length) {
    const weak = L.steps.filter((s, i) => s.hold > 0 && (L.counts[i] || 0) < 5).map((s) => s.title);
    stopLearn();
    const res = train(true);
    toast(res.ok
      ? `Session done${weak.length ? ` (no face seen for: ${weak.join(', ')})` : ''}. Switch to Respond (3) — or run another session to refine.`
      : 'Session done, but there was not enough face data to train. Check the camera and try again.', 12000);
    return;
  }
  const st = L.steps[L.idx];
  L.phase = 'listen';
  L.t0 = performance.now();
  if (st.calibrate) setTimeout(() => { body.captureNeutral(1500); extractor.captureNeutral(1500).catch(() => {}); }, 1200);
}

function tickGuided() {
  const L = S.learn;
  const st = L.steps[L.idx];
  // wall-clock, so a throttled tab cannot stretch the session
  L.t = (performance.now() - L.t0) / 1000;
  const box = $('#guide-box');
  const dur = L.phase === 'listen' ? st.listen : st.hold;
  $('#guide-step').textContent = `step ${L.idx + 1} of ${L.steps.length}`;
  $('#guide-title').textContent = L.phase === 'hold' ? `HOLD IT — ${st.title}` : st.title;
  $('#guide-hint').textContent = L.phase === 'hold' ? 'Capturing… keep that face.' : st.hint;
  $('#guide-bar').style.width = `${Math.min(100, (L.t / dur) * 100)}%`;
  box.classList.toggle('hold', L.phase === 'hold');
  if (L.t >= dur) {
    if (L.phase === 'listen' && st.hold > 0) { L.phase = 'hold'; L.t0 = performance.now(); }
    else advanceGuided();
  }
  return st.params;
}

function learnOnFeatures(f) {
  const L = S.learn;
  const now = performance.now();
  if (S.mode !== 'learn') return;
  if (L.kind === 'guided' && L.phase === 'hold' && now - L.lastSampleT > 45) {
    L.lastSampleT = now;
    addSample(f, L.steps[L.idx].params);
    L.counts[L.idx] = (L.counts[L.idx] || 0) + 1;
  } else if (L.kind === 'mirror' && now - L.lastSampleT > 100) {
    L.lastSampleT = now;
    addSample(f, S.cur);
  } else if (L.snapUntil && now < L.snapUntil && now - L.lastSampleT > 30) {
    L.lastSampleT = now;
    addSample(f, S.cur);
  }
}

function toggleMirror() {
  if (S.learn.kind === 'mirror') { stopLearn(); train(); return; }
  if (!tracker) return toast('Mirror capture needs the camera.');
  stopLearn();
  S.learn = { kind: 'mirror', lastSampleT: 0 };
  $('#btn-mirror').textContent = 'Mirror: recording';
  $('#btn-mirror').classList.add('on');
  toast('Act out the sound with your face as it changes. Press again to stop and train.', 0);
}

function snapshot() {
  if (S.mode !== 'learn') return;
  if (!faceHere()) return toast('No face visible for the snapshot.');
  S.learn.snapUntil = performance.now() + 500;
  toast('Snapshot captured — this face = this sound.', 2000);
}

function stopLearn(msg) {
  S.learn = { kind: 'idle', lastSampleT: 0 };
  $('#guide-box').hidden = true;
  $('#btn-guided').textContent = 'Guided session';
  $('#btn-mirror').textContent = 'Mirror: off';
  $('#btn-mirror').classList.remove('on');
  if (msg) toast(msg);
}

// ---------------------------------------------------------------- profiles
const loadStore = () => { try { return JSON.parse(localStorage.getItem(PROFILE_KEY)) || {}; } catch { return {}; } };

function refreshProfileList(select) {
  const names = Object.keys(loadStore()).sort();
  $('#profile-list').innerHTML = names.length ? names.map((n) => `<option>${n.replace(/</g, '&lt;')}</option>`).join('') : '<option value="">(none saved)</option>';
  if (select) $('#profile-list').value = select;
}

const profileData = () => ({ format: 'faceacid-profile', version: 1, savedAt: new Date().toISOString(), mapper: mapper.toJSON(), face: extractor.getState(), body: body.getState() });

function applyProfile(data) {
  if (!data || data.format !== 'faceacid-profile') throw new Error('not a FaceAcid profile');
  mapper = ExpressionMapper.fromJSON(data.mapper);
  if (data.face) extractor.setState(data.face);
  if (data.body) body.setState(data.body);
  // Profiles saved before body tracking existed keep their samples but need a refit.
  if (!mapper.trained && mapper.sampleCount >= 8) mapper.train({ latentDim: Number($('#latent-dim').value), contrast: Number($('#contrast').value) });
  refreshSampleCount();
  refreshLatentCache();
  $('#train-result').textContent = mapper.trained ? 'loaded trained mapping' : '';
}

function saveProfile() {
  const name = $('#profile-name').value.trim();
  if (!name) return toast('Give the profile a name first.');
  const store = loadStore();
  store[name] = profileData();
  try {
    localStorage.setItem(PROFILE_KEY, JSON.stringify(store));
    refreshProfileList(name);
    toast(`Saved profile “${name}”.`);
  } catch {
    toast('Browser storage is full — use Export… instead.', 8000);
  }
}

function loadProfile() {
  const name = $('#profile-list').value;
  const data = loadStore()[name];
  if (!data) return;
  try {
    applyProfile(data);
    $('#profile-name').value = name;
    toast(`Loaded “${name}”${mapper.trained ? ' — trained mapping ready.' : '.'}`);
  } catch (e) { toast(`Could not load: ${e.message}`); }
}

function deleteProfile() {
  const name = $('#profile-list').value;
  if (!name || !confirm(`Delete saved profile “${name}”?`)) return;
  const store = loadStore();
  delete store[name];
  localStorage.setItem(PROFILE_KEY, JSON.stringify(store));
  refreshProfileList();
}

function exportProfile() {
  const name = $('#profile-name').value.trim() || 'profile';
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(profileData())], { type: 'application/json' }));
  a.download = `faceacid-${name}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

async function importProfile(file) {
  try {
    applyProfile(JSON.parse(await file.text()));
    $('#profile-name').value = file.name.replace(/^faceacid-|\.json$/g, '');
    toast('Profile imported. Save it to keep it in this browser.');
  } catch (e) { toast(`Import failed: ${e.message}`); }
}

// ---------------------------------------------------------------- modes
function setMode(mode) {
  if (mode === S.mode) return;
  if (S.mode === 'learn') stopLearn();
  S.mode = mode;
  document.querySelectorAll('#modes button').forEach((b) => b.classList.toggle('active', b.dataset.mode === mode));
  document.querySelectorAll('.mode-pane').forEach((p) => (p.hidden = p.dataset.pane !== mode));
  S.trail = [];
  if (mode === 'respond' && !tracker) toast('Respond needs the camera — it is not running.', 8000);
}

function useLearned() {
  const src = $('#map-source').value;
  if (src === 'default') return false;
  return mapper.trained;
}

/** Decide this frame's target params and the glide time constant. */
function computeTarget(dt) {
  const auto = (S.auto = autopilot.step(dt));
  let tau = 0.06;
  let target = S.target;

  if (S.mode === 'free') {
    if (S.autopilotOn) target = auto;
  } else if (S.mode === 'learn') {
    if (S.learn.kind === 'guided') { target = tickGuided(); tau = 0.35; }
    else if (S.learn.kind === 'mirror') target = auto;
    // idle: sliders stay where they are (manual)
  } else if (S.mode === 'respond') {
    tau = Number($('#smooth').value);
    const status = $('#respond-status');
    if (faceHere()) {
      let mapped;
      if (useLearned()) {
        const r = mapper.predict(S.features);
        mapped = r.params;
        S.latent = r.latent;
        S.confidence = r.confidence;
        setPill(status, 'learned mapping', 'ok');
      } else {
        mapped = defaultMap(S.features);
        if (S.bodySeen) defaultBodyMap(mapped, S.features.subarray(FACE_COUNT));
        S.latent = null;
        S.confidence = 1;
        setPill(status, $('#map-source').value === 'learned' ? 'not trained — built-in mapping' : 'built-in mapping', 'ok');
      }
      const k = Number($('#intensity').value);
      target = {};
      for (const id of PARAM_IDS) target[id] = auto[id] + (mapped[id] - auto[id]) * k;
    } else if (performance.now() - S.featT > 1500) {
      S.latent = null;
      S.confidence = 0;
      if ($('#chk-ghost').checked) { target = auto; tau = 0.8; setPill(status, 'no face — autopilot', 'warn'); }
      else setPill(status, 'no face — holding', 'warn');
    }
  }
  return { target, tau };
}

// ---------------------------------------------------------------- frame loop
let lastT = performance.now();
const scopeBufs = { freq: null, time: null };
const out = {};

function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min(0.1, (now - lastT) / 1000);
  lastT = now;

  const { target, tau } = computeTarget(dt);
  S.target = target;
  const k = 1 - Math.exp(-dt / Math.max(0.005, tau));
  S.stab *= Math.exp(-dt / 0.25);
  for (const id of PARAM_IDS) {
    if (!S.locked.has(id)) {
      const t = target[id];
      if (Number.isFinite(t)) S.cur[id] += (clamp01(t) - S.cur[id]) * k;
    }
    out[id] = S.cur[id];
  }
  if (S.stab > 0.01) {
    out.cutoff = clamp01(out.cutoff + 0.4 * S.stab);
    out.resonance = clamp01(out.resonance + 0.2 * S.stab);
    out.envMod = clamp01(out.envMod + 0.3 * S.stab);
  }
  if (S.started) engine.setParams(out);

  // --- visuals
  for (const id of PARAM_IDS) {
    const el = paramEls[id];
    const v = out[id];
    if (Math.abs(v - el.last) > 0.002) {
      el.last = v;
      if (document.activeElement !== el.input || !S.locked.has(id)) el.input.value = v;
      el.val.textContent = fmt(id, v);
    }
  }
  if (S.started) {
    const an = engine.getAnalyser();
    if (an && !scopeBufs.freq) {
      scopeBufs.freq = new Uint8Array(an.frequencyBinCount);
      scopeBufs.time = new Uint8Array(an.fftSize);
    }
    drawScope($('#scope'), an, scopeBufs, out.cutoff);
    drawPattern($('#pattern'), S.playing && S.playing.pattern, S.playing && S.playing.drums, engine.running ? S.step : -1);
  }
  $('#scene-name').textContent = autopilot.sceneName || '–';

  const here = faceHere();
  if (tracker) {
    drawMesh($('#mesh'), $('#video'), S.landmarks, $('#chk-mesh').checked, S.bodyLm);
    const fps = tracker.fps ? ` · ${Math.round(tracker.fps)} fps` : '';
    const who = S.faceSeen && S.bodySeen ? 'face + body' : S.bodySeen ? 'body only' : 'face';
    setPill($('#face-status'), here ? `${who}${extractor.calibrated ? '' : ' (uncalibrated)'}${fps}` : 'nobody in view', here ? 'ok' : 'warn');
  }
  const f = S.features;
  for (let i = 0; i < featEls.length; i++) {
    const v = here && f ? f[i] : 0;
    const el = featEls[i];
    if (el.bipolar) {
      const c = Math.max(-1, Math.min(1, v));
      el.fill.style.left = `${c < 0 ? 50 + c * 50 : 50}%`;
      el.fill.style.width = `${Math.abs(c) * 50}%`;
    } else {
      el.fill.style.left = '0';
      el.fill.style.width = `${clamp01(v) * 100}%`;
    }
  }

  if (S.mode === 'respond') {
    if (S.latent) { S.trail.push(S.latent.slice(0, 2)); if (S.trail.length > 40) S.trail.shift(); }
    $('#conf-bar').style.width = `${S.confidence * 100}%`;
    drawLatent($('#latent-respond'), S.latentPoints, S.latentBounds, S.latent, S.trail);
  } else if (S.mode === 'learn') {
    const live = mapper.trained && here ? mapper.project(S.features) : null;
    drawLatent($('#latent-learn'), S.latentPoints, S.latentBounds, live, null);
  }
}

// ---------------------------------------------------------------- wiring
function wire() {
  $('#btn-begin').addEventListener('click', async () => {
    $('#btn-begin').disabled = true;
    try {
      await startAudio();
      $('#overlay').classList.add('gone');
      startCamera();
    } catch (err) {
      console.error(err);
      $('#btn-begin').disabled = false;
      $('#overlay-error').textContent = `Audio failed to start: ${err.message}`;
    }
  });
  document.querySelectorAll('#modes button').forEach((b) => b.addEventListener('click', () => setMode(b.dataset.mode)));
  $('#btn-play').addEventListener('click', togglePlay);
  $('#btn-rec').addEventListener('click', toggleRecord);
  $('#tempo').addEventListener('input', (e) => { engine.setTempo(Number(e.target.value)); $('#tempo-out').textContent = e.target.value; });
  $('#swing').addEventListener('input', (e) => engine.setSwing(Number(e.target.value)));
  $('#volume').addEventListener('input', (e) => engine.setVolume(Number(e.target.value)));

  $('#btn-calibrate').addEventListener('click', calibrate);
  $('#chk-body').addEventListener('change', (e) => setBodyTracking(e.target.checked));
  $('#chk-video').addEventListener('change', (e) => $('#video').classList.toggle('hidden', !e.target.checked));

  $('#btn-jump').addEventListener('click', () => autopilot.jump());
  $('#btn-newpat').addEventListener('click', () => generator.reseed());
  $('#btn-fill').addEventListener('click', () => generator.fill());
  $('#chk-autopilot').addEventListener('change', (e) => { S.autopilotOn = e.target.checked; });

  $('#btn-guided').addEventListener('click', startGuided);
  $('#btn-mirror').addEventListener('click', toggleMirror);
  $('#btn-snap').addEventListener('click', snapshot);
  $('#btn-clear').addEventListener('click', () => {
    if (mapper.sampleCount && !confirm('Discard all captured samples and the trained mapping?')) return;
    stopLearn();
    mapper = new ExpressionMapper();
    refreshSampleCount();
    refreshLatentCache();
    $('#train-result').textContent = '';
  });
  $('#btn-train').addEventListener('click', () => train());

  $('#btn-profile-save').addEventListener('click', saveProfile);
  $('#btn-profile-load').addEventListener('click', loadProfile);
  $('#btn-profile-del').addEventListener('click', deleteProfile);
  $('#btn-profile-export').addEventListener('click', exportProfile);
  $('#btn-profile-import').addEventListener('click', () => $('#file-import').click());
  $('#file-import').addEventListener('change', (e) => { if (e.target.files[0]) importProfile(e.target.files[0]); e.target.value = ''; });

  window.addEventListener('keydown', (e) => {
    if (e.target.matches('input[type=text], select') || e.metaKey || e.ctrlKey) return;
    const k = e.key.toLowerCase();
    if (k === '1') setMode('free');
    else if (k === '2') setMode('learn');
    else if (k === '3') setMode('respond');
    else if (k === ' ') { e.preventDefault(); togglePlay(); }
    else if (k === 'f') generator.fill();
    else if (k === 'n') generator.reseed();
    else if (k === 'j') autopilot.jump();
    else if (k === 'c') calibrate();
    else if (k === 's') snapshot();
  });
}

buildParams();
buildFeatures();
// browsers may restore checkbox state on reload: make the video match its box
$('#video').classList.toggle('hidden', !$('#chk-video').checked);
refreshProfileList();
wire();
requestAnimationFrame(frame);

// handy for poking at things from the console
window.faceacid = {
  S, engine, generator, autopilot, extractor, body,
  get mapper() { return mapper; },
  get tracker() { return tracker; },
  /** Testing without a camera: feed frames by hand ({present, t, blendshapes, pose, landmarks}). */
  simulate() { if (!tracker) tracker = { fps: 0, simulated: true }; return onFrame; },
};
