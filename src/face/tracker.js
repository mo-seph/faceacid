// FaceTracker: camera + MediaPipe Face Landmarker (vendored, offline).
// Browser only for init/start; the pose helpers at the bottom are pure and
// importable in Node.
//
// Frame emitted on 'frame' (once per processed video frame):
//   { present: boolean, t: ms (performance.now() clock),
//     blendshapes: { [arkitName]: 0..1 } | null,
//     pose: { yaw, pitch, roll } radians | null,
//     landmarks: [{x,y,z}] x478 | null,   normalised coords of the UN-mirrored camera image
//     width, height }                       video size in pixels (for landmark aspect)
//
// Pose conventions (radians, from the subject's point of view):
//   yaw   > 0  head turned to the subject's RIGHT (nose moves toward image-left in the
//              raw camera image, i.e. toward screen-right in a mirrored selfie view)
//   pitch > 0  chin up / looking up
//   roll  > 0  head tilted toward the subject's RIGHT shoulder
// Derived from the facial transformation matrix; each axis is additionally
// cross-checked against landmark geometry and flipped once if MediaPipe's
// convention turns out to differ (see PoseConventionCheck).

import { SignCorrelator } from './filters.js';

const VENDOR = new URL('../../vendor/', import.meta.url);
const WASM_BASE = new URL('mediapipe/wasm', VENDOR).href; // no trailing slash (MediaPipe appends "/vision_...")
const MODEL_URL = new URL('models/face_landmarker.task', VENDOR).href;

function err(code, message, cause) {
  const e = new Error(message);
  e.code = code;
  if (cause) e.cause = cause;
  return e;
}

/**
 * Camera + Face Landmarker. Errors from init() carry `code`:
 * 'camera-denied' | 'no-camera' | 'model-load'.
 */
export class FaceTracker {
  /**
   * @param {{delegate?: 'GPU'|'CPU', modelUrl?: string, wasmBase?: string}} [opts]
   */
  constructor({ delegate = 'GPU', modelUrl = MODEL_URL, wasmBase = WASM_BASE } = {}) {
    this._prefDelegate = delegate;
    this._modelUrl = modelUrl;
    this._wasmBase = wasmBase;
    this._listeners = new Map();
    this._landmarker = null;
    this._video = null;
    this._stream = null;
    this._running = false;
    this._ready = false;
    this._fps = 0;
    this._lastProcT = null;
    this._lastMediaTime = -1;
    this._lastTs = 0;
    this._handle = null;
    this._gpuErrors = 0;
    this._poseCheck = new PoseConventionCheck();
    this.delegate = null; // 'GPU' | 'CPU' once loaded
  }

  /** True once camera and model are both up. */
  get ready() {
    return this._ready;
  }

  /** True while the detection loop runs. */
  get running() {
    return this._running;
  }

  /** Smoothed processing rate (frames/s actually run through the model). */
  get fps() {
    return this._fps;
  }

  /** The camera MediaStream (null before init). */
  get stream() {
    return this._stream;
  }

  /** @param {'frame'} event @param {(frame: object) => void} cb */
  on(event, cb) {
    if (!this._listeners.has(event)) this._listeners.set(event, new Set());
    this._listeners.get(event).add(cb);
    return this;
  }

  off(event, cb) {
    this._listeners.get(event)?.delete(cb);
    return this;
  }

  _emit(event, payload) {
    for (const cb of this._listeners.get(event) || []) {
      try {
        cb(payload);
      } catch (e) {
        console.error(e);
      }
    }
  }

  /**
   * Open the camera (640x480, user-facing) into `video` and load the model.
   * Camera and model load in parallel.
   * @param {{video: HTMLVideoElement}} opts
   */
  async init({ video }) {
    if (!video) throw new Error('FaceTracker.init: a <video> element is required');
    this._video = video;
    const [cam, model] = await Promise.allSettled([this._openCamera(video), this._loadModel()]);
    if (cam.status === 'rejected' || model.status === 'rejected') {
      if (cam.status === 'fulfilled') this._stopCamera();
      throw cam.status === 'rejected' ? cam.reason : model.reason;
    }
    this._ready = true;
  }

  async _openCamera(video) {
    const md = globalThis.navigator?.mediaDevices;
    if (!md?.getUserMedia) {
      throw err('no-camera', 'Camera API unavailable (needs a secure context: https or localhost)');
    }
    let stream;
    try {
      stream = await md.getUserMedia({
        audio: false,
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user', frameRate: { ideal: 30 } },
      });
    } catch (e) {
      const n = e?.name;
      if (n === 'NotAllowedError' || n === 'SecurityError' || n === 'PermissionDeniedError') {
        throw err('camera-denied', 'Camera permission was denied', e);
      }
      if (n === 'NotReadableError' || n === 'TrackStartError') {
        throw err('no-camera', 'Camera is in use by another application or could not be started', e);
      }
      throw err('no-camera', 'No usable camera found', e);
    }
    this._stream = stream;
    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;
    video.setAttribute('playsinline', '');
    if (video.readyState < 1) {
      await new Promise((res, rej) => {
        video.addEventListener('loadedmetadata', res, { once: true });
        video.addEventListener('error', () => rej(err('no-camera', 'Camera stream failed to start')), { once: true });
      });
    }
    try {
      await video.play();
    } catch (e) {
      // Autoplay of a muted stream normally succeeds; if not, start() retries.
      console.warn('video.play() failed:', e);
    }
  }

  _stopCamera() {
    for (const tr of this._stream?.getTracks() || []) tr.stop();
    this._stream = null;
    if (this._video) this._video.srcObject = null;
  }

  async _loadModel() {
    let vision;
    try {
      vision = await import('../../vendor/mediapipe/vision_bundle.mjs');
    } catch (e) {
      throw err('model-load', 'MediaPipe runtime missing — run `npm run fetch-vendor`', e);
    }
    const { FaceLandmarker, FilesetResolver } = vision;
    let fileset;
    try {
      fileset = await FilesetResolver.forVisionTasks(this._wasmBase);
    } catch (e) {
      throw err('model-load', 'Failed to load MediaPipe wasm runtime', e);
    }
    this._vision = vision;
    this._fileset = fileset;
    const order = this._prefDelegate === 'CPU' ? ['CPU'] : ['GPU', 'CPU'];
    let last;
    for (const delegate of order) {
      try {
        this._landmarker = await this._create(delegate);
        this.delegate = delegate;
        return;
      } catch (e) {
        last = e;
        console.warn(`FaceLandmarker (${delegate}) failed to initialise:`, e);
      }
    }
    throw err('model-load', 'Failed to load the face landmark model', last);
  }

  _create(delegate) {
    return this._vision.FaceLandmarker.createFromOptions(this._fileset, {
      baseOptions: { modelAssetPath: this._modelUrl, delegate },
      runningMode: 'VIDEO',
      numFaces: 1,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
      minFaceDetectionConfidence: 0.5,
      minFacePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
  }

  /** Start the detection loop (driven by requestVideoFrameCallback, else rAF). */
  start() {
    if (!this._ready || this._running) return;
    this._running = true;
    if (this._video.paused) this._video.play().catch(() => {});
    this._schedule();
  }

  /** Stop the detection loop (camera stays open; call dispose() to release it). */
  stop() {
    this._running = false;
    const v = this._video;
    if (this._handle !== null) {
      if (this._handle.rvfc) v.cancelVideoFrameCallback?.(this._handle.id);
      else cancelAnimationFrame(this._handle.id);
    }
    this._handle = null;
    this._lastProcT = null;
  }

  /** Stop, release the camera and free the model. */
  dispose() {
    this.stop();
    this._stopCamera();
    try {
      this._landmarker?.close();
    } catch {}
    this._landmarker = null;
    this.disableBody();
    this._ready = false;
  }

  // ---- optional body posture (MediaPipe Pose Landmarker) -------------------

  /** True while frames carry `body`. */
  get bodyEnabled() {
    return !!this._pose;
  }

  /**
   * Load the pose model and start adding `frame.body = { landmarks, t }` to
   * every frame (33 landmarks, normalised un-mirrored image coords, each with
   * `visibility`), or `null` when no body is seen. Pose runs on alternate
   * video frames to keep the face rate up. Call after init().
   */
  async enableBody() {
    if (this._pose) return;
    if (!this._vision || !this._fileset) throw err('model-load', 'enableBody() needs init() first');
    const url = new URL('../../vendor/models/pose_landmarker_lite.task', import.meta.url).href;
    let last;
    for (const delegate of this.delegate === 'CPU' ? ['CPU'] : ['GPU', 'CPU']) {
      try {
        this._pose = await this._vision.PoseLandmarker.createFromOptions(this._fileset, {
          baseOptions: { modelAssetPath: url, delegate },
          runningMode: 'VIDEO',
          numPoses: 1,
        });
        this._bodyTick = 0;
        this._bodyErrors = 0;
        this._lastBody = null;
        return;
      } catch (e) {
        last = e;
        console.warn(`PoseLandmarker (${delegate}) failed to initialise:`, e);
      }
    }
    throw err('model-load', 'Failed to load the pose model — run `npm run fetch-vendor`', last);
  }

  disableBody() {
    try {
      this._pose?.close();
    } catch {}
    this._pose = null;
    this._lastBody = null;
  }

  _detectBody(v, ts, now) {
    if (!this._pose) return null;
    if (this._bodyTick++ % 2 === 1) return this._lastBody;
    try {
      const res = this._pose.detectForVideo(v, ts);
      const lms = res?.landmarks?.[0];
      this._lastBody = lms && lms.length
        ? { landmarks: lms.map((p) => ({ x: p.x, y: p.y, z: p.z, visibility: p.visibility ?? 1 })), t: now }
        : null;
      this._bodyErrors = 0;
    } catch (e) {
      console.warn('pose detectForVideo failed:', e);
      if (++this._bodyErrors >= 5) this.disableBody();
    }
    return this._lastBody;
  }

  _schedule() {
    if (!this._running) return;
    const v = this._video;
    if (typeof v.requestVideoFrameCallback === 'function') {
      this._handle = {
        rvfc: true,
        id: v.requestVideoFrameCallback((now, meta) => this._tick(meta?.mediaTime ?? v.currentTime)),
      };
    } else {
      this._handle = { rvfc: false, id: requestAnimationFrame(() => this._tick(v.currentTime)) };
    }
  }

  _tick(mediaTime) {
    if (!this._running) return;
    try {
      const v = this._video;
      if (v.readyState >= 2 && v.videoWidth > 0 && mediaTime !== this._lastMediaTime) {
        this._lastMediaTime = mediaTime;
        this._process(v);
      }
    } finally {
      this._schedule();
    }
  }

  _process(v) {
    const now = performance.now();
    const ts = Math.max(now, this._lastTs + 1); // MediaPipe needs strictly increasing timestamps
    this._lastTs = ts;
    let res;
    try {
      res = this._landmarker.detectForVideo(v, ts);
    } catch (e) {
      this._onDetectError(e);
      return;
    }
    if (this._lastProcT !== null) {
      const inst = 1000 / Math.max(1, now - this._lastProcT);
      this._fps = this._fps ? this._fps + 0.1 * (inst - this._fps) : inst;
    }
    this._lastProcT = now;
    const frame = this._toFrame(res, now, v.videoWidth, v.videoHeight);
    frame.body = this._detectBody(v, ts, now);
    this._emit('frame', frame);
  }

  _onDetectError(e) {
    console.warn('detectForVideo failed:', e);
    if (this.delegate === 'GPU' && ++this._gpuErrors >= 3) {
      // GPU delegate created but cannot run here: fall back to CPU once.
      this._gpuErrors = -Infinity;
      const old = this._landmarker;
      this._landmarker = null;
      this._running = false;
      this._create('CPU')
        .then((lm) => {
          try {
            old?.close();
          } catch {}
          this._landmarker = lm;
          this.delegate = 'CPU';
          this.start();
        })
        .catch((e2) => console.error('CPU fallback failed:', e2));
    }
  }

  _toFrame(res, t, width, height) {
    const lms = res?.faceLandmarks?.[0];
    if (!lms || !lms.length) {
      return { present: false, t, blendshapes: null, pose: null, landmarks: null, width, height };
    }
    let blendshapes = null;
    const cats = res.faceBlendshapes?.[0]?.categories;
    if (cats) {
      blendshapes = {};
      for (const c of cats) blendshapes[c.categoryName] = c.score;
    }
    const landmarks = lms.map((p) => ({ x: p.x, y: p.y, z: p.z }));
    const m = res.facialTransformationMatrixes?.[0];
    let pose = m?.data ? poseFromMatrix(m.data) : null;
    const lp = poseFromLandmarks(landmarks, width / height);
    if (pose && lp) pose = this._poseCheck.apply(pose, lp, t);
    else if (!pose && lp) pose = { yaw: lp.yaw, pitch: lp.pitch, roll: lp.roll };
    return { present: true, t, blendshapes, pose, landmarks, width, height };
  }
}

// ---------------------------------------------------------------------------
// Pose helpers (pure)

/**
 * Head pose from MediaPipe's 4x4 facial transformation matrix.
 * Accepts column-major (MediaPipe/OpenGL default) or row-major data; the
 * layout is detected from where the translation sits. The metric space is
 * camera-centred, x right (image), y up, z toward the viewer; the canonical
 * face looks along +z. Decomposition R = Ry(a) * Rx(b) * Rz(c), then signs
 * are mapped to the conventions documented at the top of this file.
 *
 * @param {ArrayLike<number>} d 16 numbers
 * @returns {{yaw:number, pitch:number, roll:number}|null}
 */
export function poseFromMatrix(d) {
  if (!d || d.length < 16) return null;
  const colMajor = Math.abs(d[12]) + Math.abs(d[13]) + Math.abs(d[14]) >= Math.abs(d[3]) + Math.abs(d[7]) + Math.abs(d[11]);
  const R = (r, c) => (colMajor ? d[c * 4 + r] : d[r * 4 + c]);
  // normalise columns (remove any scale)
  const s = [0, 1, 2].map((c) => Math.hypot(R(0, c), R(1, c), R(2, c)) || 1);
  const r = (i, j) => R(i, j) / s[j];
  const fwdX = r(0, 2); // forward vector = third column
  const fwdY = r(1, 2);
  const fwdZ = r(2, 2);
  const a = Math.atan2(fwdX, fwdZ); // + = nose toward image-right
  const b = Math.asin(Math.max(-1, Math.min(1, -fwdY))); // + = nose down
  const c = Math.atan2(r(1, 0), r(1, 1)); // + = head top toward image-left (CCW in image with y up)
  const yaw = -a; // subject's right = nose toward image-left
  const pitch = -b; // chin up
  const roll = c; // toward subject's right shoulder
  if (![yaw, pitch, roll].every(Number.isFinite)) return null;
  return { yaw, pitch, roll };
}

/**
 * Rough head pose from 2-D landmark geometry (fallback + sign reference).
 * Same conventions as poseFromMatrix; magnitudes are approximate.
 * @param {Array<{x:number,y:number}>} lms
 * @param {number} aspect width / height
 */
export function poseFromLandmarks(lms, aspect = 4 / 3) {
  if (!Array.isArray(lms) || lms.length < 468) return null;
  const P = (i) => [lms[i].x * aspect, lms[i].y];
  const eR = P(33), eL = P(263); // subject's right eye is image-left
  const eyeMid = [(eR[0] + eL[0]) / 2, (eR[1] + eL[1]) / 2];
  const dx = eL[0] - eR[0], dy = eL[1] - eR[1];
  const iod = Math.hypot(dx, dy);
  if (!(iod > 1e-4)) return null;
  const roll = -Math.atan2(dy, dx); // image y is down
  const cr = Math.cos(-roll), sr = Math.sin(-roll);
  // de-rotate into an eye-aligned 2-D frame
  const rot = (p) => {
    const x = p[0] - eyeMid[0], y = p[1] - eyeMid[1];
    return [x * cr - y * sr, x * sr + y * cr];
  };
  const nose = rot(P(1));
  const mouth = rot([(lms[61].x + lms[291].x) / 2 * aspect, (lms[61].y + lms[291].y) / 2]);
  const yaw = -Math.asin(Math.max(-1, Math.min(1, nose[0] / iod / 0.7)));
  const ratio = mouth[1] > 1e-6 ? nose[1] / mouth[1] : 0.6;
  const pitch = Math.asin(Math.max(-1, Math.min(1, (0.6 - ratio) / 0.6)));
  return { yaw, pitch, roll };
}

/**
 * Guards against a sign-convention mismatch between the transformation
 * matrix and the documented conventions by correlating each matrix angle with
 * its landmark-geometry estimate. Locks per axis once evidence is strong.
 */
export class PoseConventionCheck {
  constructor() {
    this.axes = {
      yaw: new SignCorrelator({ evidence: 0.2, agreement: 0.7 }),
      pitch: new SignCorrelator({ evidence: 0.2, agreement: 0.7 }),
      roll: new SignCorrelator({ evidence: 0.2, agreement: 0.7 }),
    };
    this._t = null;
    this._warned = false;
  }

  /** @returns {{yaw:number, pitch:number, roll:number}} matrix pose with corrected signs */
  apply(pose, lmPose, t) {
    const dt = this._t === null ? 1 / 30 : Math.max(0, (t - this._t) / 1000);
    this._t = t;
    const out = {};
    for (const k of ['yaw', 'pitch', 'roll']) {
      const sc = this.axes[k];
      const was = sc.locked;
      const s = sc.update(pose[k], lmPose[k], dt);
      if (!was && sc.locked && s < 0) console.warn(`FaceTracker: flipped ${k} sign to match landmark geometry`);
      out[k] = s * pose[k];
    }
    return out;
  }
}
