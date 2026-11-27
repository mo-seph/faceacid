// Canvas drawing helpers. No app state in here — everything is passed in.

const ACID = '#ffe600';
const HOT = '#ff3d7f';
const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];

export const noteName = (n) => NOTE_NAMES[((n % 12) + 12) % 12] + (Math.floor(n / 12) - 1);

/** cutoff 0..1 -> colour (purple = closed, yellow = open) */
export const heat = (v, alpha = 1) => `hsla(${Math.round(270 - 210 * v)}, 95%, ${Math.round(45 + 20 * v)}%, ${alpha})`;

export function drawPattern(canvas, pattern, drums, step) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const n = 16, cw = W / n;
  const drumH = 44, noteH = H - drumH - 6;

  // playhead + beat shading
  for (let i = 0; i < n; i++) {
    ctx.fillStyle = i === step ? 'rgba(255,230,0,0.16)' : i % 4 === 0 ? 'rgba(255,255,255,0.045)' : 'rgba(255,255,255,0.015)';
    ctx.fillRect(i * cw + 1, 0, cw - 2, H);
  }
  if (!pattern) return;

  const gated = pattern.steps.filter((s) => s.gate);
  let lo = Math.min(...gated.map((s) => s.note), 36);
  let hi = Math.max(...gated.map((s) => s.note), 48);
  if (hi - lo < 12) hi = lo + 12;
  const y = (note) => 6 + (1 - (note - lo) / (hi - lo)) * (noteH - 18);

  ctx.font = '10px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'center';
  for (let i = 0; i < n; i++) {
    const s = pattern.steps[i];
    if (!s || !s.gate) continue;
    const x = i * cw, yy = y(s.note);
    const next = pattern.steps[(i + 1) % n];
    if (s.slide && next && next.gate) {
      ctx.strokeStyle = HOT;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(x + cw * 0.5, yy + 5);
      ctx.lineTo(x + cw * 1.5, y(next.note) + 5);
      ctx.stroke();
    }
    ctx.fillStyle = s.accent ? ACID : '#8f8420';
    const w = s.slide ? cw - 2 : cw * 0.72;
    ctx.fillRect(x + 2, yy, w - 2, 10);
    ctx.fillStyle = i === step ? '#fff' : '#9a9aa2';
    ctx.fillText(noteName(s.note), x + cw / 2, yy + 22);
  }

  if (drums) {
    const rows = [['kick', '#ff3d7f'], ['clap', '#ff9d3d'], ['closedHat', '#9dff00'], ['openHat', '#3dd6ff']];
    rows.forEach(([key, col], r) => {
      const arr = drums[key] || [];
      for (let i = 0; i < n; i++) {
        const v = arr[i] || 0;
        if (v <= 0) continue;
        ctx.globalAlpha = 0.35 + 0.65 * v;
        ctx.fillStyle = col;
        ctx.fillRect(i * cw + cw * 0.3, H - drumH + r * 11, cw * 0.4, 7);
      }
    });
    ctx.globalAlpha = 1;
  }
}

export function drawScope(canvas, analyser, bufs, cutoff) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = 'rgba(14,14,18,0.55)';
  ctx.fillRect(0, 0, W, H);
  if (!analyser) return;
  analyser.getByteFrequencyData(bufs.freq);
  analyser.getByteTimeDomainData(bufs.time);

  // log-ish spectrum bars
  const bars = 72, nBins = bufs.freq.length;
  for (let b = 0; b < bars; b++) {
    const i0 = Math.floor(Math.pow(nBins * 0.6, b / bars));
    const i1 = Math.max(i0 + 1, Math.floor(Math.pow(nBins * 0.6, (b + 1) / bars)));
    let m = 0;
    for (let i = i0; i < i1; i++) m = Math.max(m, bufs.freq[i]);
    const h = (m / 255) * H;
    ctx.fillStyle = heat(b / bars, 0.35);
    ctx.fillRect((b / bars) * W, H - h, W / bars - 1, h);
  }
  // waveform, triggered on a rising zero crossing so it stands still
  let start = 0;
  for (let i = 1; i < bufs.time.length / 2; i++) {
    if (bufs.time[i - 1] < 128 && bufs.time[i] >= 128) { start = i; break; }
  }
  const len = bufs.time.length / 2;
  ctx.strokeStyle = heat(cutoff);
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < len; i++) {
    const x = (i / len) * W, yy = H / 2 - ((bufs.time[start + i] - 128) / 128) * H * 0.48;
    i ? ctx.lineTo(x, yy) : ctx.moveTo(x, yy);
  }
  ctx.stroke();
}

const BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24]];

export function drawMesh(canvas, video, landmarks, show, body) {
  const w = video.videoWidth || 640, h = video.videoHeight || 480;
  if (canvas.width !== w) { canvas.width = w; canvas.height = h; }
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  if (body && show) {
    ctx.strokeStyle = 'rgba(255,230,0,0.8)';
    ctx.lineWidth = 3;
    for (const [a, b] of BONES) {
      const p = body[a], q = body[b];
      if (!p || !q || (p.visibility ?? 1) < 0.5 || (q.visibility ?? 1) < 0.5) continue;
      ctx.beginPath();
      ctx.moveTo(p.x * w, p.y * h);
      ctx.lineTo(q.x * w, q.y * h);
      ctx.stroke();
    }
    ctx.fillStyle = '#ff3d7f';
    for (const i of [15, 16]) {
      const p = body[i];
      if (p && (p.visibility ?? 1) >= 0.5) { ctx.beginPath(); ctx.arc(p.x * w, p.y * h, 7, 0, 6.283); ctx.fill(); }
    }
  }
  if (!landmarks || !show) return;
  ctx.fillStyle = 'rgba(157,255,0,0.75)';
  for (let i = 0; i < landmarks.length; i++) {
    const p = landmarks[i];
    ctx.fillRect(p.x * w - 1, p.y * h - 1, 2, 2);
  }
}

/** 2-D expression-space scatter. points: [{latent, params}], live: latent | null */
export function drawLatent(canvas, points, bounds, live, trail) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height, pad = 18;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = '#2a2a33';
  ctx.strokeRect(0.5, 0.5, W - 1, H - 1);
  if (!points || !points.length) {
    ctx.fillStyle = '#8a8a92';
    ctx.font = '12px ui-monospace, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.fillText('no trained mapping yet', W / 2, H / 2);
    return;
  }
  const [x0, x1] = bounds[0], [y0, y1] = bounds[1] || [-1, 1];
  const mx = (x1 - x0) * 0.15 || 1, my = (y1 - y0) * 0.15 || 1;
  const X = (v) => pad + ((v - (x0 - mx)) / (x1 - x0 + 2 * mx)) * (W - 2 * pad);
  const Y = (v) => H - pad - (((v ?? 0) - (y0 - my)) / (y1 - y0 + 2 * my)) * (H - 2 * pad);
  const stride = Math.max(1, Math.ceil(points.length / 1200));
  for (let i = 0; i < points.length; i += stride) {
    const p = points[i];
    ctx.fillStyle = heat(p.params.cutoff ?? 0.5, 0.6);
    const r = 2 + 3 * (p.params.resonance ?? 0.5);
    ctx.beginPath();
    ctx.arc(X(p.latent[0]), Y(p.latent[1]), r, 0, 6.283);
    ctx.fill();
  }
  if (trail && trail.length > 1) {
    ctx.strokeStyle = 'rgba(255,255,255,0.35)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    trail.forEach((l, i) => (i ? ctx.lineTo(X(l[0]), Y(l[1])) : ctx.moveTo(X(l[0]), Y(l[1]))));
    ctx.stroke();
  }
  if (live) {
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(X(live[0]), Y(live[1]), 9, 0, 6.283);
    ctx.stroke();
  }
}
