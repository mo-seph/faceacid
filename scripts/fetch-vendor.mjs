#!/usr/bin/env node
// Downloads the MediaPipe Tasks Vision runtime + Face Landmarker model into
// vendor/ so FaceAcid works offline. Node 20+, no dependencies.
//
//   node scripts/fetch-vendor.mjs          # skip files that already exist
//   node scripts/fetch-vendor.mjs --force  # re-download everything
//
// File list and sizes verified against
// https://data.jsdelivr.com/v1/package/npm/@mediapipe/tasks-vision@0.10.35/flat
// (0.10.35 is the newest release that still ships the non-SIMD wasm fallback;
// the 1.x line dropped it.)

import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const MEDIAPIPE_VERSION = '0.10.35';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CDN = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}`;
const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

const POSE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';

/** [url, destination relative to project root, expected size (bytes) or null, min size] */
const FILES = [
  [`${CDN}/vision_bundle.mjs`, 'vendor/mediapipe/vision_bundle.mjs', 136993],
  [`${CDN}/wasm/vision_wasm_internal.js`, 'vendor/mediapipe/wasm/vision_wasm_internal.js', 322044],
  [`${CDN}/wasm/vision_wasm_internal.wasm`, 'vendor/mediapipe/wasm/vision_wasm_internal.wasm', 11153617],
  [`${CDN}/wasm/vision_wasm_nosimd_internal.js`, 'vendor/mediapipe/wasm/vision_wasm_nosimd_internal.js', 321847],
  [`${CDN}/wasm/vision_wasm_nosimd_internal.wasm`, 'vendor/mediapipe/wasm/vision_wasm_nosimd_internal.wasm', 10481398],
  [MODEL_URL, 'vendor/models/face_landmarker.task', null, 1_000_000],
  [POSE_MODEL_URL, 'vendor/models/pose_landmarker_lite.task', null, 1_000_000],
];

const force = process.argv.includes('--force');

function check(dest, size, expected, min) {
  if (expected != null && size !== expected) {
    throw new Error(`${dest}: size ${size} != expected ${expected}`);
  }
  if (size < (min ?? 10_000)) throw new Error(`${dest}: suspiciously small (${size} bytes)`);
}

async function fetchOne([url, rel, expected, min]) {
  const dest = path.join(root, rel);
  if (!force) {
    try {
      const st = await fs.stat(dest);
      check(rel, st.size, expected, min);
      console.log(`skip   ${rel} (${st.size} bytes)`);
      return;
    } catch (e) {
      if (e.code !== 'ENOENT') console.warn(`redo   ${rel}: ${e.message}`);
    }
  }
  console.log(`fetch  ${url}`);
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  check(rel, buf.length, expected, min);
  await fs.mkdir(path.dirname(dest), { recursive: true });
  const tmp = `${dest}.part`;
  await fs.writeFile(tmp, buf);
  await fs.rename(tmp, dest);
  console.log(`wrote  ${rel} (${buf.length} bytes)`);
}

try {
  for (const f of FILES) await fetchOne(f);
  await fs.writeFile(
    path.join(root, 'vendor/VERSION.json'),
    JSON.stringify({ '@mediapipe/tasks-vision': MEDIAPIPE_VERSION, model: MODEL_URL, poseModel: POSE_MODEL_URL }, null, 2) + '\n',
  );
  console.log(`done: @mediapipe/tasks-vision@${MEDIAPIPE_VERSION} + face and pose models in vendor/`);
} catch (e) {
  console.error(`fetch-vendor failed: ${e.message}`);
  process.exit(1);
}
