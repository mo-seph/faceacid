// Hand-designed, untrained face -> synth mapping. Neutral face = the default
// groove (defaultParams()); big expressions push parameters to their extremes.
// Deliberately ignores the eye features (eyeWide, eyeSquint): glasses and
// reflections make them unreliable.

import { PARAMS, clamp01 } from '../params.js';
import { FEATURE_INDEX as F } from '../face/feature-names.js';

const uni = (x) => (Number.isFinite(x) ? (x < 0 ? 0 : x > 1 ? 1 : x) : 0);
const bi = (x) => (Number.isFinite(x) ? (x < -1 ? -1 : x > 1 ? 1 : x) : 0);
/** soft knee: small twitches do little, deliberate expressions do a lot */
const ease = (x) => x * x * (3 - 2 * x);
const DEF = Object.fromEntries(PARAMS.map((p) => [p.id, p.def]));

/**
 * Hand-designed mapping from a calibrated face feature vector to synth params.
 * @param {ArrayLike<number>} features FEATURE_COUNT values (see feature-names.js)
 * @returns {Record<string, number>} every PARAM_IDS id, each in 0..1
 */
export function defaultMap(features) {
  const f = features || [];
  const jaw = uni(f[F.jawOpen]);
  const smile = uni(f[F.mouthSmile]);
  const frown = uni(f[F.mouthFrown]);
  const oo = Math.max(uni(f[F.mouthPucker]), uni(f[F.mouthFunnel]));
  const wide = uni(f[F.mouthWide]);
  const side = bi(f[F.mouthSide]);
  const bUp = uni(f[F.browUp]);
  const bDown = uni(f[F.browDown]);
  const bAsym = bi(f[F.browAsym]);
  const puff = uni(f[F.cheekPuff]);
  const sneer = uni(f[F.noseSneer]);
  const yaw = bi(f[F.headYaw]);
  const pitch = bi(f[F.headPitch]);
  const roll = bi(f[F.headRoll]);

  const growl = Math.max(bDown, sneer);           // "angry" face
  const aYaw = Math.abs(yaw);
  const aRoll = Math.abs(roll);

  const o = {
    // the wah: jaw opens the filter across nearly the whole range
    cutoff: DEF.cutoff + 0.62 * jaw - 0.3 * ease(oo) + 0.06 * smile,
    resonance: DEF.resonance + 0.3 * smile - 0.45 * frown - 0.15 * ease(oo),
    envMod: DEF.envMod + 0.45 * bUp - 0.3 * bDown + 0.12 * jaw,
    decay: DEF.decay + 0.55 * ease(oo) - 0.25 * wide - 0.2 * sneer + 0.15 * puff,
    accent: DEF.accent + 0.4 * smile - 0.3 * frown + 0.15 * growl,
    wave: DEF.wave + 1.15 * ease(aRoll),
    drive: DEF.drive + 0.55 * growl + 0.2 * frown - 0.15 * ease(oo),
    crush: DEF.crush + 1.1 * ease(Math.max(0, sneer - 0.15) / 0.85) + 0.35 * Math.max(0, bDown - 0.5),
    delayMix: DEF.delayMix + 0.5 * bUp + 0.2 * aYaw + 0.15 * ease(oo),
    delayFb: DEF.delayFb + 0.6 * ease(aYaw) + 0.12 * bUp,
    reverbMix: DEF.reverbMix + 0.65 * ease(oo) + 0.2 * bUp + 0.1 * puff,
    drumLevel: DEF.drumLevel - 0.75 * ease(puff) - 0.2 * ease(oo) + 0.15 * growl,
    density: DEF.density + 0.3 * wide - 0.35 * ease(oo) - 0.3 * ease(puff),
    slide: DEF.slide + 0.7 * Math.max(0, roll) - 0.3 * Math.max(0, -roll) + 0.2 * ease(oo),
    accentProb: DEF.accentProb + 0.45 * smile + 0.25 * Math.abs(side) + 0.15 * growl,
    range: DEF.range + 0.6 * pitch + 0.15 * bUp,
    chaos: DEF.chaos + 0.65 * ease(wide) + 0.3 * Math.abs(side) + 0.35 * Math.abs(bAsym),
  };
  for (const p of PARAMS) o[p.id] = clamp01(o[p.id]);
  return o;
}
