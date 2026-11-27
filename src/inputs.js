// The full input vector the mapper learns from: face features, then body features.
import { FEATURES, FEATURE_COUNT } from './face/feature-names.js';
import { BODY_FEATURES, BODY_COUNT } from './body/body-feature-names.js';

export const INPUTS = [
  ...FEATURES.map((f) => ({ ...f, source: 'face' })),
  ...BODY_FEATURES.map((f) => ({ ...f, source: 'body' })),
];
export const INPUT_COUNT = FEATURE_COUNT + BODY_COUNT;
export const FACE_COUNT = FEATURE_COUNT;
export { BODY_COUNT };
