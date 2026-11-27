// Body posture features, appended after the face features to form the full
// input vector the mapper learns from (see src/inputs.js). "R"/"L" are the
// subject's own right/left. 0 = this person's resting posture.

export const BODY_FEATURES = [
  { name: 'bodyLean',  bipolar: true,  label: 'Body sway' },
  { name: 'bodyTilt',  bipolar: true,  label: 'Shoulder tilt' },
  { name: 'bodyNear',  bipolar: true,  label: 'Lean in/out' },
  { name: 'shrug',     bipolar: false, label: 'Shrug' },
  { name: 'handRUp',   bipolar: false, label: 'R hand height' },
  { name: 'handLUp',   bipolar: false, label: 'L hand height' },
  { name: 'handROut',  bipolar: false, label: 'R hand out' },
  { name: 'handLOut',  bipolar: false, label: 'L hand out' },
];

export const BODY_COUNT = BODY_FEATURES.length;
export const BODY_INDEX = Object.fromEntries(BODY_FEATURES.map((f, i) => [f.name, i]));
