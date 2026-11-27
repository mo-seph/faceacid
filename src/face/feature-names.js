// The fixed, ordered face feature vector shared by the face module, the mapper
// and the UI. Values are post-calibration: unipolar features in 0..1,
// bipolar ones in -1..1, with 0 meaning "this person's neutral face".

export const FEATURES = [
  { name: 'jawOpen',     bipolar: false, label: 'Jaw open' },
  { name: 'mouthSmile',  bipolar: false, label: 'Smile' },
  { name: 'mouthFrown',  bipolar: false, label: 'Frown' },
  { name: 'mouthPucker', bipolar: false, label: 'Pucker' },
  { name: 'mouthFunnel', bipolar: false, label: 'Funnel (ooh)' },
  { name: 'mouthWide',   bipolar: false, label: 'Mouth stretch' },
  { name: 'mouthSide',   bipolar: true,  label: 'Mouth left/right' },
  { name: 'browUp',      bipolar: false, label: 'Brows up' },
  { name: 'browDown',    bipolar: false, label: 'Brows down' },
  { name: 'browAsym',    bipolar: true,  label: 'Brow asymmetry' },
  { name: 'eyeWide',     bipolar: false, label: 'Eyes wide' },
  { name: 'eyeSquint',   bipolar: false, label: 'Squint' },
  { name: 'cheekPuff',   bipolar: false, label: 'Cheek puff' },
  { name: 'noseSneer',   bipolar: false, label: 'Sneer' },
  { name: 'headYaw',     bipolar: true,  label: 'Head turn' },
  { name: 'headPitch',   bipolar: true,  label: 'Head nod' },
  { name: 'headRoll',    bipolar: true,  label: 'Head tilt' },
];

export const FEATURE_NAMES = FEATURES.map((f) => f.name);
export const FEATURE_COUNT = FEATURES.length;
export const FEATURE_INDEX = Object.fromEntries(FEATURES.map((f, i) => [f.name, i]));
