// FaceAcid — AudioWorkletProcessor: thin wrapper around AcidDSP.
// Receives control messages on its port (see AcidDSP#handleMessage) and posts
// { type: 'step' | 'bar', ... } events back to the main thread.
import { AcidDSP, EV_BAR } from './dsp.js';

class AcidProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    // `sampleRate` / `currentFrame` are AudioWorkletGlobalScope globals.
    this.dsp = new AcidDSP(sampleRate);
    this.scratch = new Float32Array(128);
    this.port.onmessage = (e) => this.dsp.handleMessage(e.data);
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    if (!out || out.length === 0) return true;
    const L = out[0];
    const n = L.length;
    let R = out[1];
    if (!R) {
      if (this.scratch.length !== n) this.scratch = new Float32Array(n);
      R = this.scratch;
    }
    const dsp = this.dsp;
    const count = dsp.process(L, R, n);
    if (!out[1]) for (let i = 0; i < n; i++) L[i] = 0.5 * (L[i] + R[i]);
    for (let i = 0; i < count; i++) {
      const time = (currentFrame + dsp.evFrame[i]) / sampleRate;
      if (dsp.evKind[i] === EV_BAR) {
        this.port.postMessage({ type: 'bar', bar: dsp.evBar[i], time });
      } else {
        this.port.postMessage({
          type: 'step',
          step: dsp.evStep[i],
          bar: dsp.evBar[i],
          note: dsp.evNote[i],
          gate: dsp.evGate[i] === 1,
          accent: dsp.evAccent[i] === 1,
          slide: dsp.evSlide[i] === 1,
          time,
        });
      }
    }
    return true;
  }
}

registerProcessor('acid-processor', AcidProcessor);
