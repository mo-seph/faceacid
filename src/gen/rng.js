// Small seeded PRNG (mulberry32) with musical helpers. No dependencies.

/**
 * Hash any seed (number or string) to a uint32.
 * @param {number|string} seed
 * @returns {number}
 */
export function hashSeed(seed) {
  if (typeof seed === 'number' && Number.isFinite(seed)) {
    let h = Math.floor(seed) >>> 0;
    h = Math.imul(h ^ (h >>> 16), 0x45d9f3b) >>> 0;
    return (h ^ (h >>> 16)) >>> 0;
  }
  const s = String(seed);
  let h = 2166136261 >>> 0; // FNV-1a
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

/** A fresh non-deterministic seed from time + Math.random. */
export function randomSeed() {
  return (Date.now() ^ Math.floor(Math.random() * 0x100000000)) >>> 0;
}

/** Deterministic PRNG. All draws come from next(). */
export class Rng {
  /** @param {number|string} [seed] */
  constructor(seed = randomSeed()) {
    this.seed = seed;
    this._s = hashSeed(seed) || 0x9e3779b9;
  }

  /** @returns {number} float in [0, 1) */
  next() {
    let t = (this._s = (this._s + 0x6d2b79f5) >>> 0);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** float in [a, b) */
  range(a, b) { return a + (b - a) * this.next(); }

  /** integer in [0, n) */
  int(n) { return Math.floor(this.next() * n); }

  /** true with probability p */
  chance(p) { return this.next() < p; }

  /** uniform pick from an array */
  pick(arr) { return arr[this.int(arr.length)]; }

  /**
   * Weighted pick.
   * @template T
   * @param {T[]} items
   * @param {number[]} weights
   * @returns {T}
   */
  weighted(items, weights) {
    let total = 0;
    for (const w of weights) total += w;
    let r = this.next() * total;
    for (let i = 0; i < items.length; i++) {
      r -= weights[i];
      if (r < 0) return items[i];
    }
    return items[items.length - 1];
  }
}
