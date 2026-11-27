// Small dense linear algebra for the mapper. No dependencies.
// All matrices are flat, row-major Float64Arrays (or plain arrays) with an
// explicit dimension; element (i, j) of an r x c matrix is A[i * c + j].

/**
 * Eigendecomposition of a real symmetric n x n matrix by cyclic Jacobi rotations.
 * @param {ArrayLike<number>} A  row-major n*n symmetric matrix (not modified)
 * @param {number} n
 * @param {{ maxSweeps?: number, tol?: number }} [opts]
 * @returns {{ values: Float64Array, vectors: Float64Array }} eigenvalues sorted
 *   descending; vectors is row-major n*n with eigenvector k in COLUMN k
 *   (vectors[i * n + k]).
 */
export function jacobiEigen(A, n, { maxSweeps = 100, tol = 1e-14 } = {}) {
  const a = Float64Array.from(A);
  const v = new Float64Array(n * n);
  for (let i = 0; i < n; i++) v[i * n + i] = 1;
  let scale = 0;
  for (let i = 0; i < n * n; i++) scale += a[i] * a[i];
  scale = Math.sqrt(scale) || 1;

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p * n + q] * a[p * n + q];
    if (Math.sqrt(off) <= tol * scale) break;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = a[p * n + q];
        if (Math.abs(apq) < 1e-300) continue;
        const app = a[p * n + p];
        const aqq = a[q * n + q];
        const theta = (aqq - app) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = a[k * n + p];
          const akq = a[k * n + q];
          a[k * n + p] = c * akp - s * akq;
          a[k * n + q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p * n + k];
          const aqk = a[q * n + k];
          a[p * n + k] = c * apk - s * aqk;
          a[q * n + k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = v[k * n + p];
          const vkq = v[k * n + q];
          v[k * n + p] = c * vkp - s * vkq;
          v[k * n + q] = s * vkp + c * vkq;
        }
      }
    }
  }

  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => a[j * n + j] - a[i * n + i]);
  const values = new Float64Array(n);
  const vectors = new Float64Array(n * n);
  order.forEach((src, k) => {
    values[k] = a[src * n + src];
    // deterministic sign: largest-magnitude component positive
    let big = 0;
    for (let i = 0; i < n; i++) if (Math.abs(v[i * n + src]) > Math.abs(big)) big = v[i * n + src];
    const sg = big < 0 ? -1 : 1;
    for (let i = 0; i < n; i++) vectors[i * n + k] = sg * v[i * n + src];
  });
  return { values, vectors };
}

/**
 * Cholesky factorisation A = L L^T of a symmetric positive definite matrix.
 * @param {ArrayLike<number>} A row-major n*n
 * @param {number} n
 * @returns {Float64Array|null} lower-triangular L (row-major n*n), or null if
 *   A is not (numerically) positive definite.
 */
export function cholesky(A, n) {
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = A[i * n + j];
      for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      if (i === j) {
        if (!(s > 0) || !Number.isFinite(s)) return null;
        L[i * n + i] = Math.sqrt(s);
      } else {
        L[i * n + j] = s / L[j * n + j];
      }
    }
  }
  return L;
}

/**
 * Solve (L L^T) X = B given the Cholesky factor L.
 * @param {Float64Array} L n*n lower triangular
 * @param {number} n
 * @param {ArrayLike<number>} B row-major n*m right-hand sides
 * @param {number} [m=1]
 * @returns {Float64Array} X row-major n*m
 */
export function choleskySolve(L, n, B, m = 1) {
  const X = Float64Array.from(B);
  for (let c = 0; c < m; c++) {
    for (let i = 0; i < n; i++) {           // forward: L y = b
      let s = X[i * m + c];
      for (let k = 0; k < i; k++) s -= L[i * n + k] * X[k * m + c];
      X[i * m + c] = s / L[i * n + i];
    }
    for (let i = n - 1; i >= 0; i--) {      // backward: L^T x = y
      let s = X[i * m + c];
      for (let k = i + 1; k < n; k++) s -= L[k * n + i] * X[k * m + c];
      X[i * m + c] = s / L[i * n + i];
    }
  }
  return X;
}

/**
 * Solve a symmetric positive (semi)definite system A X = B robustly: if the
 * Cholesky factorisation fails, a growing diagonal jitter is added.
 * @param {ArrayLike<number>} A row-major n*n
 * @param {number} n
 * @param {ArrayLike<number>} B row-major n*m
 * @param {number} [m=1]
 * @returns {Float64Array} X
 */
export function solveSPD(A, n, B, m = 1) {
  let L = cholesky(A, n);
  if (!L) {
    let tr = 0;
    for (let i = 0; i < n; i++) tr += Math.abs(A[i * n + i]);
    let jitter = (tr / n || 1) * 1e-10;
    const Aj = Float64Array.from(A);
    for (let attempt = 0; attempt < 20 && !L; attempt++, jitter *= 10) {
      for (let i = 0; i < n; i++) Aj[i * n + i] = A[i * n + i] + jitter;
      L = cholesky(Aj, n);
    }
    if (!L) return new Float64Array(n * m);
  }
  return choleskySolve(L, n, B, m);
}

/**
 * C = A^T B for A (r x a) and B (r x b), optionally scaled.
 * @returns {Float64Array} a x b
 */
export function matTmul(A, B, r, a, b, scale = 1) {
  const C = new Float64Array(a * b);
  for (let i = 0; i < r; i++) {
    const ai = i * a;
    const bi = i * b;
    for (let p = 0; p < a; p++) {
      const x = A[ai + p];
      if (x === 0) continue;
      const cp = p * b;
      for (let q = 0; q < b; q++) C[cp + q] += x * B[bi + q];
    }
  }
  if (scale !== 1) for (let i = 0; i < C.length; i++) C[i] *= scale;
  return C;
}

/** C = A B for A (r x k) and B (k x c). */
export function matMul(A, B, r, k, c) {
  const C = new Float64Array(r * c);
  for (let i = 0; i < r; i++) {
    for (let p = 0; p < k; p++) {
      const x = A[i * k + p];
      if (x === 0) continue;
      for (let q = 0; q < c; q++) C[i * c + q] += x * B[p * c + q];
    }
  }
  return C;
}

/** Squared Euclidean distance between rows of flat arrays. */
export function sqDist(A, ia, B, ib, d) {
  let s = 0;
  for (let k = 0; k < d; k++) {
    const t = A[ia + k] - B[ib + k];
    s += t * t;
  }
  return s;
}
