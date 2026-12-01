import { Mat } from './matrix.ts';
import type { Rng } from './rng.ts';

/** Hermitian eigendecomposition by cyclic complex Jacobi rotations. H = V diag(w) V^dagger, w ascending. */
export function eigHermitian(h: Mat): { w: Float64Array; v: Mat } {
  const n = h.rows;
  const a = h.clone();
  const v = Mat.id(n);
  let scale = 0;
  for (let k = 0; k < a.re.length; k++) scale = Math.max(scale, Math.abs(a.re[k]!), Math.abs(a.im[k]!));
  for (let sweep = 0; sweep < 80; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++)
      for (let q = p + 1; q < n; q++) {
        const [x, y] = a.get(p, q);
        const r = Math.hypot(x, y);
        off = Math.max(off, r);
        if (r <= 1e-300 || r < 1e-17 * scale) continue;
        const ph = [x / r, y / r] as const; // a_pq = r e^{i phi}
        const tau = (a.get(q, q)[0] - a.get(p, p)[0]) / (2 * r);
        const t = (tau >= 0 ? 1 : -1) / (Math.abs(tau) + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;
        // columns: p' = c p - s e^{-i phi} q ; q' = s e^{i phi} p + c q
        for (const m of [a, v])
          for (let i = 0; i < n; i++) {
            const [pr, pi] = m.get(i, p);
            const [qr, qi] = m.get(i, q);
            m.set(i, p, c * pr - s * (ph[0] * qr + ph[1] * qi), c * pi - s * (ph[0] * qi - ph[1] * qr));
            m.set(i, q, s * (ph[0] * pr - ph[1] * pi) + c * qr, s * (ph[0] * pi + ph[1] * pr) + c * qi);
          }
        for (let i = 0; i < n; i++) {
          const [pr, pi] = a.get(p, i);
          const [qr, qi] = a.get(q, i);
          a.set(p, i, c * pr - s * (ph[0] * qr - ph[1] * qi), c * pi - s * (ph[0] * qi + ph[1] * qr));
          a.set(q, i, s * (ph[0] * pr + ph[1] * pi) + c * qr, s * (ph[0] * pi - ph[1] * pr) + c * qi);
        }
      }
    if (off < 1e-15 * Math.max(scale, 1e-300)) break;
  }
  const idx = [...Array(n).keys()].sort((x, y) => a.get(x, x)[0] - a.get(y, y)[0]);
  const w = new Float64Array(n);
  const vs = new Mat(n, n);
  idx.forEach((s, d) => {
    w[d] = a.get(s, s)[0];
    for (let i = 0; i < n; i++) vs.set(i, d, ...v.get(i, s));
  });
  return { w, v: vs };
}

/** Thin SVD of an m x n matrix by one-sided Jacobi: A = U diag(s) V^dagger, s descending. U is m x r, V n x r, r = min(m, n). */
export function svd(a: Mat): { u: Mat; s: Float64Array; v: Mat } {
  if (a.rows < a.cols) {
    const t = svd(a.dagger());
    return { u: t.v, s: t.s, v: t.u };
  }
  const m = a.rows;
  const n = a.cols;
  // Columns are stored contiguously so the rotation loops are cache friendly.
  const cr = new Float64Array(m * n);
  const ci = new Float64Array(m * n);
  for (let j = 0; j < n; j++)
    for (let i = 0; i < m; i++) {
      cr[j * m + i] = a.re[i * n + j]!;
      ci[j * m + i] = a.im[i * n + j]!;
    }
  const vr = new Float64Array(n * n);
  const vi = new Float64Array(n * n);
  for (let j = 0; j < n; j++) vr[j * n + j] = 1;
  const rotate = (re: Float64Array, im: Float64Array, len: number, p: number, q: number, c: number, s: number, er: number, ei: number): void => {
    for (let i = 0; i < len; i++) {
      const pr = re[p * len + i]!;
      const pi = im[p * len + i]!;
      const qr = re[q * len + i]!;
      const qi = im[q * len + i]!;
      re[p * len + i] = c * pr - s * (er * qr + ei * qi);
      im[p * len + i] = c * pi - s * (er * qi - ei * qr);
      re[q * len + i] = s * (er * pr - ei * pi) + c * qr;
      im[q * len + i] = s * (er * pi + ei * pr) + c * qi;
    }
  };
  for (let sweep = 0; sweep < 60; sweep++) {
    let rotated = false;
    for (let p = 0; p < n; p++)
      for (let q = p + 1; q < n; q++) {
        let pp = 0;
        let qq = 0;
        let x = 0;
        let y = 0;
        for (let i = 0; i < m; i++) {
          const ar = cr[p * m + i]!;
          const ai = ci[p * m + i]!;
          const br = cr[q * m + i]!;
          const bi = ci[q * m + i]!;
          pp += ar * ar + ai * ai;
          qq += br * br + bi * bi;
          x += ar * br + ai * bi; // <p|q>
          y += ar * bi - ai * br;
        }
        const r = Math.hypot(x, y);
        if (r <= 1e-15 * Math.sqrt(pp * qq) || r < 1e-290) continue;
        rotated = true;
        const tau = (qq - pp) / (2 * r);
        const t = (tau >= 0 ? 1 : -1) / (Math.abs(tau) + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        rotate(cr, ci, m, p, q, c, t * c, x / r, y / r);
        rotate(vr, vi, n, p, q, c, t * c, x / r, y / r);
      }
    if (!rotated) break;
  }
  const norms = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    let z = 0;
    for (let i = 0; i < m; i++) z += cr[j * m + i]! ** 2 + ci[j * m + i]! ** 2;
    norms[j] = Math.sqrt(z);
  }
  const idx = [...Array(n).keys()].sort((x, y) => norms[y]! - norms[x]!);
  const u = new Mat(m, n);
  const v = new Mat(n, n);
  const s = new Float64Array(n);
  const top = norms[idx[0]!]!;
  idx.forEach((j, d) => {
    s[d] = norms[j]!;
    for (let i = 0; i < n; i++) v.set(i, d, vr[j * n + i]!, vi[j * n + i]!);
    if (s[d]! > 1e-14 * top && s[d]! > 1e-290) for (let i = 0; i < m; i++) u.set(i, d, cr[j * m + i]! / s[d]!, ci[j * m + i]! / s[d]!);
  });
  completeColumns(u, [...s].map((x) => x > 1e-14 * top && x > 1e-290));
  return { u, s, v };
}

/** Replace columns flagged false by vectors orthonormal to the rest. */
export function completeColumns(u: Mat, ok: boolean[]): void {
  const m = u.rows;
  for (let j = 0; j < u.cols; j++) {
    if (ok[j]) continue;
    let best = -1;
    let bestNorm = -1;
    let bestVec: [Float64Array, Float64Array] | null = null;
    for (let e = 0; e < m; e++) {
      const vr = new Float64Array(m);
      const vi = new Float64Array(m);
      vr[e] = 1;
      for (let pass = 0; pass < 2; pass++)
        for (let k = 0; k < u.cols; k++) {
          if (!ok[k]) continue;
          let x = 0;
          let y = 0;
          for (let i = 0; i < m; i++) {
            const [a, b] = u.get(i, k);
            x += a * vr[i]! + b * vi[i]!;
            y += a * vi[i]! - b * vr[i]!;
          }
          for (let i = 0; i < m; i++) {
            const [a, b] = u.get(i, k);
            vr[i]! -= a * x - b * y;
            vi[i]! -= a * y + b * x;
          }
        }
      let nn = 0;
      for (let i = 0; i < m; i++) nn += vr[i]! ** 2 + vi[i]! ** 2;
      if (nn > bestNorm) {
        bestNorm = nn;
        best = e;
        bestVec = [vr, vi];
      }
      if (nn > 0.5) break;
    }
    if (best < 0 || !bestVec) throw new Error('could not complete an orthonormal basis');
    const r = Math.sqrt(bestNorm);
    for (let i = 0; i < m; i++) u.set(i, j, bestVec[0][i]! / r, bestVec[1][i]! / r);
    ok[j] = true;
  }
}

/** Eigendecomposition of a unitary (or any normal matrix): U = V diag(d) V^dagger. */
export function eigUnitary(u: Mat): { d: [number, number][]; v: Mat } {
  const n = u.rows;
  const ud = u.dagger();
  const herm = u.add(ud).scale(0.5); // cos part
  const anti = u.add(ud.scale(-1)).scale(0, -0.5); // sin part
  // A generic real combination separates every eigenvalue with probability one; keep the best of a few.
  let best: Mat | null = null;
  let bestErr = Infinity;
  for (const mix of [0.7390851, -1.3247179, 0.3063489, 2.2360679]) {
    const { v } = eigHermitian(herm.add(anti.scale(mix)));
    const t = v.dagger().mul(u).mul(v);
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) off = Math.max(off, Math.hypot(...t.get(i, j)));
    if (off < bestErr) {
      bestErr = off;
      best = v;
    }
    if (off < 1e-13) break;
  }
  const t = best!.dagger().mul(u).mul(best!);
  return { d: [...Array(n).keys()].map((i) => t.get(i, i)), v: best! };
}

/** Principal fractional power of a unitary. */
export function unitaryPower(u: Mat, p: number): Mat {
  const { d, v } = eigUnitary(u);
  const n = u.rows;
  const diag = Mat.diag(
    d.map(([x, y]) => {
      let a = Math.atan2(y, x);
      if (a < -Math.PI + 1e-12) a = Math.PI;
      return [Math.cos(a * p), Math.sin(a * p)] as const;
    }),
  );
  if (n === 0) throw new Error('empty unitary');
  return v.mul(diag).mul(v.dagger());
}

/** Haar-random unitary via Gram-Schmidt on a Ginibre matrix. */
export function randomUnitary(n: number, rng: Rng): Mat {
  const m = new Mat(n, n);
  for (let k = 0; k < n * n; k++) {
    m.re[k] = rng.normal();
    m.im[k] = rng.normal();
  }
  for (let j = 0; j < n; j++) {
    for (let pass = 0; pass < 2; pass++)
      for (let k = 0; k < j; k++) {
        let x = 0;
        let y = 0;
        for (let i = 0; i < n; i++) {
          const [a, b] = m.get(i, k);
          const [c, d] = m.get(i, j);
          x += a * c + b * d;
          y += a * d - b * c;
        }
        for (let i = 0; i < n; i++) {
          const [a, b] = m.get(i, k);
          const [c, d] = m.get(i, j);
          m.set(i, j, c - (a * x - b * y), d - (a * y + b * x));
        }
      }
    let nn = 0;
    for (let i = 0; i < n; i++) nn += m.get(i, j)[0] ** 2 + m.get(i, j)[1] ** 2;
    const r = Math.sqrt(nn);
    for (let i = 0; i < n; i++) m.set(i, j, m.get(i, j)[0] / r, m.get(i, j)[1] / r);
  }
  return m;
}

/** Cosine-sine decomposition of an even-dimension unitary:
 *  U = (L0 + L1) [[C, -S], [S, C]] (R0 + R1), with C, S diagonal and non-negative. */
export function csd(u: Mat): { l0: Mat; l1: Mat; c: Float64Array; s: Float64Array; r0: Mat; r1: Mat } {
  const h = u.rows / 2;
  const u00 = u.sub(0, 0, h, h);
  const u01 = u.sub(0, h, h, h);
  const u10 = u.sub(h, 0, h, h);
  const u11 = u.sub(h, h, h, h);
  const f = svd(u00);
  const l0 = f.u;
  const r0 = f.v.dagger();
  // U10 R0^dagger = L1 S : columns are orthogonal with norms s_i.
  const p = u10.mul(f.v);
  const c = new Float64Array(h);
  const s = new Float64Array(h);
  const l1 = new Mat(h, h);
  const ok: boolean[] = [];
  for (let j = 0; j < h; j++) {
    let nn = 0;
    for (let i = 0; i < h; i++) nn += p.get(i, j)[0] ** 2 + p.get(i, j)[1] ** 2;
    const sn = Math.sqrt(nn);
    const g = Math.hypot(f.s[j]!, sn);
    c[j] = f.s[j]! / g;
    s[j] = sn / g;
    ok[j] = sn > 1e-9;
  }
  // Re-orthogonalise the well-conditioned columns (largest sine last in this order, so go backwards).
  for (let j = h - 1; j >= 0; j--) {
    if (!ok[j]) continue;
    for (let i = 0; i < h; i++) l1.set(i, j, p.get(i, j)[0] / s[j]!, p.get(i, j)[1] / s[j]!);
    for (let pass = 0; pass < 2; pass++)
      for (let k = h - 1; k > j; k--) {
        let x = 0;
        let y = 0;
        for (let i = 0; i < h; i++) {
          const [a, b] = l1.get(i, k);
          const [e, g] = l1.get(i, j);
          x += a * e + b * g;
          y += a * g - b * e;
        }
        for (let i = 0; i < h; i++) {
          const [a, b] = l1.get(i, k);
          const [e, g] = l1.get(i, j);
          l1.set(i, j, e - (a * x - b * y), g - (a * y + b * x));
        }
      }
    let nn = 0;
    for (let i = 0; i < h; i++) nn += l1.get(i, j)[0] ** 2 + l1.get(i, j)[1] ** 2;
    const r = Math.sqrt(nn);
    for (let i = 0; i < h; i++) l1.set(i, j, l1.get(i, j)[0] / r, l1.get(i, j)[1] / r);
  }
  completeColumns(l1, ok.slice());
  // R1 rows: from -S R1 = L0^dagger U01 or C R1 = L1^dagger U11, whichever is better conditioned.
  const a = l0.dagger().mul(u01);
  const b = l1.dagger().mul(u11);
  const r1 = new Mat(h, h);
  for (let i = 0; i < h; i++)
    for (let j = 0; j < h; j++) {
      const [x, y] = a.get(i, j);
      const [z, w] = b.get(i, j);
      r1.set(i, j, c[i]! * z - s[i]! * x, c[i]! * w - s[i]! * y);
    }
  return { l0, l1, c, s, r0, r1 };
}
