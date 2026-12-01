import { roundDiv, solveNorm, z2, zw, type Z2, type Zw } from './ring.ts';

/** Ross-Selinger approximation of Rz(theta) over Clifford+T. The grid problem is solved as a closest-vector
 *  search in a four-dimensional lattice (LLL reduction followed by enumeration) instead of grid operators. */

const P = 420n; // fixed-point fraction bits
const ONE = 1n << P;
const fmul = (a: bigint, b: bigint): bigint => (a * b) >> P;
const fdiv = (a: bigint, b: bigint): bigint => (a << P) / b;
function isqrt(n: bigint): bigint {
  if (n < 2n) return n;
  let x = 1n << BigInt((n.toString(2).length + 1) >> 1);
  for (;;) {
    const y = (x + n / x) >> 1n;
    if (y >= x) return x;
    x = y;
  }
}
const fsqrt = (a: bigint): bigint => isqrt(a << P);
export function toFixed(x: number): bigint {
  if (x === 0) return 0n;
  const e = Math.max(-1000, Math.floor(Math.log2(Math.abs(x))) - 52);
  const m = BigInt(Math.round(x / 2 ** e));
  const s = P + BigInt(e);
  return s >= 0n ? m << s : m >> -s;
}
const num = (a: bigint): number => {
  const neg = a < 0n;
  const v = neg ? -a : a;
  const bits = BigInt(Math.max(0, v.toString(2).length - 60));
  const r = Number(v >> bits) * 2 ** (Number(bits) - Number(P));
  return neg ? -r : r;
};
function sinCos(x: bigint): { s: bigint; c: bigint } {
  const r = x >> 24n;
  let s = 0n;
  let c = 0n;
  let t = ONE;
  for (let k = 0n; t !== 0n; k++) {
    if (k % 4n === 0n) c += t;
    else if (k % 4n === 1n) s += t;
    else if (k % 4n === 2n) c -= t;
    else s -= t;
    t = fmul(t, r) / (k + 1n);
  }
  for (let i = 0; i < 24; i++) [s, c] = [2n * fmul(s, c), ONE - 2n * fmul(s, s)];
  return { s, c };
}

type Vec = bigint[];
const dot = (a: Vec, b: Vec): bigint => a.reduce((t, x, i) => t + x * b[i], 0n) >> P;

/** LLL on fixed-point row vectors, delta = 0.99, tracking the integer transform in `coef`. */
function lll(basis: Vec[], coef: Vec[]): void {
  const n = basis.length;
  let k = 1;
  const gso = (): { mu: Vec[]; B: bigint[] } => {
    const star: Vec[] = [];
    const mu: Vec[] = [];
    const B: bigint[] = [];
    for (let i = 0; i < n; i++) {
      let v = basis[i].slice();
      mu.push([]);
      for (let j = 0; j < i; j++) {
        const m = fdiv(dot(basis[i], star[j]), B[j]);
        mu[i].push(m);
        v = v.map((x, t) => x - fmul(m, star[j][t]));
      }
      star.push(v);
      B.push(dot(v, v));
    }
    return { mu, B };
  };
  for (let guard = 0; k < n && guard < 5000; guard++) {
    for (let j = k - 1; j >= 0; j--) {
      const q = roundDiv(gso().mu[k][j], ONE);
      if (q) {
        basis[k] = basis[k].map((x, t) => x - q * basis[j][t]);
        coef[k] = coef[k].map((x, t) => x - q * coef[j][t]);
      }
    }
    const { mu, B } = gso();
    if (100n * (B[k] + fmul(fmul(mu[k][k - 1], mu[k][k - 1]), B[k - 1])) >= 99n * B[k - 1]) k++;
    else {
      [basis[k], basis[k - 1]] = [basis[k - 1], basis[k]];
      [coef[k], coef[k - 1]] = [coef[k - 1], coef[k]];
      k = Math.max(1, k - 1);
    }
  }
}

export interface RzApprox {
  /** Gate names in time order over h, t, s, x, with a global phase e^{i pi phase8 / 4}; phase8 may be a half-integer. */
  gates: ('h' | 't' | 's' | 'x')[];
  phase8: number;
  tCount: number;
  k: number;
  error: number;
  candidates: number;
}

export function gridsynth(theta: number, eps: number): RzApprox {
  if (!(eps >= 1e-30 && eps < 1)) throw new Error('precision must be between 1e-30 and 1');
  // Multiples of pi/4 are exact up to a global phase that no determinant-one word can carry.
  const near = Math.round(theta / (Math.PI / 4));
  const miss = 2 * Math.abs(Math.sin((theta - (near * Math.PI) / 4) / 4));
  if (miss <= eps && Math.abs(near) < 2 ** 40) {
    const j = ((near % 8) + 8) % 8;
    const gates: RzApprox['gates'] = [...Array<'s'>(j >> 1).fill('s'), ...Array<'t'>(j & 1).fill('t')];
    return { gates, phase8: -near / 2, tCount: j & 1, k: 0, error: miss, candidates: 0 };
  }
  const half = sinCos(-toFixed(theta) / 2n);
  const e = toFixed(eps);
  const e2 = fmul(e, e);
  const s2 = fsqrt(2n * ONE);
  const inv = fdiv(ONE, s2);
  // Half-widths of the box that holds the epsilon-region, along and across the direction z = e^{-i theta/2}.
  const hp = e2 / 4n;
  const hq = fsqrt(e2 - fmul(e2, e2) / 4n);
  const emb = (u: Vec): { re: bigint; im: bigint; reC: bigint; imC: bigint } => {
    const bd = (u[1] - u[3]) * inv;
    const bs = (u[1] + u[3]) * inv;
    return { re: u[0] * ONE + bd, im: u[2] * ONE + bs, reC: u[0] * ONE - bd, imC: u[2] * ONE - bs };
  };
  const coords = (u: Vec): Vec => {
    const m = emb(u);
    const p = fmul(m.re, half.c) + fmul(m.im, half.s);
    const q = fmul(m.im, half.c) - fmul(m.re, half.s);
    return [fdiv(p, hp), fdiv(q, hq), m.reC, m.imC];
  };
  const coef: Vec[] = [0, 1, 2, 3].map((i) => [0, 1, 2, 3].map((j) => (i === j ? 1n : 0n)));
  const basis = coef.map(coords);
  lll(basis, coef);
  // Gram-Schmidt of the reduced basis for enumeration.
  const star: Vec[] = [];
  const mu: number[][] = [];
  const B: bigint[] = [];
  for (let i = 0; i < 4; i++) {
    let v = basis[i].slice();
    mu.push([]);
    for (let j = 0; j < i; j++) {
      const m = fdiv(dot(basis[i], star[j]), B[j]);
      mu[i].push(num(m));
      v = v.map((x, t) => x - fmul(m, star[j][t]));
    }
    star.push(v);
    B.push(dot(v, v));
  }
  const Bf = B.map(num);
  const centre = fdiv(ONE - e2 / 4n, hp);
  let candidates = 0;
  for (let k = 0; k < 400; k++) {
    const rootK = k % 2 ? s2 << BigInt((k - 1) / 2) : ONE << BigInt(k / 2);
    const target: Vec = [fmul(centre, rootK), 0n, 0n, 0n];
    // Nearest-plane point, then the residual target in floating point.
    let rest = target;
    const x0: Vec = [0n, 0n, 0n, 0n];
    for (let i = 3; i >= 0; i--) {
      const c = roundDiv(fdiv(dot(rest, star[i]), B[i]), ONE);
      rest = rest.map((x, t) => x - c * basis[i][t]);
      x0[i] = c;
    }
    const off = star.map((s, i) => num(fdiv(dot(rest, s), B[i])));
    const bound = 3.0001 * 2 ** k;
    const hits: { d: number; u: Vec }[] = [];
    const y = [0, 0, 0, 0];
    const rec = (i: number, used: number): void => {
      if (i < 0) {
        const u = [0n, 0n, 0n, 0n];
        for (let a = 0; a < 4; a++) for (let t = 0; t < 4; t++) u[t] += (x0[a] + BigInt(y[a])) * coef[a][t];
        hits.push({ d: used, u });
        return;
      }
      let c = off[i];
      for (let j = i + 1; j < 4; j++) c -= y[j] * mu[j][i];
      const r = Math.sqrt(Math.max(0, (bound - used) / Bf[i]));
      // Nearest values first, so the cap keeps the points closest to the centre of the region.
      const mid = Math.round(c);
      const turn = c >= mid ? 1 : -1;
      for (let s = 0; hits.length < 2000; s++) {
        const v = mid + turn * (s % 2 ? (s + 1) / 2 : -s / 2);
        if (Math.abs(v - c) > r) break;
        y[i] = v;
        rec(i - 1, used + (v - c) ** 2 * Bf[i]);
      }
      y[i] = 0;
    };
    rec(3, 0);
    hits.sort((a, b) => a.d - b.d);
    const limit = fmul(ONE - e2 / 2n, rootK);
    for (const { u } of hits) {
      const m = emb(u);
      if (fmul(m.re, half.c) + fmul(m.im, half.s) < limit) continue;
      const uu: Zw = [u[0], u[1], u[2], u[3]];
      const xi: Z2 = z2.sub([1n << BigInt(k), 0n], zw.abs2(uu));
      if (z2.sign(xi) < 0 || z2.sign(z2.conj(xi)) < 0) continue;
      candidates++;
      const t = solveNorm(xi);
      if (!t) continue;
      const w = exactSynth(uu, t, k);
      const overlap = fdiv(fmul(m.re, half.c) + fmul(m.im, half.s), rootK);
      // Operator norm distance for unit-determinant matrices: sqrt(2 - 2 Re(u z*)).
      return { ...w, k, error: num(fsqrt(2n * ONE - 2n * overlap > 0n ? 2n * (ONE - overlap) : 0n)), candidates };
    }
  }
  throw new Error('no approximation found');
}

const H_T = (u: Zw, t: Zw, j: number): [Zw, Zw] => {
  const r = zw.timesOmega(t, j);
  return [zw.add(u, r), zw.sub(u, r)];
};
/** Power of sqrt2 in the denominator of |u|^2 for u / sqrt2^k. */
function sde(u: Zw, k: number): number {
  if (zw.isZero(u)) return 0;
  let v = zw.abs2(u);
  let m = 2 * k;
  for (let q = z2.div(v, [0n, 1n]); q && m > 0; q = z2.div(v, [0n, 1n])) {
    v = q;
    m--;
  }
  return m;
}

/** Exact synthesis of [[u, -t*], [t, u*]] / sqrt2^k: peel off H T^j syllables that shrink the denominator. */
export function exactSynth(u0: Zw, t0: Zw, k0: number): Pick<RzApprox, 'gates' | 'phase8' | 'tCount'> {
  let u = u0;
  let t = t0;
  let k = k0;
  const js: number[] = []; // applied left-multiplications: H T^j
  const norm = (a: Zw, b: Zw, kk: number): [Zw, Zw, number] => {
    while (kk > 0) {
      const x = zw.halve(a);
      const y = zw.halve(b);
      if (!x || !y) break;
      a = x;
      b = y;
      kk--;
    }
    return [a, b, kk];
  };
  [u, t, k] = norm(u, t, k);
  while (k > 0) {
    const now = sde(u, k);
    // Breadth-first over short syllable strings until one lowers the exponent.
    let frontier: { u: Zw; t: Zw; k: number; w: number[] }[] = [{ u, t, k, w: [] }];
    let found: (typeof frontier)[0] | null = null;
    for (let depth = 0; depth < 4 && !found; depth++) {
      const next: typeof frontier = [];
      for (const f of frontier) {
        for (let j = 0; j < 8 && !found; j++) {
          const [a, b] = H_T(f.u, f.t, j);
          const [x, y, kk] = norm(a, b, f.k + 1);
          const cand = { u: x, t: y, k: kk, w: [...f.w, j] };
          if (kk === 0 || (sde(x, kk) < now && kk <= k)) found = cand;
          next.push(cand);
        }
        if (found) break;
      }
      frontier = next;
    }
    if (!found) throw new Error('exact synthesis made no progress');
    ({ u, t, k } = found);
    js.push(...found.w);
  }
  // Column is now a single power of omega; move it to the top if needed (X = H T^4 H).
  let flip = false;
  if (zw.isZero(u)) {
    flip = true;
    [u, t] = [t, u];
  }
  let m = 0;
  while (!(u[0] === 1n && u[1] === 0n && u[2] === 0n && u[3] === 0n)) {
    u = zw.timesOmega(u, 1);
    m++;
  }
  // Remaining matrix R = [X] (H T^jn) ... (H T^j1) U has first column (w^-m, 0) and determinant det.
  // Each H contributes -1 and T^j contributes w^j; the flip contributes -1.
  let det = flip ? 4 : 0;
  for (const j of js) det += 4 + j;
  const top = -m;
  const bottom = det + m; // top + bottom = det (powers of omega)
  // U = (T^-j1 H) ... (T^-jn H) [X] diag(w^top, w^bottom)
  const word: string[] = [];
  const tpow = (j: number): void => {
    const r = ((j % 8) + 8) % 8;
    for (let i = 0; i < r >> 1; i++) word.push('s');
    if (r & 1) word.push('t');
  };
  // Time order: diagonal first.
  tpow(bottom - top);
  if (flip) word.push('x');
  for (let i = js.length - 1; i >= 0; i--) {
    word.push('h');
    tpow(-js[i]);
  }
  const gates = word as RzApprox['gates'];
  return { gates, phase8: ((top % 8) + 8) % 8, tCount: gates.filter((g) => g === 't').length };
}
