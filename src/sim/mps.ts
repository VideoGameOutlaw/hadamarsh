import { fullMatrix, opMatrix, type Circuit, type GateOp } from '../core/circuit.ts';
import { svd } from '../core/linalg.ts';
import { Mat } from '../core/matrix.ts';
import { Rng } from '../core/rng.ts';
import { lowerGate } from '../compile/lower.ts';
import { bitString, interpret, measurementsTerminal, type Counts } from './runner.ts';

/** Matrix product state in mixed-canonical form. Site tensors have shape (l, 2, r), index (a * 2 + s) * r + b. */
interface Site {
  l: number;
  r: number;
  m: Mat; // (2l) x r
}

export interface MpsOptions {
  maxBond?: number;
  /** Discard singular values while the discarded weight of one split stays under this. */
  cutoff?: number;
}

export class Mps {
  readonly n: number;
  private sites: Site[];
  private center = 0;
  private readonly maxBond: number;
  private readonly cutoff: number;
  /** Sum of discarded weights over every split. */
  truncation = 0;
  /** Product of kept weights: an estimate of |<exact|mps>|^2. */
  fidelity = 1;
  peakBond = 1;
  constructor(n: number, opt: MpsOptions = {}) {
    this.n = n;
    this.maxBond = opt.maxBond ?? 64;
    this.cutoff = opt.cutoff ?? 1e-20;
    this.sites = Array.from({ length: n }, () => ({ l: 1, r: 1, m: Mat.of([[1], [0]]) }));
  }
  clone(): Mps {
    const c = new Mps(this.n, { maxBond: this.maxBond, cutoff: this.cutoff });
    c.sites = this.sites.map((s) => ({ l: s.l, r: s.r, m: s.m.clone() }));
    c.center = this.center;
    c.truncation = this.truncation;
    c.fidelity = this.fidelity;
    c.peakBond = this.peakBond;
    return c;
  }
  bonds(): number[] {
    return this.sites.slice(0, -1).map((s) => s.r);
  }
  /** (2l) x r matrix reshaped to l x (2r). */
  private static wide(s: Site): Mat {
    const out = new Mat(s.l, 2 * s.r);
    for (let a = 0; a < s.l; a++) for (let p = 0; p < 2; p++) for (let b = 0; b < s.r; b++) out.set(a, p * s.r + b, ...s.m.get(a * 2 + p, b));
    return out;
  }
  private static narrow(m: Mat, r: number): Mat {
    const out = new Mat(2 * m.rows, r);
    for (let a = 0; a < m.rows; a++) for (let p = 0; p < 2; p++) for (let b = 0; b < r; b++) out.set(a * 2 + p, b, ...m.get(a, p * r + b));
    return out;
  }
  private moveCenter(to: number): void {
    while (this.center < to) {
      const s = this.sites[this.center];
      const { u, s: sv, v } = svd(s.m);
      const k = keepNonzero(sv);
      const t = this.sites[this.center + 1];
      const rest = new Mat(k, s.r);
      const vd = v.dagger();
      for (let i = 0; i < k; i++) for (let j = 0; j < s.r; j++) rest.set(i, j, vd.get(i, j)[0] * sv[i], vd.get(i, j)[1] * sv[i]);
      this.sites[this.center] = { l: s.l, r: k, m: u.sub(0, 0, s.m.rows, k) };
      this.sites[this.center + 1] = { l: k, r: t.r, m: Mps.narrow(rest.mul(Mps.wide(t)), t.r) };
      this.center++;
    }
    while (this.center > to) {
      const s = this.sites[this.center];
      const { u, s: sv, v } = svd(Mps.wide(s));
      const k = keepNonzero(sv);
      const t = this.sites[this.center - 1];
      const us = new Mat(s.l, k);
      for (let i = 0; i < s.l; i++) for (let j = 0; j < k; j++) us.set(i, j, u.get(i, j)[0] * sv[j], u.get(i, j)[1] * sv[j]);
      this.sites[this.center] = { l: k, r: s.r, m: Mps.narrow(v.dagger().sub(0, 0, k, 2 * s.r), s.r) };
      this.sites[this.center - 1] = { l: t.l, r: k, m: t.m.mul(us) };
      this.center--;
    }
  }
  private apply1(m: Mat, q: number): void {
    const s = this.sites[q];
    const out = new Mat(2 * s.l, s.r);
    for (let a = 0; a < s.l; a++) out.paste(2 * a, 0, m.mul(s.m.sub(2 * a, 0, 2, s.r)));
    this.sites[q] = { l: s.l, r: s.r, m: out };
  }
  /** 4x4 matrix on sites (q, q+1); site q is the low bit. */
  private applyPair(m: Mat, q: number): void {
    this.moveCenter(q);
    const A = this.sites[q];
    const B = this.sites[q + 1];
    const th = A.m.mul(Mps.wide(B)); // (2l) x (2r)
    const out = new Mat(2 * A.l, 2 * B.r);
    for (let a = 0; a < A.l; a++)
      for (let b = 0; b < B.r; b++)
        for (let o = 0; o < 4; o++) {
          let x = 0;
          let y = 0;
          for (let i = 0; i < 4; i++) {
            const [u, v] = m.get(o, i);
            if (u === 0 && v === 0) continue;
            const [c, d] = th.get(a * 2 + (i & 1), (i >> 1) * B.r + b);
            x += u * c - v * d;
            y += u * d + v * c;
          }
          out.set(a * 2 + (o & 1), (o >> 1) * B.r + b, x, y);
        }
    const f = svd(out);
    let total = 0;
    for (const s of f.s) total += s * s;
    let k = keepNonzero(f.s);
    let lost = 0;
    while (k > 1) {
      const w = f.s[k - 1] ** 2;
      if (k > this.maxBond || (lost + w) / total <= this.cutoff) {
        lost += w;
        k--;
      } else break;
    }
    const kept = total - lost;
    if (lost > 0) {
      this.truncation += lost / total;
      this.fidelity *= kept / total;
    }
    const norm = Math.sqrt(total / kept);
    const vd = f.v.dagger();
    const right = new Mat(k, 2 * B.r);
    for (let i = 0; i < k; i++) for (let j = 0; j < 2 * B.r; j++) right.set(i, j, vd.get(i, j)[0] * f.s[i] * norm, vd.get(i, j)[1] * f.s[i] * norm);
    this.sites[q] = { l: A.l, r: k, m: f.u.sub(0, 0, 2 * A.l, k) };
    this.sites[q + 1] = { l: k, r: B.r, m: Mps.narrow(right, B.r) };
    this.center = q + 1;
    this.peakBond = Math.max(this.peakBond, k);
  }
  apply(g: GateOp): void {
    const qs = [...g.targets, ...g.controls];
    if (g.name === 'id') return;
    if (qs.length === 0) {
      this.sites[this.center].m = this.sites[this.center].m.scale(Math.cos(g.params[0]), Math.sin(g.params[0]));
      return;
    }
    if (qs.length === 1 && g.name === 'gphase') return this.apply1(Mat.diag([[1, 0], [Math.cos(g.params[0]), Math.sin(g.params[0])]]), qs[0]);
    if (qs.length === 1) return this.apply1(opMatrix(g), qs[0]);
    if (qs.length > 2) {
      for (const p of lowerGate(g, this.n)) this.apply(p);
      return;
    }
    let m = g.name === 'gphase' ? Mat.diag([[1, 0], [1, 0], [1, 0], [Math.cos(g.params[0]), Math.sin(g.params[0])]]) : fullMatrix(g);
    let [lo, hi] = qs;
    if (lo > hi) {
      m = SWAP.mul(m).mul(SWAP);
      [lo, hi] = [hi, lo];
    }
    for (let k = hi - 1; k > lo; k--) this.applyPair(SWAP, k);
    this.applyPair(m, lo);
    for (let k = lo + 1; k < hi; k++) this.applyPair(SWAP, k);
  }
  probOne(q: number): number {
    this.moveCenter(q);
    const s = this.sites[q];
    let p = 0;
    let t = 0;
    for (let a = 0; a < s.l; a++)
      for (let b = 0; b < s.r; b++) {
        t += s.m.get(2 * a, b)[0] ** 2 + s.m.get(2 * a, b)[1] ** 2;
        p += s.m.get(2 * a + 1, b)[0] ** 2 + s.m.get(2 * a + 1, b)[1] ** 2;
      }
    return p / (p + t);
  }
  measure(q: number, rng: Rng): 0 | 1 {
    const p1 = this.probOne(q);
    const v: 0 | 1 = rng.next() < p1 ? 1 : 0;
    const f = 1 / Math.sqrt(v ? p1 : 1 - p1);
    this.apply1(v ? Mat.of([[0, 0], [0, f]]) : Mat.of([[f, 0], [0, 0]]), q);
    return v;
  }
  reset(q: number, rng: Rng): void {
    if (this.measure(q, rng)) this.apply1(Mat.of([[0, 1], [1, 0]]), q);
  }
  amplitude(bits: (q: number) => number): [number, number] {
    let v = Mat.of([[1]]);
    for (let q = 0; q < this.n; q++) {
      const s = this.sites[q];
      const m = new Mat(s.l, s.r);
      const p = bits(q);
      for (let a = 0; a < s.l; a++) for (let b = 0; b < s.r; b++) m.set(a, b, ...s.m.get(2 * a + p, b));
      v = v.mul(m);
    }
    return v.get(0, 0);
  }
  norm(): number {
    const s = this.sites[this.center];
    let t = 0;
    for (let k = 0; k < s.m.re.length; k++) t += s.m.re[k] ** 2 + s.m.im[k] ** 2;
    return t;
  }
  /** Draw one sample of all qubits without changing the state. */
  sample(rng: Rng): Uint8Array {
    this.moveCenter(0);
    const bits = new Uint8Array(this.n);
    let v = Mat.of([[1]]);
    for (let q = 0; q < this.n; q++) {
      const s = this.sites[q];
      const w: Mat[] = [];
      const p: number[] = [];
      for (let b = 0; b < 2; b++) {
        const m = new Mat(s.l, s.r);
        for (let a = 0; a < s.l; a++) for (let c = 0; c < s.r; c++) m.set(a, c, ...s.m.get(2 * a + b, c));
        const r = v.mul(m);
        let t = 0;
        for (let k = 0; k < r.re.length; k++) t += r.re[k] ** 2 + r.im[k] ** 2;
        w.push(r);
        p.push(t);
      }
      const one = rng.next() * (p[0] + p[1]) < p[1] ? 1 : 0;
      bits[q] = one;
      v = w[one].scale(1 / Math.sqrt(p[one]));
    }
    return bits;
  }
}

const SWAP = Mat.of([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]);

function keepNonzero(s: Float64Array): number {
  let k = s.length;
  while (k > 1 && s[k - 1] < 1e-13 * s[0]) k--;
  return k;
}

export function runMps(c: Circuit, shots: number, seed = 1, opt: MpsOptions = {}): Counts & { fidelity: number; truncation: number; peakBond: number } {
  const rng = new Rng(seed);
  const counts: Record<string, number> = {};
  const add = (b: ArrayLike<number>): void => {
    const k = bitString(b);
    counts[k] = (counts[k] ?? 0) + 1;
  };
  let fidelity = 1;
  let truncation = 0;
  let peakBond = 1;
  if (measurementsTerminal(c)) {
    const s = new Mps(c.numQubits, opt);
    for (const g of c.gates()) s.apply(g);
    for (let k = 0; k < shots; k++) {
      const raw = s.sample(rng);
      const bits = new Uint8Array(c.numBits);
      for (const o of c.ops) if (o.kind === 'measure') bits[o.bit] = raw[o.qubit];
      add(bits);
    }
    ({ fidelity, truncation, peakBond } = s);
  } else
    for (let k = 0; k < shots; k++) {
      const s = new Mps(c.numQubits, opt);
      const { bits } = interpret(c, { gate: (g) => s.apply(g), measure: (q) => s.measure(q, rng), reset: (q) => s.reset(q, rng) });
      add(bits);
      fidelity = Math.min(fidelity, s.fidelity);
      truncation = Math.max(truncation, s.truncation);
      peakBond = Math.max(peakBond, s.peakBond);
    }
  return { shots, counts, method: 'matrix product state', fidelity, truncation, peakBond };
}
