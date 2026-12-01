import { fullMatrix, opMatrix, type Circuit, type GateOp } from '../core/circuit.ts';
import { Mat } from '../core/matrix.ts';
import type { Rng } from '../core/rng.ts';

export const MAX_QUBITS = 24;

/** Dense state vector. Qubit 0 is the least significant bit of the basis index. */
export class StateVector {
  readonly n: number;
  readonly re: Float64Array;
  readonly im: Float64Array;
  constructor(n: number, basis = 0) {
    if (n > MAX_QUBITS) throw new Error(`a dense state of ${n} qubits needs ${2 ** (n - 26)} GiB; the limit is ${MAX_QUBITS} qubits`);
    this.n = n;
    this.re = new Float64Array(2 ** n);
    this.im = new Float64Array(2 ** n);
    this.re[basis] = 1;
  }
  clone(): StateVector {
    const c = new StateVector(this.n);
    c.re.set(this.re);
    c.im.set(this.im);
    return c;
  }
  /** Apply a 2x2 matrix to qubit q where every bit of cmask is set. */
  apply1(m: Mat, q: number, cmask = 0): void {
    const { re, im } = this;
    const N = re.length;
    const bit = 2 ** q;
    const [ar, br, cr, dr] = m.re;
    const [ai, bi, ci, di] = m.im;
    const diag = br === 0 && bi === 0 && cr === 0 && ci === 0;
    if (diag && ar === 1 && ai === 0) {
      const need = cmask | bit;
      if (cmask === 0) {
        for (let base = bit; base < N; base += 2 * bit)
          for (let i = base; i < base + bit; i++) {
            const x = re[i];
            const y = im[i];
            re[i] = dr * x - di * y;
            im[i] = dr * y + di * x;
          }
        return;
      }
      for (let i = need; i < N; i = (i + 1) | need) {
        const x = re[i];
        const y = im[i];
        re[i] = dr * x - di * y;
        im[i] = dr * y + di * x;
      }
      return;
    }
    if (cmask === 0) {
      for (let base = 0; base < N; base += 2 * bit)
        for (let i = base; i < base + bit; i++) {
          const j = i + bit;
          const x = re[i];
          const y = im[i];
          const u = re[j];
          const v = im[j];
          re[i] = ar * x - ai * y + br * u - bi * v;
          im[i] = ar * y + ai * x + br * v + bi * u;
          re[j] = cr * x - ci * y + dr * u - di * v;
          im[j] = cr * y + ci * x + dr * v + di * u;
        }
      return;
    }
    for (let j = cmask | bit; j < N; j = (j + 1) | cmask | bit) {
      const i = j ^ bit;
      const x = re[i];
      const y = im[i];
      const u = re[j];
      const v = im[j];
      re[i] = ar * x - ai * y + br * u - bi * v;
      im[i] = ar * y + ai * x + br * v + bi * u;
      re[j] = cr * x - ci * y + dr * u - di * v;
      im[j] = cr * y + ci * x + dr * v + di * u;
    }
  }
  /** Unrolled kernel for a dense 4x4 matrix; `lo` is the low bit of the matrix index. */
  private apply2(m: Mat, lo: number, hi: number): void {
    const { re, im } = this;
    const N = re.length;
    const A = 1 << lo;
    const B = 1 << hi;
    const small = Math.min(A, B);
    const large = Math.max(A, B);
    const [a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3] = m.re;
    const [e0, e1, e2, e3, f0, f1, f2, f3, g0, g1, g2, g3, h0, h1, h2, h3] = m.im;
    for (let top = 0; top < N; top += 2 * large)
      for (let mid = top; mid < top + large; mid += 2 * small)
        for (let i = mid; i < mid + small; i++) {
          const j = i + A;
          const k = i + B;
          const l = j + B;
          const x0 = re[i];
          const y0 = im[i];
          const x1 = re[j];
          const y1 = im[j];
          const x2 = re[k];
          const y2 = im[k];
          const x3 = re[l];
          const y3 = im[l];
          re[i] = a0 * x0 - e0 * y0 + a1 * x1 - e1 * y1 + a2 * x2 - e2 * y2 + a3 * x3 - e3 * y3;
          im[i] = a0 * y0 + e0 * x0 + a1 * y1 + e1 * x1 + a2 * y2 + e2 * x2 + a3 * y3 + e3 * x3;
          re[j] = b0 * x0 - f0 * y0 + b1 * x1 - f1 * y1 + b2 * x2 - f2 * y2 + b3 * x3 - f3 * y3;
          im[j] = b0 * y0 + f0 * x0 + b1 * y1 + f1 * x1 + b2 * y2 + f2 * x2 + b3 * y3 + f3 * x3;
          re[k] = c0 * x0 - g0 * y0 + c1 * x1 - g1 * y1 + c2 * x2 - g2 * y2 + c3 * x3 - g3 * y3;
          im[k] = c0 * y0 + g0 * x0 + c1 * y1 + g1 * x1 + c2 * y2 + g2 * x2 + c3 * y3 + g3 * x3;
          re[l] = d0 * x0 - h0 * y0 + d1 * x1 - h1 * y1 + d2 * x2 - h2 * y2 + d3 * x3 - h3 * y3;
          im[l] = d0 * y0 + h0 * x0 + d1 * y1 + h1 * x1 + d2 * y2 + h2 * x2 + d3 * y3 + h3 * x3;
        }
  }
  /** Apply a dense 2^k matrix; qs[0] is the low bit of the matrix index. The matrix need not be unitary. */
  applyK(m: Mat, qs: readonly number[], cmask = 0): void {
    const k = qs.length;
    if (k === 1) return this.apply1(m, qs[0], cmask);
    if (k === 2 && cmask === 0) return this.apply2(m, qs[0], qs[1]);
    const { re, im } = this;
    const d = 2 ** k;
    const off = new Int32Array(d);
    for (let i = 0; i < d; i++) for (let b = 0; b < k; b++) if ((i >> b) & 1) off[i] |= 1 << qs[b];
    const tmask = off[d - 1];
    const tr = new Float64Array(d);
    const ti = new Float64Array(d);
    const { re: mr, im: mi } = m;
    const N = re.length;
    const skip = tmask;
    // Iterate over every index with all target bits clear.
    for (let i = 0; i < N; i = ((i | skip) + 1) & ~skip) {
      if ((i & cmask) === cmask) {
        for (let a = 0; a < d; a++) {
          tr[a] = re[i + off[a]];
          ti[a] = im[i + off[a]];
        }
        for (let a = 0; a < d; a++) {
          let x = 0;
          let y = 0;
          const row = a * d;
          for (let b = 0; b < d; b++) {
            const u = mr[row + b];
            const v = mi[row + b];
            x += u * tr[b] - v * ti[b];
            y += u * ti[b] + v * tr[b];
          }
          re[i + off[a]] = x;
          im[i + off[a]] = y;
        }
      }
      if ((i | skip) + 1 >= N) break;
    }
  }
  apply(g: GateOp): void {
    let cmask = 0;
    for (const c of g.controls) cmask |= 1 << c;
    if (g.name === 'id') return;
    if (g.name === 'gphase') {
      const c = Math.cos(g.params[0]);
      const s = Math.sin(g.params[0]);
      for (let i = cmask; i < this.re.length; i = (i + 1) | cmask) {
        const x = this.re[i];
        const y = this.im[i];
        this.re[i] = c * x - s * y;
        this.im[i] = c * y + s * x;
      }
      return;
    }
    if (g.name === 'swap') {
      const a = 1 << g.targets[0];
      const b = 1 << g.targets[1];
      const need = cmask | a;
      for (let i = need; i < this.re.length; i = (i + 1) | need) {
        if (i & b) continue;
        const j = i ^ a ^ b;
        const x = this.re[i];
        const y = this.im[i];
        this.re[i] = this.re[j];
        this.im[i] = this.im[j];
        this.re[j] = x;
        this.im[j] = y;
      }
      return;
    }
    this.applyK(opMatrix(g), g.targets, cmask);
  }
  norm(): number {
    let s = 0;
    for (let i = 0; i < this.re.length; i++) s += this.re[i] ** 2 + this.im[i] ** 2;
    return s;
  }
  scale(f: number): void {
    for (let i = 0; i < this.re.length; i++) {
      this.re[i] *= f;
      this.im[i] *= f;
    }
  }
  probOne(q: number): number {
    const bit = 1 << q;
    let p = 0;
    for (let i = bit; i < this.re.length; i = (i + 1) | bit) p += this.re[i] ** 2 + this.im[i] ** 2;
    return p;
  }
  /** Project qubit q onto a value and renormalise. */
  project(q: number, value: 0 | 1): void {
    const bit = 1 << q;
    for (let i = 0; i < this.re.length; i++) if ((i & bit ? 1 : 0) !== value) this.re[i] = this.im[i] = 0;
    this.scale(1 / Math.sqrt(this.norm()));
  }
  measure(q: number, rng: Rng): 0 | 1 {
    const p1 = this.probOne(q);
    const v: 0 | 1 = rng.next() < p1 / this.norm() ? 1 : 0;
    this.project(q, v);
    return v;
  }
  reset(q: number, rng: Rng): void {
    if (this.measure(q, rng)) this.apply({ kind: 'gate', name: 'x', params: [], targets: [q], controls: [] });
  }
  probabilities(): Float64Array {
    return this.re.map((x, i) => x * x + this.im[i] ** 2);
  }
  inner(b: StateVector): [number, number] {
    let x = 0;
    let y = 0;
    for (let i = 0; i < this.re.length; i++) {
      x += this.re[i] * b.re[i] + this.im[i] * b.im[i];
      y += this.re[i] * b.im[i] - this.im[i] * b.re[i];
    }
    return [x, y];
  }
  /** Expectation of a Pauli string such as "XZIY"; character i acts on qubit i. */
  expectation(pauli: string): number {
    const c = this.clone();
    [...pauli].forEach((p, q) => {
      if (p !== 'I') c.apply({ kind: 'gate', name: p.toLowerCase() as 'x' | 'y' | 'z', params: [], targets: [q], controls: [] });
    });
    return this.inner(c)[0];
  }
  /** Reduced density matrix of one or more qubits (qs[0] is the low bit). */
  reduced(qs: readonly number[]): Mat {
    const k = qs.length;
    const d = 2 ** k;
    const out = new Mat(d, d);
    const off = new Int32Array(d);
    for (let i = 0; i < d; i++) for (let b = 0; b < k; b++) if ((i >> b) & 1) off[i] |= 1 << qs[b];
    const mask = off[d - 1];
    for (let i = 0; i < this.re.length; i++) {
      if (i & mask) continue;
      for (let a = 0; a < d; a++) {
        const x = this.re[i + off[a]];
        const y = this.im[i + off[a]];
        for (let b = 0; b < d; b++) {
          const u = this.re[i + off[b]];
          const v = this.im[i + off[b]];
          out.re[a * d + b] += x * u + y * v;
          out.im[a * d + b] += y * u - x * v;
        }
      }
    }
    return out;
  }
  static run(c: Circuit, fuse = true, basis = 0): StateVector {
    const s = new StateVector(c.numQubits, basis);
    if (!c.isUnitary()) throw new Error('circuit contains measurement, reset or control flow; use the shot runner');
    for (const g of fuse ? fuseGates(c.gates()) : c.gates()) s.apply(g);
    return s;
  }
}

/** Rough cost of a gate in complex multiplications per amplitude, plus a constant for the memory pass. */
function kernelCost(g: GateOp): number {
  const pass = 0.6;
  if (g.name === 'gphase' || g.name === 'swap') return pass + 0.3;
  const share = 2 ** -g.controls.length;
  const m = opMatrix(g);
  if (m.rows > 2) return pass + m.rows * share;
  const diagonal = m.re[1] === 0 && m.im[1] === 0 && m.re[2] === 0 && m.im[2] === 0;
  return pass + (diagonal ? (m.re[0] === 1 && m.im[0] === 0 ? 0.5 : 2) : 2) * share;
}

/** Gate fusion: collect blocks of up to `width` qubits, letting gates on other qubits pass, and multiply a
 *  block into one matrix when a single dense pass is cheaper than the gates it replaces. */
export function fuseGates(gates: GateOp[], width = 2): GateOp[] {
  interface Block { qs: number[]; gates: GateOp[] }
  const out: GateOp[] = [];
  const active = new Map<number, Block>();
  const close = (b: Block): void => {
    for (const q of b.qs) active.delete(q);
    const one = b.qs.length === 1;
    const dense = 0.6 + 2 ** b.qs.length;
    const apart = b.gates.reduce((s, g) => s + kernelCost(g), 0);
    if (b.gates.length > 1 && (one || dense < apart)) out.push(blockUnitary(b.gates, [...b.qs].sort((x, y) => x - y)));
    else out.push(...b.gates);
  };
  for (const g of gates) {
    const qs = [...g.targets, ...g.controls];
    if (qs.length === 0) {
      out.push(g);
      continue;
    }
    const touched = [...new Set(qs.map((q) => active.get(q)).filter((b) => b !== undefined))];
    const union = [...new Set([...qs, ...touched.flatMap((b) => b.qs)])];
    if (union.length <= width) {
      const block: Block = { qs: union, gates: [...touched.flatMap((b) => b.gates), g] };
      for (const q of union) active.set(q, block);
    } else {
      for (const b of touched) close(b);
      if (qs.length > width) out.push(g);
      else {
        const block: Block = { qs, gates: [g] };
        for (const q of qs) active.set(q, block);
      }
    }
  }
  for (const b of new Set(active.values())) close(b);
  return out;
}

/** Multiply gates into one unitary on the given qubits. */
export function blockUnitary(block: readonly GateOp[], qs: number[]): GateOp {
  const pos = new Map(qs.map((q, i) => [q, i]));
  const d = 2 ** qs.length;
  const m = new Mat(d, d);
  for (let col = 0; col < d; col++) {
    const s = new StateVector(qs.length, col);
    for (const g of block) s.apply({ ...g, targets: g.targets.map((q) => pos.get(q)!), controls: g.controls.map((q) => pos.get(q)!) });
    for (let r = 0; r < d; r++) m.set(r, col, s.re[r], s.im[r]);
  }
  return { kind: 'gate', name: 'unitary', params: [], targets: qs, controls: [], matrix: m };
}

/** Full unitary of a gate-only circuit. */
export function circuitUnitary(c: Circuit): Mat {
  if (c.numQubits > 10) throw new Error('a dense unitary is limited to 10 qubits');
  if (!c.isUnitary()) throw new Error('only a circuit of gates has a unitary');
  return blockUnitary(c.gates(), [...Array(c.numQubits).keys()]).matrix!;
}

/** Slow reference: embed every gate as a full 2^n matrix and multiply. Used only as an oracle by tests. */
export function naiveUnitary(c: Circuit): Mat {
  const N = 2 ** c.numQubits;
  let total = Mat.id(N);
  for (const g of c.gates()) {
    const m = fullMatrix(g);
    const qs = [...g.targets, ...g.controls];
    const big = new Mat(N, N);
    for (let col = 0; col < N; col++) {
      let sub = 0;
      qs.forEach((q, b) => (sub |= ((col >> q) & 1) << b));
      let rest = col;
      for (const q of qs) rest &= ~(1 << q);
      for (let r = 0; r < m.rows; r++) {
        let row = rest;
        qs.forEach((q, b) => (row |= ((r >> b) & 1) << q));
        big.set(row, col, ...m.get(r, sub));
      }
    }
    total = big.mul(total);
  }
  return total;
}
