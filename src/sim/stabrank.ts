import { Circuit, fullMatrix, type GateOp } from '../core/circuit.ts';
import { cliffordPrims, type Prim } from '../core/clifford.ts';
import { circuitUnitary } from './statevector.ts';

/** Stabilizer state with exact global phase in CH form (Bravyi, Browne, Calpin, Campbell, Gosset, Howard 2019):
 *  |phi> = omega U_C U_H |s>, where U_C is a circuit of CX, CZ, S and U_H a layer of Hadamards. */
export class ChForm {
  readonly n: number;
  private g: Uint8Array;
  private f: Uint8Array;
  private m: Uint8Array;
  private gamma: Uint8Array;
  private v: Uint8Array;
  private st: Uint8Array;
  wr = 1;
  wi = 0;
  constructor(n: number) {
    this.n = n;
    this.g = new Uint8Array(n * n);
    this.f = new Uint8Array(n * n);
    this.m = new Uint8Array(n * n);
    for (let i = 0; i < n; i++) this.g[i * n + i] = this.f[i * n + i] = 1;
    this.gamma = new Uint8Array(n);
    this.v = new Uint8Array(n);
    this.st = new Uint8Array(n);
  }
  clone(): ChForm {
    const c = new ChForm(this.n);
    c.g.set(this.g);
    c.f.set(this.f);
    c.m.set(this.m);
    c.gamma.set(this.gamma);
    c.v.set(this.v);
    c.st.set(this.st);
    c.wr = this.wr;
    c.wi = this.wi;
    return c;
  }
  scale(a: number, b: number): void { [this.wr, this.wi] = [this.wr * a - this.wi * b, this.wr * b + this.wi * a]; }
  private iPow(k: number): void {
    const t = ((k % 4) + 4) % 4;
    if (t === 1) this.scale(0, 1);
    else if (t === 2) this.scale(-1, 0);
    else if (t === 3) this.scale(0, -1);
  }
  s(p: number): void {
    const n = this.n;
    for (let j = 0; j < n; j++) this.m[p * n + j] ^= this.g[p * n + j];
    this.gamma[p] = (this.gamma[p] + 3) & 3;
  }
  z(p: number): void { this.s(p); this.s(p); }
  x(p: number): void { this.h(p); this.z(p); this.h(p); }
  cz(p: number, q: number): void {
    const n = this.n;
    for (let j = 0; j < n; j++) {
      this.m[p * n + j] ^= this.g[q * n + j];
      this.m[q * n + j] ^= this.g[p * n + j];
    }
  }
  cx(q: number, r: number): void {
    const n = this.n;
    let d = 0;
    for (let j = 0; j < n; j++) d ^= this.m[q * n + j] & this.f[r * n + j];
    this.gamma[q] = (this.gamma[q] + this.gamma[r] + 2 * d) & 3;
    for (let j = 0; j < n; j++) {
      this.g[r * n + j] ^= this.g[q * n + j];
      this.f[q * n + j] ^= this.f[r * n + j];
      this.m[q * n + j] ^= this.m[r * n + j];
    }
  }
  h(p: number): void {
    const n = this.n;
    const t = new Uint8Array(n);
    const u = new Uint8Array(n);
    let alpha = 0;
    let beta = 0;
    for (let j = 0; j < n; j++) {
      const g = this.g[p * n + j];
      const f = this.f[p * n + j];
      const m = this.m[p * n + j];
      const v = this.v[j];
      const s = this.st[j];
      t[j] = s ^ (g & v);
      u[j] = s ^ (f & (v ^ 1)) ^ (m & v);
      alpha ^= g & (v ^ 1) & s;
      beta ^= (m & (v ^ 1) & s) ^ (f & v & m) ^ (f & v & s);
    }
    this.updateSum(t, u, (this.gamma[p] + 2 * (alpha + beta)) & 3, alpha);
  }
  prim(p: Prim): void {
    if (p[0] === 'cx' || p[0] === 'cz') this[p[0]](p[1], p[2]);
    else this[p[0]](p[1]);
  }
  private sRight(q: number): void {
    const n = this.n;
    for (let i = 0; i < n; i++) {
      const f = this.f[i * n + q];
      this.m[i * n + q] ^= f;
      this.gamma[i] = (this.gamma[i] + 3 * f) & 3;
    }
  }
  private czRight(q: number, r: number): void {
    const n = this.n;
    for (let i = 0; i < n; i++) {
      const a = this.f[i * n + q];
      const b = this.f[i * n + r];
      this.m[i * n + q] ^= b;
      this.m[i * n + r] ^= a;
      this.gamma[i] = (this.gamma[i] + 2 * a * b) & 3;
    }
  }
  private cxRight(q: number, r: number): void {
    const n = this.n;
    for (let i = 0; i < n; i++) {
      this.g[i * n + q] ^= this.g[i * n + r];
      this.f[i * n + r] ^= this.f[i * n + q];
      this.m[i * n + q] ^= this.m[i * n + r];
    }
  }
  /** Replace U_H|s> by (-1)^alpha (|t> + i^delta |u>)/sqrt2 pushed back into CH form. */
  private updateSum(t: Uint8Array, u: Uint8Array, delta: number, alpha: number): void {
    const n = this.n;
    if (alpha) this.scale(-1, 0);
    const i = [1, 0, -1, 0][delta];
    const k = [0, 1, 0, -1][delta];
    const set0: number[] = [];
    const set1: number[] = [];
    for (let j = 0; j < n; j++) if (t[j] !== u[j]) (this.v[j] ? set1 : set0).push(j);
    if (!set0.length && !set1.length) {
      this.st = t;
      this.scale((1 + i) * Math.SQRT1_2, k * Math.SQRT1_2);
      return;
    }
    let q: number;
    if (set0.length) {
      q = set0[0];
      for (const j of set0) if (j !== q) this.cxRight(q, j);
      for (const j of set1) this.czRight(q, j);
    } else {
      q = set1[0];
      for (const j of set1) if (j !== q) this.cxRight(j, q);
    }
    const y = t[q] ? u.slice() : t.slice();
    if (t[q]) y[q] ^= 1;
    const yq = y[q];
    // H^v (|y> + i^delta |1-y>) = omega S^a H^b |c>
    let a: number;
    let b: number;
    let c: number;
    if (!this.v[q]) {
      this.iPow(delta * yq);
      const d = yq ? (4 - delta) & 3 : delta;
      c = d >> 1;
      a = d & 1;
      b = 1;
    } else if (!(delta & 1)) {
      a = b = 0;
      c = delta >> 1;
      if (c & yq) this.scale(-1, 0);
    } else {
      this.scale(Math.SQRT1_2, k * Math.SQRT1_2);
      a = b = 1;
      c = 1 ^ (delta >> 1) ^ yq;
    }
    y[q] = c;
    this.st = y;
    if (a) this.sRight(q);
    this.v[q] = b;
  }
  /** <x|phi>, with x given as a bit function. */
  amplitude(x: (q: number) => number): [number, number] {
    const n = this.n;
    let mu = 0;
    const u = new Uint8Array(n);
    for (let p = 0; p < n; p++) {
      if (!x(p)) continue;
      mu += this.gamma[p];
      let d = 0;
      for (let j = 0; j < n; j++) {
        u[j] ^= this.f[p * n + j];
        d ^= this.m[p * n + j] & u[j];
      }
      mu += 2 * d;
    }
    let hv = 0;
    for (let j = 0; j < n; j++) {
      if (this.v[j]) {
        hv++;
        if (u[j] & this.st[j]) mu += 2;
      } else if (u[j] !== this.st[j]) return [0, 0];
    }
    const s = 2 ** (-hv / 2);
    const r = s * [1, 0, -1, 0][mu & 3];
    const i = s * [0, 1, 0, -1][mu & 3];
    return [r * this.wr - i * this.wi, r * this.wi + i * this.wr];
  }
}

/** Split a Clifford+T gate into generators, marking T-like rotations on a wire. Returns null if it cannot be done. */
export function cliffordTPrims(g: GateOp): (Prim | readonly ['t', number, number])[] | null {
  if (g.controls.length === 0) {
    const q = g.targets[0];
    if (g.name === 't') return [['t', q, 1]];
    if (g.name === 'tdg') return [['t', q, 7]];
    if (g.name === 'p' || g.name === 'rz') {
      const k = Math.round(g.params[0] / (Math.PI / 4));
      if (Math.abs(g.params[0] - (k * Math.PI) / 4) < 1e-9 && k % 2 !== 0) return [['t', q, ((k % 8) + 8) % 8]];
    }
  }
  const c = cliffordPrims(g);
  if (c) return c;
  if (g.controls.length === 2 && (g.name === 'x' || g.name === 'z')) {
    const [a, b] = g.controls;
    const t = g.targets[0];
    const core: (Prim | readonly ['t', number, number])[] = [
      ['cx', b, t], ['t', t, 7], ['cx', a, t], ['t', t, 1], ['cx', b, t], ['t', t, 7], ['cx', a, t],
      ['t', b, 1], ['t', t, 1], ['cx', a, b], ['t', a, 1], ['t', b, 7], ['cx', a, b],
    ];
    return g.name === 'z' ? core : [['h', t], ...core, ['h', t]];
  }
  return null;
}

/** The global phase by which a gate differs from its generators, which are only correct up to that phase. */
function droppedPhase(g: GateOp, prims: readonly (Prim | readonly ['t', number, number])[]): [number, number] {
  const qs = [...g.targets, ...g.controls];
  const want = fullMatrix(g);
  const at = (q: number): number => qs.indexOf(q);
  const c = new Circuit(qs.length);
  for (const p of prims) {
    if (p[0] === 't') c.p((p[2] * Math.PI) / 4, at(p[1]));
    else if (p[0] === 'cx') c.cx(at(p[1]), at(p[2]));
    else if (p[0] === 'cz') c.cz(at(p[1]), at(p[2]));
    else c.add(p[0], [at(p[1])]);
  }
  const got = circuitUnitary(c);
  let re = 0;
  let im = 0;
  for (let k = 0; k < got.re.length; k++) {
    re += want.re[k] * got.re[k] + want.im[k] * got.im[k];
    im += want.im[k] * got.re[k] - want.re[k] * got.im[k];
  }
  const h = Math.hypot(re, im);
  return [re / h, im / h];
}

/** Strong simulation of a Clifford+T circuit. Each T becomes a magic-state gadget on an ancilla; ancillas are
 *  grouped in pairs, and |T>|T> is a sum of two stabilizer states, so t gates cost 2^ceil(t/2) CH-form terms. */
export class StabilizerRank {
  readonly n: number;
  readonly t: number;
  readonly terms: ChForm[] = [];
  private readonly norm: number;
  constructor(c: Circuit, maxT = 24) {
    if (!c.isUnitary()) throw new Error('stabilizer-rank simulation needs a circuit of gates');
    const prims: (Prim | readonly ['t', number, number])[] = [];
    let phase: [number, number] = [1, 0];
    for (const g of c.gates()) {
      const p = cliffordTPrims(g);
      if (!p) throw new Error(`gate ${'c'.repeat(g.controls.length)}${g.name} is outside Clifford+T`);
      prims.push(...p);
      const [a, b] = droppedPhase(g, p);
      phase = [phase[0] * a - phase[1] * b, phase[0] * b + phase[1] * a];
    }
    this.n = c.numQubits;
    this.t = prims.filter((p) => p[0] === 't').length;
    if (this.t > maxT) throw new Error(`${this.t} T gates exceed the limit of ${maxT}`);
    const pairs = Math.ceil(this.t / 2);
    const total = this.n + this.t;
    this.norm = 2 ** (this.t / 2);
    const R = Math.SQRT1_2;
    for (let mask = 0; mask < 2 ** pairs; mask++) {
      const ch = new ChForm(total);
      for (let k = 0; k < pairs; k++) {
        const a = this.n + 2 * k;
        const second = (mask >> k) & 1;
        if (2 * k + 1 < this.t) {
          // |T>|T> = (|00> + i|11>)/2 + e^{i pi/4}(|01> + |10>)/2 ; each half is a Bell-type state of norm 1/sqrt2.
          const b = a + 1;
          ch.h(a);
          if (second) ch.x(b);
          ch.cx(a, b);
          if (!second) ch.s(a);
          if (second) ch.scale(R * R, R * R);
          else ch.scale(R, 0);
        } else {
          // A lone |T> = (|0> + e^{i pi/4}|1>)/sqrt2.
          if (second) {
            ch.x(a);
            ch.scale(R * R, R * R);
          } else ch.scale(R, 0);
        }
      }
      let used = 0;
      for (const p of prims) {
        if (p[0] === 't') {
          // T^k for odd k: the gadget supplies T and the rest is Clifford S^((k-1)/2).
          ch.cx(p[1], this.n + used++);
          for (let j = 0; j < (p[2] - 1) / 2; j++) ch.s(p[1]);
        } else ch.prim(p);
      }
      ch.scale(...phase);
      this.terms.push(ch);
    }
  }
  amplitude(x: number | bigint): [number, number] {
    const b = BigInt(x);
    const bit = (q: number): number => (q < this.n ? Number((b >> BigInt(q)) & 1n) : 0);
    let r = 0;
    let i = 0;
    for (const t of this.terms) {
      const [u, v] = t.amplitude(bit);
      r += u;
      i += v;
    }
    return [r * this.norm, i * this.norm];
  }
}
