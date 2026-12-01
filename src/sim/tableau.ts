import type { Circuit, GateOp } from '../core/circuit.ts';
import { cliffordPrims, type Prim } from '../core/clifford.ts';
import { Rng } from '../core/rng.ts';
import { bitString, interpret, type Counts } from './runner.ts';

/** Aaronson-Gottesman tableau. Rows 0..n-1 are destabilizers, n..2n-1 stabilizers, 2n is scratch. */
export class Tableau {
  readonly n: number;
  readonly w: number;
  readonly x: Uint32Array;
  readonly z: Uint32Array;
  readonly r: Uint8Array;
  constructor(n: number) {
    this.n = n;
    this.w = (n + 31) >>> 5;
    this.x = new Uint32Array((2 * n + 1) * this.w);
    this.z = new Uint32Array((2 * n + 1) * this.w);
    this.r = new Uint8Array(2 * n + 1);
    for (let i = 0; i < n; i++) {
      this.x[i * this.w + (i >> 5)] = 1 << (i & 31);
      this.z[(n + i) * this.w + (i >> 5)] = 1 << (i & 31);
    }
  }
  clone(): Tableau {
    const t = new Tableau(this.n);
    t.x.set(this.x);
    t.z.set(this.z);
    t.r.set(this.r);
    return t;
  }
  xbit(row: number, q: number): number { return (this.x[row * this.w + (q >> 5)] >>> (q & 31)) & 1; }
  zbit(row: number, q: number): number { return (this.z[row * this.w + (q >> 5)] >>> (q & 31)) & 1; }
  h(q: number): void {
    const { x, z, r, w } = this;
    const k = q >> 5;
    const b = q & 31;
    for (let i = 0, o = k; i < 2 * this.n; i++, o += w) {
      const d = ((x[o] ^ z[o]) >>> b) & 1;
      r[i] ^= (x[o] >>> b) & (z[o] >>> b) & 1;
      x[o] ^= d << b;
      z[o] ^= d << b;
    }
  }
  s(q: number): void {
    const { x, z, r, w } = this;
    const k = q >> 5;
    const b = q & 31;
    for (let i = 0, o = k; i < 2 * this.n; i++, o += w) {
      r[i] ^= (x[o] >>> b) & (z[o] >>> b) & 1;
      z[o] ^= ((x[o] >>> b) & 1) << b;
    }
  }
  cx(a: number, b: number): void {
    const { x, z, r, w } = this;
    const ka = a >> 5;
    const ba = a & 31;
    const kb = b >> 5;
    const bb = b & 31;
    for (let i = 0, o = 0; i < 2 * this.n; i++, o += w) {
      const xa = (x[o + ka] >>> ba) & 1;
      const za = (z[o + ka] >>> ba) & 1;
      const xb = (x[o + kb] >>> bb) & 1;
      const zb = (z[o + kb] >>> bb) & 1;
      r[i] ^= xa & zb & (xb ^ za ^ 1);
      x[o + kb] ^= xa << bb;
      z[o + ka] ^= zb << ba;
    }
  }
  px(q: number): void { for (let i = 0; i < 2 * this.n; i++) this.r[i] ^= this.zbit(i, q); }
  pz(q: number): void { for (let i = 0; i < 2 * this.n; i++) this.r[i] ^= this.xbit(i, q); }
  prim(p: Prim): void {
    switch (p[0]) {
      case 'h': return this.h(p[1]);
      case 's': return this.s(p[1]);
      case 'x': return this.px(p[1]);
      case 'z': return this.pz(p[1]);
      case 'cx': return this.cx(p[1], p[2]);
      case 'cz':
        this.h(p[2]);
        this.cx(p[1], p[2]);
        return this.h(p[2]);
    }
  }
  apply(g: GateOp): void {
    const ps = cliffordPrims(g);
    if (!ps) throw new Error(`gate ${'c'.repeat(g.controls.length)}${g.name}${g.params.length ? `(${g.params})` : ''} is not Clifford`);
    for (const p of ps) this.prim(p);
  }
  /** Row h *= row i, tracking the sign with a bit-parallel count of i factors modulo 4. */
  rowsum(h: number, i: number): void {
    const { x, z, r, w } = this;
    let phase = 2 * r[h] + 2 * r[i];
    const a = h * w;
    const b = i * w;
    for (let k = 0; k < w; k++) {
      const x1 = x[b + k];
      const z1 = z[b + k];
      const x2 = x[a + k];
      const z2 = z[a + k];
      const plus = (x1 & z1 & z2 & ~x2) | (x1 & ~z1 & z2 & x2) | (~x1 & z1 & x2 & ~z2);
      const minus = (x1 & z1 & x2 & ~z2) | (x1 & ~z1 & z2 & ~x2) | (~x1 & z1 & x2 & z2);
      phase += popcount(plus) - popcount(minus);
      x[a + k] = x1 ^ x2;
      z[a + k] = z1 ^ z2;
    }
    r[h] = ((phase % 4) + 4) % 4 >= 2 ? 1 : 0;
  }
  private copyRow(dst: number, src: number): void {
    this.x.copyWithin(dst * this.w, src * this.w, (src + 1) * this.w);
    this.z.copyWithin(dst * this.w, src * this.w, (src + 1) * this.w);
    this.r[dst] = this.r[src];
  }
  private clearRow(i: number): void {
    this.x.fill(0, i * this.w, (i + 1) * this.w);
    this.z.fill(0, i * this.w, (i + 1) * this.w);
    this.r[i] = 0;
  }
  /** Outcome if deterministic, otherwise null. */
  peek(q: number): 0 | 1 | null {
    const n = this.n;
    for (let p = n; p < 2 * n; p++) if (this.xbit(p, q)) return null;
    this.clearRow(2 * n);
    for (let i = 0; i < n; i++) if (this.xbit(i, q)) this.rowsum(2 * n, i + n);
    return this.r[2 * n] as 0 | 1;
  }
  /** Measure with a source of random outcomes. */
  measure(q: number, coin: () => 0 | 1): { value: 0 | 1; random: boolean } {
    const n = this.n;
    let p = -1;
    for (let i = n; i < 2 * n; i++)
      if (this.xbit(i, q)) {
        p = i;
        break;
      }
    if (p < 0) return { value: this.peek(q)!, random: false };
    for (let i = 0; i < 2 * n; i++) if (i !== p && i !== p - n && this.xbit(i, q)) this.rowsum(i, p);
    this.copyRow(p - n, p);
    this.clearRow(p);
    this.z[p * this.w + (q >> 5)] = 1 << (q & 31);
    const v = coin();
    this.r[p] = v;
    return { value: v, random: true };
  }
  rowString(i: number): string {
    let s = this.r[i] ? '-' : '+';
    for (let q = 0; q < this.n; q++) s += 'IXZY'[this.xbit(i, q) + 2 * this.zbit(i, q)];
    return s;
  }
  stabilizers(): string[] {
    return Array.from({ length: this.n }, (_, i) => this.rowString(this.n + i));
  }
  equals(b: Tableau): boolean {
    const end = 2 * this.n;
    for (let i = 0; i < end * this.w; i++) if (this.x[i] !== b.x[i] || this.z[i] !== b.z[i]) return false;
    for (let i = 0; i < end; i++) if (this.r[i] !== b.r[i]) return false;
    return true;
  }
  isIdentity(): boolean { return this.equals(new Tableau(this.n)); }
}

export function popcount(v: number): number {
  v -= (v >>> 1) & 0x55555555;
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  return Math.imul((v + (v >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
}

/** True if every gate in the circuit, including classically controlled ones, is Clifford. */
export function isClifford(c: Circuit): boolean {
  const walk = (ops: Circuit['ops']): boolean =>
    ops.every((o) => (o.kind === 'gate' ? cliffordPrims(o) !== null : o.kind === 'if' ? walk(o.then) && walk(o.else) : o.kind === 'while' ? walk(o.body) : true));
  return walk(c.ops);
}

/** Sample a Clifford circuit shot by shot. */
export function runStabilizer(c: Circuit, shots: number, seed = 1): Counts {
  const rng = new Rng(seed);
  const coin = (): 0 | 1 => (rng.u32() >>> 31 ? 1 : 0);
  // Unitary prefix is shared between shots.
  let k = 0;
  const base = new Tableau(c.numQubits);
  while (k < c.ops.length && (c.ops[k].kind === 'gate' || c.ops[k].kind === 'barrier')) {
    const o = c.ops[k++];
    if (o.kind === 'gate') base.apply(o);
  }
  const rest = c.like(c.ops.slice(k));
  const counts: Record<string, number> = {};
  for (let i = 0; i < shots; i++) {
    const t = base.clone();
    const { bits } = interpret(rest, {
      gate: (g) => t.apply(g),
      measure: (q) => t.measure(q, coin).value,
      reset: (q) => {
        if (t.measure(q, coin).value) t.px(q);
      },
    });
    const key = bitString(bits);
    counts[key] = (counts[key] ?? 0) + 1;
  }
  return { shots, counts, method: 'stabilizer tableau' };
}
