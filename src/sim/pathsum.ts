import type { Circuit, GateOp } from '../core/circuit.ts';
import { lowerGate } from '../compile/lower.ts';

/** Sum-over-paths form of a circuit (Amy 2018):
 *    |x> -> 2^{-h/2} sum_y e^{2 pi i P(x,y)/8} |f_1(x,y) ... f_n(x,y)>
 *  P is a multilinear polynomial with coefficients modulo 8 (units of pi/4; arbitrary angles become real
 *  coefficients), and each output f is a XOR of monomials. Variables 0..n-1 are inputs, the rest are paths. */
type Mono = string; // sorted variable ids joined by commas; '' is the constant
type Anf = Set<Mono>;

const vars = (m: Mono): number[] => (m === '' ? [] : m.split(',').map(Number));
function times(a: Mono, b: Mono): Mono {
  if (a === '') return b;
  if (b === '' || a === b) return a;
  return [...new Set([...vars(a), ...vars(b)])].sort((x, y) => x - y).join(',');
}
const has = (m: Mono, v: number): boolean => m !== '' && vars(m).includes(v);
function xorInto(a: Anf, b: Iterable<Mono>): void {
  for (const m of b) if (!a.delete(m)) a.add(m);
}
function anfMul(a: Anf, b: Anf, spend: (k: number) => void): Anf {
  spend(a.size * b.size);
  const o: Anf = new Set();
  for (const x of a) for (const y of b) xorInto(o, [times(x, y)]);
  return o;
}
const mod8 = (v: number): number => {
  const r = ((v % 8) + 8) % 8;
  const k = Math.round(r);
  return Math.abs(r - k) < 1e-9 ? k % 8 : r;
};

export class PathSum {
  readonly n: number;
  readonly numInputs: number;
  poly = new Map<Mono, number>();
  out: Anf[];
  paths = new Set<number>();
  /** Power of 1/sqrt2. */
  h = 0;
  private next: number;
  private maxTerms: number;
  private budget: number;
  constructor(n: number, inputs?: readonly number[], maxTerms = 60_000, maxWork = 60_000_000) {
    this.n = n;
    this.numInputs = n;
    this.next = n;
    this.maxTerms = maxTerms;
    this.budget = maxWork;
    this.out = Array.from({ length: n }, (_, q) => (inputs ? new Set(inputs[q] ? [''] : []) : new Set([String(q)])));
  }
  /** Term products and terms scanned so far. The lift of a k-term XOR by a generic angle has 2^k - 1 terms, so a
   *  limit on the size of the polynomial alone does not bound the time. */
  private readonly spend = (k: number): void => {
    if ((this.budget -= k) < 0) throw new Error('path sum grew past its work limit');
  };
  private addTerm(m: Mono, c: number): void {
    const v = mod8((this.poly.get(m) ?? 0) + c);
    if (v === 0) this.poly.delete(m);
    else this.poly.set(m, v);
    if (this.poly.size > this.maxTerms) throw new Error('path sum grew past its term limit');
  }
  /** Add c * lift(f) where f is a XOR of monomials and lift is its integer-valued polynomial:
   *  sum_S (-2)^(|S|-1) prod S over non-empty subsets. */
  private addLift(f: Anf, c: number): void {
    const ms = [...f];
    const rec = (i: number, m: Mono, coef: number): void => {
      for (let k = i; k < ms.length; k++) {
        this.spend(1);
        const p = times(m, ms[k]);
        this.addTerm(p, coef);
        const deeper = coef * -2;
        if (mod8(deeper) !== 0) rec(k + 1, p, deeper);
      }
    };
    rec(0, '', c);
  }
  private hadamard(q: number): void {
    const y = this.next++;
    this.paths.add(y);
    for (const m of this.out[q]) this.addTerm(times(m, String(y)), 4);
    this.out[q] = new Set([String(y)]);
    this.h++;
  }
  apply(g: GateOp, numQubits = this.n): void {
    const [q] = g.targets;
    const c = g.controls;
    const PH: Record<string, number> = { z: 4, s: 2, sdg: 6, t: 1, tdg: 7 };
    if (g.name === 'id') return;
    if (c.length === 0 || g.name === 'x' || g.name === 'z' || g.name === 'p' || g.name === 'gphase' || g.name in PH || g.name === 'swap')
      switch (g.name) {
        case 'x': {
          let t: Anf = new Set(['']);
          for (const k of c) t = anfMul(t, this.out[k], this.spend);
          xorInto(this.out[q], t);
          return;
        }
        case 'swap':
          if (c.length) break;
          [this.out[q], this.out[g.targets[1]]] = [this.out[g.targets[1]], this.out[q]];
          return;
        case 'h': return this.hadamard(q);
        case 'y': // Y = i X Z
          this.addTerm('', 2);
          this.addLift(this.out[q], 4);
          xorInto(this.out[q], ['']);
          return;
        case 'z': case 's': case 'sdg': case 't': case 'tdg': case 'p': case 'gphase': {
          const a = g.name === 'p' || g.name === 'gphase' ? g.params[0] / (Math.PI / 4) : PH[g.name];
          let t: Anf = new Set(['']);
          for (const k of [...g.targets, ...c]) t = anfMul(t, this.out[k], this.spend);
          this.addLift(t, a);
          return;
        }
        case 'rz': {
          const a = g.params[0] / (Math.PI / 4);
          this.addTerm('', -a / 2);
          this.addLift(this.out[q], a);
          return;
        }
        default: break;
      }
    // Everything else is rewritten over rz, h and controlled phases.
    const Q = Math.PI / 2;
    const one = (name: 'h' | 'rz' | 's' | 'sdg' | 'p' | 'gphase', a?: number): void =>
      this.apply({ kind: 'gate', name, params: a === undefined ? [] : [a], targets: name === 'gphase' ? [] : [q], controls: [] });
    if (c.length === 0)
      switch (g.name) {
        case 'sx': one('h'); one('s'); one('h'); return;
        case 'sxdg': one('h'); one('sdg'); one('h'); return;
        case 'rx': one('h'); one('rz', g.params[0]); one('h'); return;
        case 'ry': one('sdg'); one('h'); one('rz', g.params[0]); one('h'); one('s'); return;
        case 'u': {
          const [t, f, l] = g.params;
          one('p', l - Q); one('h'); one('rz', t); one('h'); one('p', f + Q);
          return;
        }
        default: break;
      }
    for (const p of lowerGate(g, numQubits)) this.apply(p);
  }
  static of(c: Circuit, inputs?: readonly number[]): PathSum {
    if (!c.isUnitary()) throw new Error('path sums need a circuit of gates');
    const s = new PathSum(c.numQubits, inputs);
    for (const g of c.gates()) s.apply(g);
    return s;
  }
  private substitute(v: number, f: Anf): void {
    const hit: [Mono, number][] = [];
    for (const [m, c] of this.poly) if (has(m, v)) hit.push([m, c]);
    for (const [m] of hit) this.poly.delete(m);
    for (const [m, c] of hit) {
      const rest = vars(m).filter((x) => x !== v).join(',');
      this.addLift(anfMul(f, new Set([rest]), this.spend), c);
    }
    this.out = this.out.map((o) => {
      if (![...o].some((m) => has(m, v))) return o;
      const r: Anf = new Set();
      for (const m of o) xorInto(r, has(m, v) ? anfMul(f, new Set([vars(m).filter((x) => x !== v).join(',')]), this.spend) : [m]);
      return r;
    });
    this.paths.delete(v);
  }
  /** Rewrite until no rule applies. Each rule removes at least one path variable. */
  reduce(): this {
    for (let again = true; again; ) {
      again = false;
      const inOut = new Set<number>();
      for (const o of this.out) for (const m of o) for (const v of vars(m)) inOut.add(v);
      for (const y of [...this.paths].reverse()) {
        if (inOut.has(y)) continue;
        this.spend(this.poly.size);
        const terms: [Mono, number][] = [];
        for (const [m, c] of this.poly) if (has(m, y)) terms.push([vars(m).filter((x) => x !== y).join(','), c]);
        const drop = (): void => {
          for (const m of [...this.poly.keys()]) if (has(m, y)) this.poly.delete(m);
          this.paths.delete(y);
        };
        if (terms.length === 0) {
          // sum over a variable that appears nowhere: a factor of two
          this.paths.delete(y);
          this.h -= 2;
          again = true;
          break;
        }
        const lin = terms.find((t) => t[0] === '')?.[1] ?? 0;
        const others = terms.filter((t) => t[0] !== '');
        if (!others.every((t) => t[1] === 4)) continue;
        const Q: Anf = new Set(others.map((t) => t[0]));
        if (lin === 2 || lin === 6) {
          // sum_y i^{+-y} (-1)^{yQ} = sqrt2 e^{+-i pi/4} (-+i)^Q
          drop();
          this.h -= 1;
          this.addTerm('', lin === 2 ? 1 : -1);
          this.addLift(Q, lin === 2 ? -2 : 2);
          again = true;
          break;
        }
        if (lin === 0 || lin === 4) {
          if (lin === 4) xorInto(Q, ['']);
          // sum_y (-1)^{yQ} = 2 [Q = 0]: solve Q = 0 for a path variable that occurs in exactly one, linear, term.
          const pick = [...Q].find((m) => m !== '' && !m.includes(',') && this.paths.has(Number(m)) && [...Q].filter((k) => has(k, Number(m))).length === 1);
          if (pick === undefined) continue;
          drop();
          this.h -= 2;
          Q.delete(pick);
          this.substitute(Number(pick), Q);
          again = true;
          break;
        }
      }
    }
    return this;
  }
  /** True if this is the identity map up to a global phase. Sound: "true" is a proof. */
  isIdentity(): boolean {
    if (this.paths.size || this.h !== 0) return false;
    if (!this.out.every((o, q) => o.size === 1 && o.has(String(q)))) return false;
    for (const m of this.poly.keys()) if (m !== '') return false;
    return true;
  }
  /** Feynman path sum for <x|C|inputs>: enumerate the surviving path variables. */
  amplitude(x: readonly number[]): { re: number; im: number; paths: number } {
    const ps = [...this.paths];
    if (ps.length > 26) throw new Error(`${ps.length} path variables remain; the limit is 26`);
    // Turn "output q equals x_q" into an explicit filter; monomials become bit masks over the path variables.
    const pos = new Map(ps.map((v, i) => [v, i]));
    const mask = (m: Mono): number => vars(m).reduce((a, v) => {
      const p = pos.get(v);
      if (p === undefined) throw new Error('amplitude needs fixed inputs');
      return a | (1 << p);
    }, 0);
    const terms = [...this.poly].map(([m, c]) => [mask(m), c] as const);
    const outs = this.out.map((o) => [...o].map(mask));
    let re = 0;
    let im = 0;
    for (let a = 0; a < 2 ** ps.length; a++) {
      let ok = true;
      for (let q = 0; q < this.n && ok; q++) {
        let v = 0;
        for (const m of outs[q]) if ((a & m) === m) v ^= 1;
        ok = v === x[q];
      }
      if (!ok) continue;
      let p = 0;
      for (const [m, c] of terms) if ((a & m) === m) p += c;
      re += Math.cos((p * Math.PI) / 4);
      im += Math.sin((p * Math.PI) / 4);
    }
    const s = 2 ** (-this.h / 2);
    return { re: re * s, im: im * s, paths: 2 ** ps.length };
  }
}

/** Try to prove two circuits equal (up to global phase) by reducing B^dagger A to the identity. */
export function pathSumEquivalent(a: Circuit, b: Circuit): boolean | null {
  try {
    const s = new PathSum(a.numQubits, undefined, 60_000, 400_000);
    for (const g of a.gates()) s.apply(g);
    for (const g of b.inverse().gates()) s.apply(g);
    return s.reduce().isIdentity() ? true : null;
  } catch {
    return null;
  }
}
