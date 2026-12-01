import { Mat } from './matrix.ts';
import { GATE_INFO, gateMatrix, inverseGate, type GateName } from './gates.ts';

/** Run-time classical expressions. Bits live in one flat array, integers in another. */
export type CExpr =
  | { t: 'lit'; v: number }
  | { t: 'bit'; i: number }
  | { t: 'reg'; start: number; width: number }
  | { t: 'var'; i: number }
  | { t: 'un'; op: '!' | '~' | '-' | 'int'; a: CExpr; width?: number }
  | { t: 'bin'; op: string; a: CExpr; b: CExpr };

export interface GateOp {
  kind: 'gate';
  name: GateName;
  params: number[];
  targets: number[];
  controls: number[];
  /** Present only for name === 'unitary'; targets[0] is the low bit. */
  matrix?: Mat;
}
export type Op =
  | GateOp
  | { kind: 'measure'; qubit: number; bit: number }
  | { kind: 'reset'; qubit: number }
  | { kind: 'barrier'; qubits: number[] }
  | { kind: 'if'; cond: CExpr; then: Op[]; else: Op[] }
  | { kind: 'while'; cond: CExpr; body: Op[] }
  | { kind: 'setbit'; start: number; width: number; value: CExpr }
  | { kind: 'setvar'; i: number; value: CExpr };

export interface Register {
  name: string;
  size: number;
  start: number;
}

export class Circuit {
  readonly numQubits: number;
  readonly numBits: number;
  ops: Op[];
  qregs: Register[] = [];
  cregs: Register[] = [];
  vars: string[] = [];
  constructor(numQubits: number, numBits = 0, ops: Op[] = []) {
    this.numQubits = numQubits;
    this.numBits = numBits;
    this.ops = ops;
  }
  like(ops: Op[]): Circuit {
    const c = new Circuit(this.numQubits, this.numBits, ops);
    c.qregs = this.qregs;
    c.cregs = this.cregs;
    c.vars = this.vars;
    return c;
  }
  add(name: GateName, targets: number[], params: number[] = [], controls: number[] = []): this {
    if (name !== 'unitary' && (GATE_INFO[name].qubits !== targets.length || GATE_INFO[name].params !== params.length))
      throw new Error(`gate ${name} takes ${GATE_INFO[name].qubits} qubits and ${GATE_INFO[name].params} parameters`);
    const all = [...targets, ...controls];
    for (const q of all) if (!Number.isInteger(q) || q < 0 || q >= this.numQubits) throw new Error(`qubit ${q} is outside 0..${this.numQubits - 1}`);
    if (new Set(all).size !== all.length) throw new Error(`gate ${name} uses a qubit twice`);
    this.ops.push({ kind: 'gate', name, params, targets, controls });
    return this;
  }
  unitary(m: Mat, targets: number[]): this {
    this.ops.push({ kind: 'gate', name: 'unitary', params: [], targets, controls: [], matrix: m });
    return this;
  }
  x(q: number): this { return this.add('x', [q]); }
  y(q: number): this { return this.add('y', [q]); }
  z(q: number): this { return this.add('z', [q]); }
  h(q: number): this { return this.add('h', [q]); }
  s(q: number): this { return this.add('s', [q]); }
  t(q: number): this { return this.add('t', [q]); }
  rx(a: number, q: number): this { return this.add('rx', [q], [a]); }
  ry(a: number, q: number): this { return this.add('ry', [q], [a]); }
  rz(a: number, q: number): this { return this.add('rz', [q], [a]); }
  p(a: number, q: number): this { return this.add('p', [q], [a]); }
  cx(c: number, t: number): this { return this.add('x', [t], [], [c]); }
  cz(c: number, t: number): this { return this.add('z', [t], [], [c]); }
  cp(a: number, c: number, t: number): this { return this.add('p', [t], [a], [c]); }
  ccx(a: number, b: number, t: number): this { return this.add('x', [t], [], [a, b]); }
  swap(a: number, b: number): this { return this.add('swap', [a, b]); }
  measure(q: number, bit: number): this {
    this.ops.push({ kind: 'measure', qubit: q, bit });
    return this;
  }
  measureAll(): this {
    for (let q = 0; q < this.numQubits; q++) this.measure(q, q);
    return this;
  }
  /** True when the circuit holds only gates and barriers. */
  isUnitary(): boolean {
    return this.ops.every((o) => o.kind === 'gate' || o.kind === 'barrier');
  }
  gates(): GateOp[] {
    return this.ops.filter((o): o is GateOp => o.kind === 'gate');
  }
  inverse(): Circuit {
    if (!this.isUnitary()) throw new Error('only a circuit of gates has an inverse');
    return this.like([...this.ops].reverse().map((o) => (o.kind === 'gate' ? inverseOp(o) : o)));
  }
  /** Gate counts keyed by printed name, for example cx or ccx. */
  counts(): Record<string, number> {
    const out: Record<string, number> = {};
    const walk = (ops: Op[]): void => {
      for (const o of ops) {
        const key = o.kind === 'gate' ? 'c'.repeat(o.controls.length) + o.name : o.kind;
        if (o.kind === 'barrier') continue;
        out[key] = (out[key] ?? 0) + 1;
        if (o.kind === 'if') { walk(o.then); walk(o.else); }
        if (o.kind === 'while') walk(o.body);
      }
    };
    walk(this.ops);
    return out;
  }
  twoQubitCount(): number {
    return this.gates().filter((g) => g.targets.length + g.controls.length >= 2).length;
  }
  /** T gates, counting phase and Rz gates by odd multiples of pi/4. */
  tCount(): number {
    return this.gates().filter((g) => {
      if (g.controls.length) return false;
      if (g.name === 't' || g.name === 'tdg') return true;
      const k = (g.params[0] ?? 0) / (Math.PI / 4);
      return (g.name === 'p' || g.name === 'rz') && Math.abs(k - Math.round(k)) < 1e-9 && Math.abs(Math.round(k)) % 2 === 1;
    }).length;
  }
  depth(): number {
    const d = new Array<number>(this.numQubits).fill(0);
    const b = new Array<number>(this.numBits).fill(0);
    let all = 0;
    for (const o of this.ops) {
      if (o.kind === 'gate') {
        const qs = [...o.targets, ...o.controls];
        if (!qs.length) continue;
        const m = Math.max(all, ...qs.map((q) => d[q])) + 1;
        for (const q of qs) d[q] = m;
      } else if (o.kind === 'measure') d[o.qubit] = b[o.bit] = Math.max(all, d[o.qubit], b[o.bit]) + 1;
      else if (o.kind === 'reset') d[o.qubit] = Math.max(all, d[o.qubit]) + 1;
      else if (o.kind === 'barrier') {
        const m = Math.max(0, ...o.qubits.map((q) => d[q]));
        for (const q of o.qubits) d[q] = m;
      } else {
        // Classical control can read or touch anything, so it is a full synchronisation point.
        all = Math.max(all, ...d, ...b) + 1;
      }
    }
    return Math.max(all, 0, ...d, ...b);
  }
}

export function inverseOp(g: GateOp): GateOp {
  if (g.name === 'unitary') return { ...g, matrix: g.matrix!.dagger() };
  return { ...g, ...inverseGate(g.name, g.params) };
}

export function opMatrix(g: GateOp): Mat {
  return g.name === 'unitary' ? g.matrix! : gateMatrix(g.name, g.params);
}

/** Matrix of a gate with its controls folded in. Targets are the low bits, controls the high bits. */
export function fullMatrix(g: GateOp): Mat {
  const m = opMatrix(g);
  const n = m.rows << g.controls.length;
  const out = Mat.id(n);
  out.paste(n - m.rows, n - m.rows, m);
  return out;
}

export function evalExpr(e: CExpr, bits: ArrayLike<number>, vars: ArrayLike<number>): number {
  switch (e.t) {
    case 'lit': return e.v;
    case 'bit': return bits[e.i];
    case 'reg': {
      let v = 0;
      for (let k = e.width - 1; k >= 0; k--) v = v * 2 + bits[e.start + k];
      return v;
    }
    case 'var': return vars[e.i];
    case 'un': {
      const a = evalExpr(e.a, bits, vars);
      if (e.op === '!') return a ? 0 : 1;
      if (e.op === '-') return -a;
      if (e.op === 'int') return Math.trunc(a);
      const w = e.width ?? 32;
      return w > 32 ? 2 ** w - 1 - a : w < 32 ? ~a & ((1 << w) - 1) : ~a >>> 0;
    }
    case 'bin': {
      const a = evalExpr(e.a, bits, vars);
      if (e.op === '&&') return a && evalExpr(e.b, bits, vars) ? 1 : 0;
      if (e.op === '||') return a || evalExpr(e.b, bits, vars) ? 1 : 0;
      return applyBinary(e.op, a, evalExpr(e.b, bits, vars));
    }
  }
}

export function applyBinary(op: string, a: number, b: number): number {
  switch (op) {
    case '+': return a + b;
    case '-': return a - b;
    case '*': return a * b;
    case '/': return a / b;
    case '%': return a % b;
    case '**': return a ** b;
    case '==': return a === b ? 1 : 0;
    case '!=': return a !== b ? 1 : 0;
    case '<': return a < b ? 1 : 0;
    case '>': return a > b ? 1 : 0;
    case '<=': return a <= b ? 1 : 0;
    case '>=': return a >= b ? 1 : 0;
    case '&': return Number(BigInt(a) & BigInt(b));
    case '|': return Number(BigInt(a) | BigInt(b));
    case '^': return Number(BigInt(a) ^ BigInt(b));
    case '<<': return a * 2 ** b;
    case '>>': return Math.floor(a / 2 ** b);
    case '&&': return a && b ? 1 : 0;
    case '||': return a || b ? 1 : 0;
    default: throw new Error(`unknown operator ${op}`);
  }
}
