import { applyBinary, Circuit, inverseOp, type CExpr, type GateOp, type Op } from '../core/circuit.ts';
import { Mat } from '../core/matrix.ts';
import { unitaryPower } from '../core/linalg.ts';
import { blockUnitary } from '../sim/statevector.ts';
import { opMatrix } from '../core/circuit.ts';
import { QasmError, suggest } from './lexer.ts';
import { parseProgram, type Expr, type IndexItem, type Modifier, type Program, type Stmt, type TypeRef } from './parser.ts';
import { ALWAYS, DEFS3, INCLUDED, OVERRIDE3, type Builtin } from './stdgates.ts';

/** Numeric variables are tracked at compile time when possible and fall back to run-time slots when not. */
interface NumVar { k: 'num'; type: TypeRef['name']; value: number; slot: number; depth: number; at: number; constant: boolean }
interface Bits { k: 'bits'; idx: number[]; scalar: boolean }
interface Qubits { k: 'qubits'; idx: number[]; scalar: boolean }
type Entity = NumVar | Bits | Qubits;
interface GateDef { params: string[]; qubits: string[]; body: Stmt[]; at: number }
type DefStmt = Extract<Stmt, { t: 'def' }>;

class Scope {
  readonly names = new Map<string, Entity>();
  readonly parent: Scope | null;
  constructor(parent: Scope | null) { this.parent = parent; }
  find(n: string): Entity | undefined { return this.names.get(n) ?? this.parent?.find(n); }
  all(): string[] { return [...this.names.keys(), ...(this.parent?.all() ?? [])]; }
}

class Demote { readonly at: number; constructor(at: number) { this.at = at; } }
class ReturnSignal { readonly value: CExpr | null; constructor(value: CExpr | null) { this.value = value; } }

const MAX_OPS = 400_000;
const MAX_QUBITS = 100_000;
const MAX_UNROLL = 100_000;
const lit = (v: number): CExpr => ({ t: 'lit', v });

const FUNCS: Record<string, (...a: number[]) => number> = {
  sin: Math.sin, cos: Math.cos, tan: Math.tan, exp: Math.exp, ln: Math.log, log: Math.log, sqrt: Math.sqrt, arcsin: Math.asin, arccos: Math.acos,
  arctan: Math.atan, asin: Math.asin, acos: Math.acos, atan: Math.atan, floor: Math.floor, ceiling: Math.ceil, abs: Math.abs,
  mod: (a, b) => a - b * Math.floor(a / b), pow: (a, b) => a ** b, popcount: (a) => [...Math.abs(a).toString(2)].filter((c) => c === '1').length,
};
const CONSTS: Record<string, number> = { pi: Math.PI, 'π': Math.PI, tau: 2 * Math.PI, 'τ': 2 * Math.PI, euler: Math.E, 'ℇ': Math.E };

class Elaborator {
  private readonly src: string;
  private readonly prog: Program;
  private readonly runtime: Set<number>;
  private readonly global = new Scope(null);
  private scope = this.global;
  private ops: Op[] = [];
  private emitted = 0;
  private numQubits = 0;
  private numBits = 0;
  private vars: string[] = [];
  private readonly intVars = new Set<number>();
  private qregs: Circuit['qregs'] = [];
  private cregs: Circuit['cregs'] = [];
  private readonly gates = new Map<string, GateDef>();
  private readonly defs = new Map<string, DefStmt>();
  private readonly builtins: Map<string, Builtin>;
  private included = false;
  /** How many run-time branches enclose the current point. */
  private depth = 0;
  private callDepth = 0;
  private hidden = 0;
  private realContext = false;
  private returnDepth = -1;

  constructor(prog: Program, runtime: Set<number>) {
    this.prog = prog;
    this.src = prog.src;
    this.runtime = runtime;
    this.builtins = new Map(Object.entries(ALWAYS[prog.version]));
  }
  private fail(msg: string, at: number, hint?: string): never { throw new QasmError(msg, this.src, at, hint); }
  private emit(o: Op): void {
    if (++this.emitted > MAX_OPS) this.fail(`program expands to more than ${MAX_OPS} operations`, this.src.length);
    this.ops.push(o);
  }
  run(): Circuit {
    this.stmts(this.prog.stmts);
    const c = new Circuit(this.numQubits, this.numBits, this.ops);
    c.qregs = this.qregs;
    c.cregs = this.cregs;
    c.vars = this.vars;
    return c;
  }
  private stmts(list: readonly Stmt[]): void { for (const s of list) this.stmt(s); }
  private inner(f: () => void): void {
    const saved = this.scope;
    this.scope = new Scope(saved);
    try { f(); } finally { this.scope = saved; }
  }
  private bind(name: string, e: Entity, at: number): void {
    if (this.scope.names.has(name)) this.fail(`${name} is already declared in this scope`, at);
    if (this.scope === this.global && (this.gates.has(name) || this.defs.has(name))) this.fail(`${name} is already the name of a gate or subroutine`, at);
    this.scope.names.set(name, e);
  }
  private allocBits(name: string, size: number): number[] {
    const start = this.numBits;
    this.numBits += size;
    const visible = this.scope === this.global && this.depth === 0 && this.callDepth === 0;
    this.cregs.push({ name: visible ? name : `__${name}${this.hidden++}`, size, start });
    return Array.from({ length: size }, (_, i) => start + i);
  }
  private sizeOf(t: TypeRef): number {
    if (!t.size) return 1;
    const v = this.constant(t.size, 'a size');
    if (!Number.isInteger(v) || v < 1) this.fail(`size must be a positive integer, got ${v}`, t.size.at);
    if (v > MAX_QUBITS) this.fail(`size ${v} is over the limit of ${MAX_QUBITS}`, t.size.at);
    return v;
  }

  private stmt(s: Stmt): void {
    switch (s.t) {
      case 'include': {
        if (s.file !== 'stdgates.inc' && s.file !== 'qelib1.inc') this.fail(`cannot include ${s.file}`, s.at, 'only stdgates.inc and qelib1.inc are built in');
        this.included = true;
        for (const [k, v] of Object.entries({ ...INCLUDED, ...(this.prog.version === 3 ? OVERRIDE3 : {}) })) this.builtins.set(k, v);
        return;
      }
      case 'decl': return this.decl(s);
      case 'let': {
        const idx = s.parts.flatMap((p) => this.qubits(p).idx);
        if (new Set(idx).size !== idx.length) this.fail(`alias ${s.name} lists a qubit twice`, s.at);
        return this.bind(s.name, { k: 'qubits', idx, scalar: false }, s.at);
      }
      case 'opaque': return this.fail(`opaque gate ${s.name} has no definition to simulate`, s.at);
      case 'gatedef': {
        const b = this.builtins.get(s.name);
        if (this.gates.has(s.name) || b?.std || this.defs.has(s.name)) this.fail(`gate ${s.name} is already defined`, s.at);
        // The printer's own definitions of rxx, ryy, rzz and iswap stay single gates.
        if (b && Object.hasOwn(DEFS3, s.name) && this.src.startsWith(DEFS3[s.name], this.src.lastIndexOf('gate', s.at))) return;
        this.gates.set(s.name, s);
        return;
      }
      case 'def':
        if (this.defs.has(s.name) || this.gates.has(s.name)) this.fail(`${s.name} is already defined`, s.at);
        this.defs.set(s.name, s);
        return;
      case 'gate': return this.gateCall(s);
      case 'measure': {
        const q = this.qubits(s.q);
        const bits = s.target ? this.bits(s.target) : { idx: this.allocBits('discard', q.idx.length) };
        return this.doMeasure(q.idx, bits.idx, s.at);
      }
      case 'reset':
        for (const q of this.qubits(s.q).idx) this.emit({ kind: 'reset', qubit: q });
        return;
      case 'barrier': {
        const qs = s.args.length ? s.args.flatMap((a) => this.qubits(a).idx) : Array.from({ length: this.numQubits }, (_, i) => i);
        return this.emit({ kind: 'barrier', qubits: [...new Set(qs)] });
      }
      case 'if': {
        const c = this.expr(s.cond);
        if (c.t === 'lit') return this.inner(() => this.stmts(c.v ? s.then : s.else));
        const then = this.capture(() => this.stmts(s.then));
        const els = this.capture(() => this.stmts(s.else));
        return this.emit({ kind: 'if', cond: c, then, else: els });
      }
      case 'while': {
        for (let k = 0; ; k++) {
          const c = this.expr(s.cond);
          if (c.t === 'lit') {
            if (!c.v) return;
            if (k > 20_000) this.fail('loop condition is constant and never becomes false', s.at);
            this.inner(() => this.stmts(s.body));
            continue;
          }
          return this.emit({ kind: 'while', cond: c, body: this.capture(() => this.stmts(s.body)) });
        }
      }
      case 'for': {
        let values: number[];
        if (s.set) values = s.set.map((e) => this.constant(e, 'a loop value'));
        else {
          const r = s.range as Extract<IndexItem, { t: 'range' }>;
          if (!r.a || !r.b) this.fail('a for range needs both ends', s.at);
          const a = this.constant(r.a, 'a loop bound');
          const b = this.constant(r.b, 'a loop bound');
          const st = r.step ? this.constant(r.step, 'a loop step') : 1;
          values = this.loopValues(a, b, st, s.at);
        }
        for (const v of values)
          this.inner(() => {
            this.bind(s.name, { k: 'num', type: s.type.name, value: v, slot: -1, depth: this.depth, at: s.at, constant: true }, s.at);
            this.stmts(s.body);
          });
        return;
      }
      case 'assign': return this.assign(s);
      case 'expr':
        if (s.e.t !== 'call' || !this.defs.has(s.e.name)) {
          const n = s.e.t === 'call' ? s.e.name : 'expression';
          this.fail(`${n} is not a subroutine`, s.at, 'a gate call needs qubit arguments after the parentheses');
        }
        this.callDef(s.e.name, s.e.args, s.at);
        return;
      case 'return': {
        if (this.returnDepth < 0) this.fail('return outside a subroutine', s.at);
        if (this.depth > this.returnDepth) this.fail('return inside a measurement-dependent branch is not supported', s.at);
        throw new ReturnSignal(s.e ? this.value(s.e) : null);
      }
    }
  }
  /** The values of an inclusive range. The bounds are checked first: past 2^53 adding the step would change nothing. */
  private loopValues(a: number, b: number, step: number, at: number): number[] {
    if (step === 0) this.fail('loop step is zero', at);
    for (const v of [a, b]) if (!(Math.abs(v) <= Number.MAX_SAFE_INTEGER)) this.fail(`loop bound ${v} is out of range`, at);
    if (!(Math.abs((b - a) / step) <= MAX_UNROLL)) this.fail(`loop runs more than ${MAX_UNROLL} times`, at);
    const out: number[] = [];
    for (let v = a; step > 0 ? v <= b : v >= b; v += step) {
      if (out.length > MAX_UNROLL) this.fail(`loop runs more than ${MAX_UNROLL} times`, at);
      out.push(v);
    }
    return out;
  }
  private capture(f: () => void): Op[] {
    const saved = this.ops;
    this.ops = [];
    this.depth++;
    try {
      this.inner(f);
      return this.ops;
    } finally {
      this.ops = saved;
      this.depth--;
    }
  }
  private decl(s: Extract<Stmt, { t: 'decl' }>): void {
    const { type, name } = s;
    if (type.name === 'qubit') {
      if (this.callDepth || this.depth || this.scope !== this.global) this.fail('qubits must be declared at the top level', s.at);
      const size = this.sizeOf(type);
      const start = this.numQubits;
      this.numQubits += size;
      if (this.numQubits > MAX_QUBITS) this.fail(`more than ${MAX_QUBITS} qubits`, s.at);
      this.qregs.push({ name, size, start });
      return this.bind(name, { k: 'qubits', idx: Array.from({ length: size }, (_, i) => start + i), scalar: !type.size }, s.at);
    }
    if (type.name === 'bit') {
      const size = this.sizeOf(type);
      const idx = this.allocBits(name, size);
      this.bind(name, { k: 'bits', idx, scalar: !type.size }, s.at);
      if (s.init) this.storeBits(idx, s.init, s.at);
      else if (this.depth) this.emit({ kind: 'setbit', start: idx[0], width: size, value: lit(0) });
      return;
    }
    const e = s.init ? this.value(s.init) : lit(0);
    const v: NumVar = { k: 'num', type: type.name, value: 0, slot: -1, depth: this.depth, at: s.at, constant: s.constant };
    if (e.t !== 'lit' || this.runtime.has(s.at)) {
      if (s.constant) this.fail(`const ${name} depends on a measurement`, s.at);
      v.slot = this.vars.length;
      if (type.name === 'int' || type.name === 'uint' || type.name === 'bool') this.intVars.add(v.slot);
      this.vars.push(name);
      this.emit({ kind: 'setvar', i: v.slot, value: e.t === 'lit' ? lit(this.coerce(type.name, e.v, s.at)) : this.toType(type.name, e) });
    } else v.value = this.coerce(type.name, e.v, s.at);
    this.bind(name, v, s.at);
  }
  private coerce(t: TypeRef['name'], v: number, at: number): number {
    if (!Number.isFinite(v)) this.fail(`value is not finite`, at);
    if (t === 'int' || t === 'uint') {
      const r = Math.trunc(v);
      if (t === 'uint' && r < 0) this.fail(`a uint cannot hold ${r}`, at);
      return r;
    }
    return t === 'bool' ? (v ? 1 : 0) : v;
  }
  /** Run-time conversion: an integer variable drops the fraction, as a compile-time one does. */
  private toType(t: TypeRef['name'], e: CExpr): CExpr {
    const truth = e.t === 'bit' || (e.t === 'un' && e.op === '!') || (e.t === 'bin' && ['==', '!=', '<', '>', '<=', '>=', '&&', '||'].includes(e.op));
    if (t === 'bool') return truth ? e : { t: 'bin', op: '!=', a: e, b: lit(0) };
    return (t === 'int' || t === 'uint') && !this.integral(e) ? { t: 'un', op: 'int', a: e } : e;
  }
  private integral(e: CExpr): boolean {
    switch (e.t) {
      case 'lit': return Number.isInteger(e.v);
      case 'bit': case 'reg': return true;
      case 'var': return this.intVars.has(e.i);
      case 'un': return e.op !== '-' || this.integral(e.a);
      case 'bin': return !['+', '-', '*', '%', '/', '**'].includes(e.op) || (e.op !== '/' && e.op !== '**' && this.integral(e.a) && this.integral(e.b));
    }
  }
  private storeBits(idx: number[], e: Expr, at: number): void {
    if (e.t === 'measure') return this.doMeasure(this.qubits(e.q).idx, idx, at);
    if (e.t === 'bits' && e.v.length !== idx.length) this.fail(`bit string has ${e.v.length} bits but the target has ${idx.length}`, e.at);
    if (e.t === 'bits' && e.v.length > 53) {
      // Too wide for a double: store it bit by bit.
      idx.forEach((b, i) => this.emit({ kind: 'setbit', start: b, width: 1, value: lit(Number(e.v[idx.length - 1 - i])) }));
      return;
    }
    const v = this.value(e);
    const contiguous = idx.every((b, i) => b === idx[0] + i);
    if (contiguous) return this.emit({ kind: 'setbit', start: idx[0], width: idx.length, value: v });
    idx.forEach((b, i) => this.emit({ kind: 'setbit', start: b, width: 1, value: { t: 'bin', op: '&', a: { t: 'bin', op: '>>', a: v, b: lit(i) }, b: lit(1) } }));
  }
  private doMeasure(qs: number[], bits: number[], at: number): void {
    if (qs.length !== bits.length) this.fail(`measuring ${qs.length} qubits into ${bits.length} bits`, at, 'both sides must have the same size');
    qs.forEach((q, i) => this.emit({ kind: 'measure', qubit: q, bit: bits[i] }));
  }
  private assign(s: Extract<Stmt, { t: 'assign' }>): void {
    const base = s.target.t === 'index' ? s.target.base : s.target;
    if (base.t !== 'name') this.fail('cannot assign to this expression', s.target.at);
    const ent = this.lookup(base.name, base.at);
    if (ent.k === 'qubits') this.fail('qubits cannot be assigned', s.at, 'use a gate, reset or measure');
    const bop = s.op.slice(0, -1);
    if (ent.k === 'bits') {
      const idx = this.bits(s.target).idx;
      if (!bop) return this.storeBits(idx, s.value, s.at);
      const v: CExpr = { t: 'bin', op: bop, a: this.bitsExpr(idx), b: this.value(s.value) };
      if (!idx.every((b, i) => b === idx[0] + i)) this.fail('compound assignment needs adjacent bits', s.at);
      return this.emit({ kind: 'setbit', start: idx[0], width: idx.length, value: v });
    }
    if (s.target.t === 'index') this.fail('indexing a number is not supported', s.at);
    if (ent.constant) this.fail(`${base.name} is constant`, s.at);
    let e = this.value(s.value);
    if (bop) e = this.binary(bop, this.readNum(ent), e, s.at, ent.type);
    if (ent.slot < 0 && (e.t !== 'lit' || ent.depth < this.depth)) throw new Demote(ent.at);
    if (ent.slot >= 0) this.emit({ kind: 'setvar', i: ent.slot, value: e.t === 'lit' ? lit(this.coerce(ent.type, e.v, s.at)) : this.toType(ent.type, e) });
    else ent.value = this.coerce(ent.type, (e as { v: number }).v, s.at);
  }

  private lookup(name: string, at: number): Entity {
    const e = this.scope.find(name);
    if (!e) {
      const s = suggest(name, [...this.scope.all(), ...Object.keys(CONSTS)]);
      this.fail(`${name} is not declared`, at, s ? `did you mean ${s}?` : undefined);
    }
    return e;
  }
  /** Resolve index items against a register of n entries. */
  private indices(items: IndexItem[], n: number, at: number): { idx: number[]; scalar: boolean } {
    const norm = (v: number, e: Expr): number => {
      const k = v < 0 ? v + n : v;
      if (!Number.isInteger(k) || k < 0 || k >= n) this.fail(`index ${v} is outside a register of size ${n}`, e.at, n > 0 ? `valid indices are 0 to ${n - 1}` : undefined);
      return k;
    };
    const out: number[] = [];
    const saved = this.realContext;
    this.realContext = false;
    for (const it of items) {
      if (it.t === 'one') out.push(norm(this.constant(it.e, 'an index'), it.e));
      else {
        const st = it.step ? this.constant(it.step, 'a slice step') : 1;
        if (st === 0 || !Number.isInteger(st)) this.fail('slice step must be a non-zero integer', at);
        const a = it.a ? norm(this.constant(it.a, 'an index'), it.a) : st > 0 ? 0 : n - 1;
        const b = it.b ? norm(this.constant(it.b, 'an index'), it.b) : st > 0 ? n - 1 : 0;
        for (let v = a; st > 0 ? v <= b : v >= b; v += st) out.push(v);
      }
    }
    this.realContext = saved;
    return { idx: out, scalar: items.length === 1 && items[0].t === 'one' };
  }
  private select(e: Expr): Entity {
    if (e.t === 'name') return this.lookup(e.name, e.at);
    if (e.t === 'index') {
      const base = this.select(e.base);
      if (base.k === 'num') this.fail('indexing a number is not supported', e.at);
      const r = this.indices(e.items, base.idx.length, e.at);
      return { k: base.k, idx: r.idx.map((i) => base.idx[i]), scalar: r.scalar };
    }
    return this.fail('expected a register or an element of one', e.at);
  }
  private qubits(e: Expr): Qubits {
    if (e.t === 'name' && /^\$\d+$/.test(e.name)) this.fail('physical qubits are not supported', e.at, 'declare a qubit register');
    const s = this.select(e);
    if (s.k !== 'qubits') this.fail('expected qubits here', e.at);
    return s;
  }
  private bits(e: Expr): Bits {
    const s = this.select(e);
    if (s.k !== 'bits') this.fail('expected classical bits here', e.at);
    return s;
  }
  private bitsExpr(idx: number[]): CExpr {
    if (idx.length === 1) return { t: 'bit', i: idx[0] };
    if (idx.every((b, i) => b === idx[0] + i)) return { t: 'reg', start: idx[0], width: idx.length };
    return idx.map((b, i): CExpr => ({ t: 'bin', op: '<<', a: { t: 'bit', i: b }, b: lit(i) })).reduce((a, b) => ({ t: 'bin', op: '+', a, b }));
  }
  private readNum(v: NumVar): CExpr { return v.slot >= 0 ? { t: 'var', i: v.slot } : lit(v.value); }
  /** Exponents and gate angles are real-valued contexts, where 1/2 means one half. */
  private real(e: Expr, what: string): number {
    const saved = this.realContext;
    this.realContext = true;
    try {
      const v = this.constant(e, what);
      if (!Number.isFinite(v)) this.fail(`${what} is not finite`, e.at);
      return v;
    } finally {
      this.realContext = saved;
    }
  }
  private constant(e: Expr, what: string): number {
    const v = this.expr(e);
    if (v.t !== 'lit') this.fail(`${what} must be known at compile time, but this depends on a measurement`, e.at);
    return v.v;
  }
  private binary(op: string, a: CExpr, b: CExpr, at: number, type?: string): CExpr {
    if (a.t === 'lit' && b.t === 'lit') {
      if ((op === '/' || op === '%') && b.v === 0) this.fail('division by zero', at);
      if (['&', '|', '^', '<<', '>>'].includes(op) && !(Number.isSafeInteger(a.v) && Number.isSafeInteger(b.v))) this.fail(`${op} needs integers`, at);
      if ((op === '<<' || op === '>>') && (b.v < 0 || b.v > 52)) this.fail('shift amount must be between 0 and 52', at);
      let r = applyBinary(op, a.v, b.v);
      if (type === 'int/') r = Math.trunc(r);
      return lit(r);
    }
    if (type === 'int/' && op === '/') return { t: 'un', op: 'int', a: { t: 'bin', op: '/', a, b } };
    return { t: 'bin', op, a, b };
  }
  private isInt(e: Expr): boolean {
    switch (e.t) {
      case 'num': return e.int;
      case 'name': {
        const v = this.scope.find(e.name);
        return v ? v.k !== 'num' || v.type === 'int' || v.type === 'uint' || v.type === 'bool' : false;
      }
      case 'un': return this.isInt(e.a);
      case 'bin': return this.isInt(e.a) && this.isInt(e.b);
      case 'cast': return e.type.name === 'int' || e.type.name === 'uint' || e.type.name === 'bit' || e.type.name === 'bool';
      case 'index': case 'bits': return true;
      default: return false;
    }
  }
  /** Expression that may also be a measurement or a subroutine call. */
  private value(e: Expr): CExpr {
    if (e.t === 'measure') {
      const q = this.qubits(e.q).idx;
      const b = this.allocBits('m', q.length);
      this.doMeasure(q, b, e.at);
      return this.bitsExpr(b);
    }
    return this.expr(e);
  }
  private expr(e: Expr): CExpr {
    switch (e.t) {
      case 'num': return lit(e.v);
      case 'bits':
        if (e.v.length > 53) this.fail('a bit string of more than 53 bits can only be assigned to a register', e.at);
        return lit(Number.parseInt(e.v, 2));
      case 'measure': return this.value(e);
      case 'name': {
        const v = this.scope.find(e.name);
        if (!v && Object.hasOwn(CONSTS, e.name)) return lit(CONSTS[e.name]);
        const ent = this.lookup(e.name, e.at);
        if (ent.k === 'qubits') this.fail(`${e.name} is a qubit register, not a value`, e.at, 'measure it first');
        return ent.k === 'bits' ? this.bitsExpr(ent.idx) : this.readNum(ent);
      }
      case 'index': {
        const s = this.select(e);
        if (s.k !== 'bits') this.fail('expected classical bits here', e.at);
        if (!s.idx.length) this.fail('empty slice', e.at);
        return this.bitsExpr(s.idx);
      }
      case 'un': {
        const a = this.expr(e.a);
        if (a.t === 'lit' && e.op === '-') return lit(-a.v);
        if (a.t === 'lit' && e.op === '!') return lit(a.v ? 0 : 1);
        if (e.op === '~') {
          const w = a.t === 'reg' ? a.width : a.t === 'bit' ? 1 : 32;
          if (a.t === 'lit') return lit(~a.v >>> 0);
          return { t: 'un', op: '~', a, width: w };
        }
        return { t: 'un', op: e.op, a };
      }
      case 'bin': {
        const a = this.expr(e.a);
        const b = this.expr(e.b);
        return this.binary(e.op, a, b, e.at, this.prog.version === 3 && !this.realContext && e.op === '/' && this.isInt(e.a) && this.isInt(e.b) ? 'int/' : undefined);
      }
      case 'cast': {
        const a = this.expr(e.a);
        if (a.t === 'lit') {
          if (e.type.name === 'bit') return lit(Math.trunc(a.v) % 2 ** this.sizeOf(e.type));
          return lit(this.coerce(e.type.name, a.v, e.at));
        }
        return e.type.name === 'bit' ? a : this.toType(e.type.name, a);
      }
      case 'call': {
        if (this.defs.has(e.name)) {
          const r = this.callDef(e.name, e.args, e.at);
          if (!r) this.fail(`${e.name} returns nothing`, e.at);
          return r;
        }
        const f = Object.hasOwn(FUNCS, e.name) ? FUNCS[e.name] : undefined;
        if (!f) {
          const s = suggest(e.name, [...Object.keys(FUNCS), ...this.defs.keys()]);
          this.fail(`${e.name} is not a function or subroutine`, e.at, s ? `did you mean ${s}?` : undefined);
        }
        if (f.length !== e.args.length) this.fail(`${e.name} takes ${f.length} argument${f.length === 1 ? '' : 's'}, got ${e.args.length}`, e.at);
        const r = f(...e.args.map((a) => this.constant(a, `the argument of ${e.name}`)));
        if (!Number.isFinite(r)) this.fail(`${e.name} gives ${r}`, e.at);
        return lit(r);
      }
    }
  }
  private callDef(name: string, args: Expr[], at: number): CExpr | null {
    const d = this.defs.get(name)!;
    if (args.length !== d.params.length) this.fail(`${name} takes ${d.params.length} arguments, got ${args.length}`, at);
    if (this.callDepth > 60) this.fail(`subroutine ${name} recurses too deeply`, at);
    const frame = new Scope(this.global);
    const setup = this.scope;
    const used = new Set<number>();
    d.params.forEach((p, i) => {
      if (p.type.name === 'qubit') {
        const q = this.qubits(args[i]);
        const want = this.sizeOf(p.type);
        if (q.idx.length !== want) this.fail(`${name} expects ${want} qubit${want === 1 ? '' : 's'} for ${p.name}, got ${q.idx.length}`, args[i].at);
        for (const k of q.idx) {
          if (used.has(k)) this.fail(`${name} receives the same qubit twice`, args[i].at);
          used.add(k);
        }
        frame.names.set(p.name, { k: 'qubits', idx: q.idx, scalar: !p.type.size });
      } else if (p.type.name === 'bit') {
        const v = this.value(args[i]);
        this.callDepth++;
        const idx = this.allocBits(p.name, this.sizeOf(p.type));
        this.callDepth--;
        this.emit({ kind: 'setbit', start: idx[0], width: idx.length, value: v });
        frame.names.set(p.name, { k: 'bits', idx, scalar: !p.type.size });
      } else {
        const v = this.value(args[i]);
        const ent: NumVar = { k: 'num', type: p.type.name, value: 0, slot: -1, depth: this.depth, at: p.at, constant: false };
        if (v.t === 'lit' && !this.runtime.has(p.at)) ent.value = this.coerce(p.type.name, v.v, args[i].at);
        else {
          ent.slot = this.vars.length;
          if (p.type.name === 'int' || p.type.name === 'uint' || p.type.name === 'bool') this.intVars.add(ent.slot);
          this.vars.push(p.name);
          this.emit({ kind: 'setvar', i: ent.slot, value: v.t === 'lit' ? lit(this.coerce(p.type.name, v.v, args[i].at)) : this.toType(p.type.name, v) });
        }
        frame.names.set(p.name, ent);
      }
    });
    const savedReturn = this.returnDepth;
    this.scope = frame;
    this.callDepth++;
    this.returnDepth = this.depth;
    try {
      this.stmts(d.body);
    } catch (e) {
      if (!(e instanceof ReturnSignal)) throw e;
      if (!d.ret && e.value) this.fail(`${name} has no return type but returns a value`, at);
      return e.value;
    } finally {
      this.scope = setup;
      this.callDepth--;
      this.returnDepth = savedReturn;
    }
    if (d.ret) this.fail(`${name} ends without returning a value`, d.at);
    return null;
  }

  private gateCall(s: Extract<Stmt, { t: 'gate' }>): void {
    const params = s.params.map((p) => this.real(p, 'a gate angle'));
    const args = s.args.map((a) => this.qubits(a));
    const sizes = [...new Set(args.filter((a) => !a.scalar).map((a) => a.idx.length))];
    if (sizes.length > 1) this.fail(`registers of sizes ${sizes.join(' and ')} cannot be broadcast together`, s.at);
    const reps = sizes[0] ?? 1;
    for (let k = 0; k < reps; k++) {
      const qs = args.map((a) => (a.scalar ? a.idx[0] : a.idx[k]));
      if (new Set(qs).size !== qs.length) this.fail(`${s.name} uses the same qubit twice`, s.at);
      for (const o of this.applyMods(s.mods, s.name, params, qs, s.at, 0)) this.emit(o);
    }
  }
  private applyMods(mods: Modifier[], name: string, params: number[], qs: number[], at: number, level: number): GateOp[] {
    if (!mods.length) return this.expandGate(name, params, qs, at, level);
    const [m, ...rest] = mods;
    switch (m.kind) {
      case 'inv': return this.applyMods(rest, name, params, qs, at, level).reverse().map(inverseOp);
      case 'pow': return powOps(this.applyMods(rest, name, params, qs, at, level), this.real(m.arg!, 'an exponent'), (msg) => this.fail(msg, m.at));
      case 'ctrl': case 'negctrl': {
        const k = m.arg ? this.constant(m.arg, 'the number of controls') : 1;
        if (!Number.isInteger(k) || k < 1) this.fail('the number of controls must be a positive integer', m.at);
        if (qs.length < k) this.fail(`${m.kind} needs ${k} more qubit${k === 1 ? '' : 's'}`, m.at);
        const ctl = qs.slice(0, k);
        const body = this.applyMods(rest, name, params, qs.slice(k), at, level).map((g): GateOp => ({ ...g, controls: [...ctl, ...g.controls] }));
        if (m.kind === 'ctrl') return body;
        const flips = ctl.map((q): GateOp => ({ kind: 'gate', name: 'x', params: [], targets: [q], controls: [] }));
        return [...flips, ...body, ...flips];
      }
    }
  }
  private expandGate(name: string, params: number[], qs: number[], at: number, level: number): GateOp[] {
    if (level > 60) this.fail(`gate ${name} expands too deeply`, at, 'gates cannot be recursive');
    const def = this.gates.get(name);
    const b = def ? undefined : this.builtins.get(name);
    if (!def && !b) {
      if (!this.included && Object.hasOwn(INCLUDED, name)) this.fail(`gate ${name} is not defined`, at, `add include "${this.prog.version === 2 ? 'qelib1.inc' : 'stdgates.inc'}";`);
      const s = suggest(name, [...this.gates.keys(), ...this.builtins.keys()]);
      this.fail(`gate ${name} is not defined`, at, this.defs.has(name) ? `${name} is a subroutine; call it with parentheses` : s ? `did you mean ${s}?` : undefined);
    }
    const np = def ? def.params.length : b!.params;
    const nq = def ? def.qubits.length : b!.qubits;
    if (params.length !== np) this.fail(`gate ${name} takes ${np} parameter${np === 1 ? '' : 's'}, got ${params.length}`, at);
    if (qs.length !== nq) this.fail(`gate ${name} acts on ${nq} qubit${nq === 1 ? '' : 's'}, got ${qs.length}`, at);
    if (b) return b.build(params, qs);
    // Inside a gate body only parameters, constants and the gate's own qubits are visible.
    const frame = new Scope(null);
    for (const [k, v] of this.global.names) if (v.k === 'num' && v.constant) frame.names.set(k, v);
    def!.params.forEach((p, i) => frame.names.set(p, { k: 'num', type: 'angle', value: params[i], slot: -1, depth: 0, at, constant: true }));
    def!.qubits.forEach((q, i) => frame.names.set(q, { k: 'qubits', idx: [qs[i]], scalar: true }));
    const saved = this.scope;
    this.scope = frame;
    const out: GateOp[] = [];
    const walk = (body: Stmt[]): void => {
      for (const st of body) {
        if (st.t === 'gate') {
          const ps = st.params.map((p) => this.real(p, 'a gate angle'));
          const q = st.args.map((a) => this.qubits(a).idx[0]);
          if (new Set(q).size !== q.length) this.fail(`${st.name} uses the same qubit twice`, st.at);
          out.push(...this.applyMods(st.mods, st.name, ps, q, st.at, level + 1));
          if (out.length > MAX_OPS) this.fail(`gate ${name} expands to more than ${MAX_OPS} operations`, st.at);
        } else if (st.t === 'for' && st.range?.t === 'range' && st.range.a && st.range.b) {
          const a = this.constant(st.range.a, 'a loop bound');
          const z = this.constant(st.range.b, 'a loop bound');
          const step = st.range.step ? this.constant(st.range.step, 'a loop step') : 1;
          for (const v of this.loopValues(a, z, step, st.at))
            this.inner(() => {
              this.scope.names.set(st.name, { k: 'num', type: 'int', value: v, slot: -1, depth: 0, at: st.at, constant: true });
              walk(st.body);
            });
        } else if (st.t !== 'barrier') this.fail(`${st.t} is not allowed inside a gate body`, st.at);
      }
    };
    try {
      walk(def!.body);
    } finally {
      this.scope = saved;
    }
    return out;
  }
}

const SCALES = new Set(['rx', 'ry', 'rz', 'rxx', 'ryy', 'rzz', 'p', 'gphase']);
function powOps(ops: GateOp[], k: number, fail: (m: string) => never): GateOp[] {
  if (Number.isInteger(k)) {
    const base = k < 0 ? ops.slice().reverse().map(inverseOp) : ops;
    if (Math.abs(k) * base.length > MAX_OPS) fail('power expands to too many gates');
    const out: GateOp[] = [];
    for (let i = 0; i < Math.abs(k); i++) out.push(...base);
    return out;
  }
  if (ops.length === 0) return [];
  if (ops.length === 1) {
    const g = ops[0];
    const a = g.params[0];
    // A rotation by less than a full turn has its principal power at the scaled angle.
    if (SCALES.has(g.name) && Math.abs(a) < (g.name === 'p' || g.name === 'gphase' ? Math.PI : 2 * Math.PI)) return [{ ...g, params: [a * k] }];
    if (g.name === 'gphase') return [{ ...g, params: [Math.atan2(Math.sin(a), Math.cos(a)) * k] }];
    return [{ kind: 'gate', name: 'unitary', params: [], targets: g.targets, controls: g.controls, matrix: unitaryPower(opMatrix(g), k) }];
  }
  const qs = [...new Set(ops.flatMap((g) => [...g.targets, ...g.controls]))];
  if (qs.length === 0) return powOps([{ ...ops[0], params: [ops.reduce((s, g) => s + g.params[0], 0)] }], k, fail);
  if (qs.length > 6) fail('a fractional power of a gate on more than 6 qubits is not supported');
  const m: Mat = unitaryPower(blockUnitary(ops, qs).matrix!, k);
  return [{ kind: 'gate', name: 'unitary', params: [], targets: qs, controls: [], matrix: m }];
}

/** Parse and elaborate OpenQASM 2 or 3 source. */
export function parseQasm(src: string): Circuit {
  if (src.length > 4_000_000) throw new Error('source is over 4 MB');
  const prog = parseProgram(src);
  const runtime = new Set<number>();
  for (;;) {
    try {
      return new Elaborator(prog, runtime).run();
    } catch (e) {
      // A variable turned out to depend on a measurement: give it a run-time slot and start again.
      if (e instanceof Demote && !runtime.has(e.at)) runtime.add(e.at);
      else throw e;
    }
  }
}
