import { evalExpr, type Circuit, type Op } from '../core/circuit.ts';
import { Rng } from '../core/rng.ts';
import { fuseGates, StateVector } from './statevector.ts';

/** What a backend must do so the shot runner can drive it through classical control. */
export interface Backend {
  gate(op: Extract<Op, { kind: 'gate' }>): void;
  measure(q: number): 0 | 1;
  reset(q: number): void;
}

const MAX_LOOP = 100_000;

/** Interpret a circuit against a backend, honouring control flow. Returns the classical memory. */
export function interpret(c: Circuit, b: Backend, after?: (op: Op) => void): { bits: Uint8Array; vars: Float64Array } {
  const bits = new Uint8Array(c.numBits);
  const vars = new Float64Array(c.vars.length);
  const walk = (ops: readonly Op[]): void => {
    for (const o of ops) {
      switch (o.kind) {
        case 'gate': b.gate(o); break;
        case 'measure': bits[o.bit] = b.measure(o.qubit); break;
        case 'reset': b.reset(o.qubit); break;
        case 'barrier': break;
        case 'if': walk(evalExpr(o.cond, bits, vars) ? o.then : o.else); break;
        case 'while': {
          let k = 0;
          while (evalExpr(o.cond, bits, vars)) {
            if (++k > MAX_LOOP) throw new Error(`while loop passed ${MAX_LOOP} iterations`);
            walk(o.body);
          }
          break;
        }
        case 'setbit': {
          let v = evalExpr(o.value, bits, vars);
          for (let i = 0; i < o.width; i++) {
            bits[o.start + i] = ((v % 2) + 2) % 2;
            v = Math.floor(v / 2);
          }
          break;
        }
        case 'setvar': vars[o.i] = evalExpr(o.value, bits, vars); break;
      }
      after?.(o);
    }
  };
  walk(c.ops);
  return { bits, vars };
}

export interface Counts {
  shots: number;
  /** Keys print bit n-1 on the left, as in most toolkits. */
  counts: Record<string, number>;
  method: string;
}

export const bitString = (bits: ArrayLike<number>): string => Array.from(bits).reverse().join('');

/** True if every measurement comes after the last gate on its qubit and nothing is classically controlled. */
export function measurementsTerminal(c: Circuit): boolean {
  const done = new Set<number>();
  for (const o of c.ops) {
    if (o.kind === 'measure') done.add(o.qubit);
    else if (o.kind === 'gate') {
      if ([...o.targets, ...o.controls].some((q) => done.has(q))) return false;
    } else if (o.kind !== 'barrier') return false;
  }
  return true;
}

export function sampleIndex(cum: Float64Array, r: number): number {
  let lo = 0;
  let hi = cum.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (cum[mid] > r) hi = mid;
    else lo = mid + 1;
  }
  return lo;
}

/** Sample a circuit with the state-vector simulator. */
export function runShots(c: Circuit, shots: number, seed = 1): Counts {
  const rng = new Rng(seed);
  const counts: Record<string, number> = {};
  const add = (k: string): void => void (counts[k] = (counts[k] ?? 0) + 1);
  if (measurementsTerminal(c)) {
    const s = new StateVector(c.numQubits);
    for (const g of fuseGates(c.gates())) s.apply(g);
    const cum = s.probabilities();
    for (let i = 1; i < cum.length; i++) cum[i] += cum[i - 1];
    const ms = c.ops.filter((o) => o.kind === 'measure');
    const total = cum[cum.length - 1];
    for (let k = 0; k < shots; k++) {
      const idx = sampleIndex(cum, rng.next() * total);
      const bits = new Uint8Array(c.numBits);
      for (const m of ms) bits[m.bit] = (idx >> m.qubit) & 1;
      add(bitString(bits));
    }
    return { shots, counts, method: 'statevector, one pass then sampling' };
  }
  for (let k = 0; k < shots; k++) {
    const s = new StateVector(c.numQubits);
    const { bits } = interpret(c, { gate: (o) => s.apply(o), measure: (q) => s.measure(q, rng), reset: (q) => s.reset(q, rng) });
    add(bitString(bits));
  }
  return { shots, counts, method: 'statevector, one run per shot' };
}
