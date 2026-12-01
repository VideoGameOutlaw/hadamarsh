import { Circuit, evalExpr, type Op } from '../core/circuit.ts';
import { GATE_INFO, type GateName } from '../core/gates.ts';
import { parseQasm } from '../qasm/elaborate.ts';
import { printQasm3 } from '../qasm/printer.ts';
import { Rng } from '../core/rng.ts';
import { StateVector } from '../sim/statevector.ts';
import { layout } from '../view/draw.ts';

export const MAX_STUDIO_QUBITS = 10;

/** Operations a palette chip can place. */
export interface Chip { id: string; label: string; name: GateName | 'measure' | 'reset'; controls: number; params: number[]; title: string }
export const CHIPS: Chip[] = [
  { id: 'h', label: 'H', name: 'h', controls: 0, params: [], title: 'Hadamard' },
  { id: 'x', label: 'X', name: 'x', controls: 0, params: [], title: 'Pauli X' },
  { id: 'y', label: 'Y', name: 'y', controls: 0, params: [], title: 'Pauli Y' },
  { id: 'z', label: 'Z', name: 'z', controls: 0, params: [], title: 'Pauli Z' },
  { id: 's', label: 'S', name: 's', controls: 0, params: [], title: 'Phase of pi/2' },
  { id: 't', label: 'T', name: 't', controls: 0, params: [], title: 'Phase of pi/4' },
  { id: 'rx', label: 'Rx', name: 'rx', controls: 0, params: [Math.PI / 4], title: 'Rotation about X' },
  { id: 'ry', label: 'Ry', name: 'ry', controls: 0, params: [Math.PI / 4], title: 'Rotation about Y' },
  { id: 'rz', label: 'Rz', name: 'rz', controls: 0, params: [Math.PI / 4], title: 'Rotation about Z' },
  { id: 'cx', label: 'CX', name: 'x', controls: 1, params: [], title: 'Controlled X: choose control, then target' },
  { id: 'cz', label: 'CZ', name: 'z', controls: 1, params: [], title: 'Controlled Z: choose two qubits' },
  { id: 'cp', label: 'CP', name: 'p', controls: 1, params: [Math.PI / 4], title: 'Controlled phase' },
  { id: 'ccx', label: 'CCX', name: 'x', controls: 2, params: [], title: 'Toffoli: two controls, then target' },
  { id: 'swap', label: 'Swap', name: 'swap', controls: 0, params: [], title: 'Swap two qubits' },
  { id: 'rzz', label: 'ZZ', name: 'rzz', controls: 0, params: [Math.PI / 4], title: 'ZZ interaction' },
  { id: 'm', label: 'M', name: 'measure', controls: 0, params: [], title: 'Measure' },
  { id: 'r', label: '|0⟩', name: 'reset', controls: 0, params: [], title: 'Reset' },
];
export function chipArity(c: Chip): number {
  return c.controls + (c.name === 'measure' || c.name === 'reset' || c.name === 'unitary' ? 1 : GATE_INFO[c.name].qubits);
}

/** Copy of a circuit with another operation list and, if needed, more qubits or bits. */
export function rebuild(c: Circuit, ops: Op[], qubits = c.numQubits, bits = c.numBits): Circuit {
  const out = new Circuit(qubits, bits, ops);
  if (qubits === c.numQubits) out.qregs = c.qregs;
  if (bits === c.numBits) out.cregs = c.cregs;
  out.vars = c.vars;
  return out;
}

export function makeOp(chip: Chip, qubits: readonly number[]): Op {
  if (qubits.length !== chipArity(chip)) throw new Error(`${chip.label} needs ${chipArity(chip)} qubits`);
  if (new Set(qubits).size !== qubits.length) throw new Error('choose different qubits');
  if (chip.name === 'measure') return { kind: 'measure', qubit: qubits[0], bit: qubits[0] };
  if (chip.name === 'reset') return { kind: 'reset', qubit: qubits[0] };
  return { kind: 'gate', name: chip.name, params: [...chip.params], controls: qubits.slice(0, chip.controls), targets: qubits.slice(chip.controls) };
}

/** Insert an operation so that it lands at or after the given column. */
export function insertOp(c: Circuit, op: Op, col: number): Circuit {
  const { placed } = layout(c);
  const order = new Map(placed.map((p) => [p.op, p.col]));
  let i = c.ops.findIndex((o) => (order.get(o) ?? -1) >= col);
  if (i < 0) i = c.ops.length;
  // Everything in earlier columns must stay before it, even when listed later.
  const before = c.ops.filter((o, k) => k < i || (order.get(o) ?? Infinity) < col);
  const after = c.ops.filter((o) => !before.includes(o));
  let bits = c.numBits;
  if (op.kind === 'measure') bits = Math.max(bits, op.bit + 1, c.numQubits);
  return rebuild(c, [...before, op, ...after], c.numQubits, bits);
}
export function removeOp(c: Circuit, op: Op): Circuit { return rebuild(c, c.ops.filter((o) => o !== op)); }
export function replaceOp(c: Circuit, op: Op, by: Op): Circuit { return rebuild(c, c.ops.map((o) => (o === op ? by : o))); }

/** Move a gate so its first qubit lands on q, shifting the others by the same amount. */
export function moveOp(c: Circuit, op: Op, q: number, col: number): Circuit {
  let moved: Op;
  if (op.kind === 'gate') {
    const lead = op.controls[0] ?? op.targets[0];
    const d = q - lead;
    const s = (list: number[]): number[] => list.map((x) => x + d);
    moved = { ...op, controls: s(op.controls), targets: s(op.targets) };
    if ([...moved.controls, ...moved.targets].some((x) => x < 0 || x >= c.numQubits)) throw new Error('that does not fit on the register');
  } else if (op.kind === 'measure') moved = { ...op, qubit: q };
  else if (op.kind === 'reset') moved = { ...op, qubit: q };
  else throw new Error('this block can only be edited in the text');
  return insertOp(removeOp(c, op), moved, col);
}

export function usedQubits(ops: readonly Op[]): number {
  let m = 0;
  const walk = (list: readonly Op[]): void => {
    for (const o of list) {
      if (o.kind === 'gate') m = Math.max(m, ...[...o.targets, ...o.controls].map((q) => q + 1), 0);
      else if (o.kind === 'measure' || o.kind === 'reset') m = Math.max(m, o.qubit + 1);
      else if (o.kind === 'barrier') m = Math.max(m, ...o.qubits.map((q) => q + 1));
      else if (o.kind === 'if') { walk(o.then); walk(o.else); }
      else if (o.kind === 'while') walk(o.body);
    }
  };
  walk(ops);
  return m;
}
export function resize(c: Circuit, qubits: number): Circuit {
  if (qubits < 1 || qubits > MAX_STUDIO_QUBITS) throw new Error(`the studio holds 1 to ${MAX_STUDIO_QUBITS} qubits`);
  if (usedQubits(c.ops) > qubits) throw new Error('remove the gates on the last qubit first');
  return rebuild(c, c.ops, qubits);
}

export const toText = (c: Circuit): string => printQasm3(c);
export function fromText(src: string): Circuit {
  const c = parseQasm(src);
  if (c.numQubits < 1) throw new Error('declare at least one qubit');
  if (c.numQubits > MAX_STUDIO_QUBITS) throw new Error(`the studio simulates up to ${MAX_STUDIO_QUBITS} qubits; use the command line for ${c.numQubits}`);
  return c;
}

export interface LiveState { state: StateVector; bits: Uint8Array; sampled: boolean; steps: number }
/** Run the first `steps` top-level operations. Measurements are sampled from the seed. */
export function runTo(c: Circuit, steps: number, seed: number): LiveState {
  const rng = new Rng(seed);
  const s = new StateVector(c.numQubits);
  const bits = new Uint8Array(c.numBits);
  const vars = new Float64Array(c.vars.length);
  let sampled = false;
  let budget = 20_000;
  const walk = (ops: readonly Op[]): void => {
    for (const o of ops) {
      if (--budget < 0) throw new Error('the program runs too long for the live view');
      switch (o.kind) {
        case 'gate': s.apply(o); break;
        case 'measure': sampled = true; bits[o.bit] = s.measure(o.qubit, rng); break;
        case 'reset': sampled = true; s.reset(o.qubit, rng); break;
        case 'if': walk(evalExpr(o.cond, bits, vars) ? o.then : o.else); break;
        case 'while': while (evalExpr(o.cond, bits, vars)) { if (--budget < 0) throw new Error('the loop runs too long for the live view'); walk(o.body); } break;
        case 'setbit': {
          let v = evalExpr(o.value, bits, vars);
          for (let i = 0; i < o.width; i++) { bits[o.start + i] = ((v % 2) + 2) % 2; v = Math.floor(v / 2); }
          break;
        }
        case 'setvar': vars[o.i] = evalExpr(o.value, bits, vars); break;
        default: break;
      }
    }
  };
  walk(c.ops.slice(0, steps));
  return { state: s, bits, sampled, steps };
}

/** Von Neumann entropy in bits of the reduced state of some qubits. */
export function entropy(s: StateVector, qs: readonly number[], eig: (m: ReturnType<StateVector['reduced']>) => Float64Array): number {
  let h = 0;
  for (const w of eig(s.reduced(qs))) if (w > 1e-12) h -= w * Math.log2(w);
  return Math.max(0, h);
}

export { layout };
