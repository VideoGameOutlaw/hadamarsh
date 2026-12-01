import type { GateOp } from '../core/circuit.ts';
import { gate } from '../compile/onequbit.ts';
import type { GateName } from '../core/gates.ts';

/** A gate known without a definition. qs are the arguments in source order (controls first). */
export interface Builtin {
  params: number;
  qubits: number;
  build: (p: number[], q: number[]) => GateOp[];
  /** Part of the official include file; the rest are extensions that a program may redefine. */
  std: boolean;
}

const plain = (name: GateName, params: number, qubits = 1, controls = 0, std = true): Builtin => ({
  params, qubits: qubits + controls, std,
  build: (p, q) => [gate(name, q.slice(controls), p, q.slice(0, controls))],
});

/** OpenQASM 3.0 built-in U carries the phase e^{i theta/2} relative to the u gate used internally. */
const U3: Builtin = { params: 3, qubits: 1, std: true, build: (p, q) => [gate('u', q, p), gate('gphase', [], [p[0] / 2])] };
const U2: Builtin = { params: 3, qubits: 1, std: true, build: (p, q) => [gate('u', q, p)] };

export const ALWAYS: Record<2 | 3, Record<string, Builtin>> = {
  3: { U: U3, gphase: plain('gphase', 1, 0) },
  2: { U: U2, CX: plain('x', 0, 1, 1) },
};

const u2 = (p: number[]): number[] => [Math.PI / 2, p[0], p[1]];
export const INCLUDED: Record<string, Builtin> = {
  id: plain('id', 0), x: plain('x', 0), y: plain('y', 0), z: plain('z', 0), h: plain('h', 0), s: plain('s', 0), sdg: plain('sdg', 0),
  t: plain('t', 0), tdg: plain('tdg', 0), sx: plain('sx', 0), rx: plain('rx', 1), ry: plain('ry', 1), rz: plain('rz', 1),
  p: plain('p', 1), phase: plain('p', 1), u1: plain('p', 1),
  cx: plain('x', 0, 1, 1), CX: plain('x', 0, 1, 1), cy: plain('y', 0, 1, 1), cz: plain('z', 0, 1, 1), ch: plain('h', 0, 1, 1),
  cp: plain('p', 1, 1, 1), cphase: plain('p', 1, 1, 1), crx: plain('rx', 1, 1, 1), cry: plain('ry', 1, 1, 1), crz: plain('rz', 1, 1, 1),
  swap: plain('swap', 0, 2), cswap: plain('swap', 0, 2, 1), ccx: plain('x', 0, 1, 2),
  cu: { params: 4, qubits: 2, std: true, build: (p, q) => [gate('p', [q[0]], [p[3]]), gate('u', [q[1]], p.slice(0, 3), [q[0]])] },
  u2: { params: 2, qubits: 1, std: true, build: (p, q) => [gate('u', q, u2(p))] },
  u3: U2, u: { ...U2, std: false },
  sxdg: plain('sxdg', 0, 1, 0, false), cu1: plain('p', 1, 1, 1, false), cu3: plain('u', 3, 1, 1, false), ccz: plain('z', 0, 1, 2, false),
  c3x: plain('x', 0, 1, 3, false), c4x: plain('x', 0, 1, 4, false), csx: plain('sx', 0, 1, 1, false),
  rxx: plain('rxx', 1, 2, 0, false), ryy: plain('ryy', 1, 2, 0, false), rzz: plain('rzz', 1, 2, 0, false),
  iswap: plain('iswap', 0, 2, 0, false), u0: { params: 1, qubits: 1, std: false, build: () => [] },
};

/** stdgates.inc defines u2 and u3 with the extra phase e^{-i(phi+lambda)/2}; qelib1.inc does not. */
const halfPhase = (p: number[], q: number[], a: number, b: number): GateOp[] => [gate('u', q, p), gate('gphase', [], [-(a + b) / 2])];
export const OVERRIDE3: Record<string, Builtin> = {
  u2: { params: 2, qubits: 1, std: true, build: (p, q) => halfPhase(u2(p), q, p[0], p[1]) },
  u3: { params: 3, qubits: 1, std: true, build: (p, q) => halfPhase(p, q, p[1], p[2]) },
};

/** Definitions the printer writes for gates outside stdgates.inc. The parser recognises this exact text as the built-in. */
export const DEFS3: Record<string, string> = {
  rxx: 'gate rxx(t) a, b { h a; h b; cx a, b; rz(t) b; cx a, b; h a; h b; }',
  ryy: 'gate ryy(t) a, b { sdg a; sdg b; h a; h b; cx a, b; rz(t) b; cx a, b; h a; h b; s a; s b; }',
  rzz: 'gate rzz(t) a, b { cx a, b; rz(t) b; cx a, b; }',
  iswap: 'gate iswap a, b { s a; s b; h a; cx a, b; cx b, a; h b; }',
};
