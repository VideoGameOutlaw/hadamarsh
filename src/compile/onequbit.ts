import type { GateOp } from '../core/circuit.ts';
import { Mat } from '../core/matrix.ts';
import { GATE_INFO, type GateName } from '../core/gates.ts';

export const TAU = 2 * Math.PI;
/** Reduce an angle to (-pi, pi]. */
export function wrap(a: number): number {
  let x = a % TAU;
  if (x > Math.PI) x -= TAU;
  if (x <= -Math.PI) x += TAU;
  return Math.abs(x) < 1e-14 ? 0 : x;
}

/** U = e^{i alpha} Rz(beta) Ry(gamma) Rz(delta). */
export function zyz(m: Mat): { alpha: number; beta: number; gamma: number; delta: number } {
  const arg = (i: number, j: number, s = 1): number => Math.atan2(s * m.get(i, j)[1], s * m.get(i, j)[0]);
  const c = Math.hypot(...m.get(0, 0));
  const s = Math.hypot(...m.get(1, 0));
  const gamma = 2 * Math.atan2(s, c);
  if (s < 1e-12) return { alpha: (arg(0, 0) + arg(1, 1)) / 2, beta: arg(1, 1) - arg(0, 0), gamma: 0, delta: 0 };
  if (c < 1e-12) {
    const a = arg(1, 0);
    const b = arg(0, 1, -1);
    return { alpha: (a + b) / 2, beta: a - b, gamma: Math.PI, delta: 0 };
  }
  // The entries are a00 = alpha - sum/2, a11 = alpha + sum/2, a10 = alpha + diff/2 and -a01 = alpha - diff/2, with sum and
  // diff those of beta and delta. Read alpha from the larger pair: the arguments of tiny entries are mostly rounding.
  const [lo, hi] = c >= s ? [arg(0, 0), arg(1, 1)] : [arg(0, 1, -1), arg(1, 0)];
  const alpha = (lo + hi) / 2;
  const major = hi - lo;
  const minor = 2 * (arg(1, c >= s ? 0 : 1) - alpha);
  const [sum, diff] = c >= s ? [major, minor] : [minor, major];
  return { alpha, beta: (sum + diff) / 2, gamma, delta: (sum - diff) / 2 };
}

export const gate = (name: GateName, targets: number[], params: number[] = [], controls: number[] = []): GateOp => {
  if (name !== 'unitary' && GATE_INFO[name].qubits !== targets.length) throw new Error(`bad arity for ${name}`);
  return { kind: 'gate', name, params, targets, controls };
};
export const cx = (c: number, t: number): GateOp => gate('x', [t], [], [c]);
export const phase = (a: number): GateOp => gate('gphase', [], [a]);

const near = (a: number, b: number): boolean => Math.abs(wrap(a - b)) < 1e-10;

/** Emit a one-qubit matrix as the shortest of: nothing, a single rotation, or a u gate, plus a global phase. */
export function synth1(m: Mat, q: number): GateOp[] {
  const { alpha, beta, gamma, delta } = zyz(m);
  const out: GateOp[] = [];
  let ph = alpha;
  if (near(gamma, 0)) {
    const a = wrap(beta + delta);
    if (Math.abs(a) > 1e-12) out.push(gate('p', [q], [a]));
    ph = alpha - (beta + delta) / 2;
  } else {
    out.push(gate('u', [q], [gamma, wrap(beta), wrap(delta)]));
    ph = alpha - (beta + delta) / 2;
  }
  // wrap() may move an angle by 2 pi, which changes only the u/p phase by a full turn: nothing to fix.
  if (Math.abs(wrap(ph)) > 1e-12) out.push(phase(wrap(ph)));
  return out;
}

const NAMED: [GateName, number][] = [['z', Math.PI], ['s', Math.PI / 2], ['sdg', -Math.PI / 2], ['t', Math.PI / 4], ['tdg', -Math.PI / 4]];
/** p(a) written with a named gate when the angle allows it. */
export function phaseGate(a: number, q: number): GateOp[] {
  if (near(a, 0)) return [];
  for (const [n, v] of NAMED) if (near(a, v)) return [gate(n, [q])];
  if (near(a, (3 * Math.PI) / 4)) return [gate('s', [q]), gate('t', [q])];
  if (near(a, (-3 * Math.PI) / 4)) return [gate('sdg', [q]), gate('tdg', [q])];
  return [gate('p', [q], [wrap(a)])];
}
