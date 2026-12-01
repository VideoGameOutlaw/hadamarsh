import { Mat } from '../core/matrix.ts';
import type { GateOp } from '../core/circuit.ts';

export interface NoiseModel {
  /** Depolarizing probability after a one-qubit gate. */
  p1?: number;
  /** Depolarizing probability after a gate on two or more qubits (applied to each adjacent pair it touches). */
  p2?: number;
  /** Amplitude damping rate on every qubit a gate touches. */
  amp?: number;
  /** Phase damping rate on every qubit a gate touches. */
  phase?: number;
  /** Probability that a measurement reports the wrong bit. */
  readout?: number;
}

export const PAULI: Record<'I' | 'X' | 'Y' | 'Z', Mat> = {
  I: Mat.id(2),
  X: Mat.of([[0, 1], [1, 0]]),
  Y: Mat.of([[0, [0, -1]], [[0, 1], 0]]),
  Z: Mat.of([[1, 0], [0, -1]]),
};

export function depolarizing1(p: number): Mat[] {
  return [PAULI.I.scale(Math.sqrt(1 - p)), ...(['X', 'Y', 'Z'] as const).map((k) => PAULI[k].scale(Math.sqrt(p / 3)))];
}
export function depolarizing2(p: number): Mat[] {
  const out: Mat[] = [];
  for (const a of ['I', 'X', 'Y', 'Z'] as const)
    for (const b of ['I', 'X', 'Y', 'Z'] as const)
      out.push(PAULI[b].kron(PAULI[a]).scale(Math.sqrt(a === 'I' && b === 'I' ? 1 - p : p / 15)));
  return out;
}
export function amplitudeDamping(g: number): Mat[] {
  return [Mat.of([[1, 0], [0, Math.sqrt(1 - g)]]), Mat.of([[0, Math.sqrt(g)], [0, 0]])];
}
export function phaseDamping(l: number): Mat[] {
  return [Mat.of([[1, 0], [0, Math.sqrt(1 - l)]]), Mat.of([[0, 0], [0, Math.sqrt(l)]])];
}
export const RESET_KRAUS: Mat[] = [Mat.of([[1, 0], [0, 0]]), Mat.of([[0, 1], [0, 0]])];

/** Largest deviation of sum K^dagger K from the identity. */
export function krausCompleteness(ks: readonly Mat[]): number {
  let s = new Mat(ks[0].cols, ks[0].cols);
  for (const k of ks) s = s.add(k.dagger().mul(k));
  return s.maxDiff(Mat.id(ks[0].cols));
}

/** Channels a noise model inserts after a gate. */
export function channelsAfter(g: GateOp, m: NoiseModel): { kraus: Mat[]; qubits: number[] }[] {
  const qs = [...g.controls, ...g.targets];
  const out: { kraus: Mat[]; qubits: number[] }[] = [];
  if (g.name === 'id' && !m.p1 && !m.amp && !m.phase) return out;
  if (qs.length === 1 && m.p1) out.push({ kraus: depolarizing1(m.p1), qubits: qs });
  if (qs.length >= 2 && m.p2) for (let i = 0; i + 1 < qs.length; i++) out.push({ kraus: depolarizing2(m.p2), qubits: [qs[i], qs[i + 1]] });
  for (const q of qs) {
    if (m.amp) out.push({ kraus: amplitudeDamping(m.amp), qubits: [q] });
    if (m.phase) out.push({ kraus: phaseDamping(m.phase), qubits: [q] });
  }
  return out;
}

export function validateNoise(m: NoiseModel): void {
  for (const [k, v] of Object.entries(m)) if (!(v >= 0 && v <= 1)) throw new Error(`noise parameter ${k} must be between 0 and 1, got ${v}`);
}
