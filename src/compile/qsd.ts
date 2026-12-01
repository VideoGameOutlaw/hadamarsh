import type { GateOp } from '../core/circuit.ts';
import { csd, eigUnitary } from '../core/linalg.ts';
import { Mat } from '../core/matrix.ts';
import { cx, gate, synth1 } from './onequbit.ts';
import { mergePhase, synth2 } from './kak.ts';

/** Uniformly controlled rotation: angles[i] applies when the controls read i (controls[0] is the low bit). */
export function muxRotation(axis: 'ry' | 'rz', angles: ArrayLike<number>, controls: readonly number[], t: number): GateOp[] {
  const k = controls.length;
  const N = 2 ** k;
  const gray = (i: number): number => i ^ (i >> 1);
  const parity = (v: number): number => {
    let p = 0;
    for (let x = v; x; x &= x - 1) p ^= 1;
    return p;
  };
  const out: GateOp[] = [];
  for (let i = 0; i < N; i++) {
    let a = 0;
    for (let j = 0; j < N; j++) a += parity(j & gray(i)) ? -angles[j] : angles[j];
    if (Math.abs(a / N) > 1e-14) out.push(gate(axis, [t], [a / N]));
    if (k > 0) {
      const diff = gray(i) ^ gray((i + 1) % N);
      out.push(cx(controls[Math.log2(diff)], t));
    }
  }
  return out;
}

/** Split block-diagonal (a + b) as (V x I)(D + D^dagger)(W x I). */
function demultiplex(a: Mat, b: Mat): { v: Mat; w: Mat; angles: number[] } {
  const { d, v } = eigUnitary(a.mul(b.dagger()));
  const phi = d.map(([x, y]) => Math.atan2(y, x) / 2);
  const w = Mat.diag(phi.map((t) => [Math.cos(t), Math.sin(t)] as const)).mul(v.dagger()).mul(b);
  return { v, w, angles: phi.map((t) => -2 * t) };
}

/** Quantum Shannon decomposition into one-qubit gates and CNOTs. qs[0] is the low bit. */
export function qsd(u: Mat, qs: readonly number[]): GateOp[] {
  if (u.rows !== 2 ** qs.length) throw new Error('matrix size does not match the qubit list');
  return mergePhase(rec(u, qs));
}

function rec(u: Mat, qs: readonly number[]): GateOp[] {
  if (qs.length === 1) return synth1(u, qs[0]);
  if (qs.length === 2) return synth2(u, [qs[0], qs[1]]);
  const top = qs[qs.length - 1];
  const low = qs.slice(0, -1);
  const f = csd(u);
  const L = demultiplex(f.l0, f.l1);
  const Rr = demultiplex(f.r0, f.r1);
  const ry = Array.from(f.c, (c, i) => 2 * Math.atan2(f.s[i], c));
  return [
    ...rec(Rr.w, low),
    ...muxRotation('rz', Rr.angles, low, top),
    ...rec(Rr.v, low),
    ...muxRotation('ry', ry, low, top),
    ...rec(L.w, low),
    ...muxRotation('rz', L.angles, low, top),
    ...rec(L.v, low),
  ];
}

/** CNOT count of the unoptimised recursion: three per two-qubit leaf plus 3 * 2^(n-1) per level. */
export function qsdCnotBound(n: number): number {
  return n === 1 ? 0 : n === 2 ? 3 : 4 * qsdCnotBound(n - 1) + 3 * 2 ** (n - 1);
}
