import { Circuit } from '../core/circuit.ts';
import { Mat } from '../core/matrix.ts';
import { Rng } from '../core/rng.ts';
import { StateVector } from '../sim/statevector.ts';
import { sampleIndex } from '../sim/runner.ts';

/** Quantum Fourier transform on the listed qubits: |x> -> 2^{-n/2} sum_y e^{2 pi i x y / 2^n} |y>. */
export function qft(c: Circuit, qs: readonly number[], inverse = false): Circuit {
  const n = qs.length;
  const t = new Circuit(c.numQubits);
  for (let i = n - 1; i >= 0; i--) {
    t.h(qs[i]);
    for (let j = i - 1; j >= 0; j--) t.cp(Math.PI / 2 ** (i - j), qs[j], qs[i]);
  }
  for (let i = 0; i < n >> 1; i++) t.swap(qs[i], qs[n - 1 - i]);
  c.ops.push(...(inverse ? t.inverse() : t).ops);
  return c;
}

export function qftCircuit(n: number): Circuit { return qft(new Circuit(n), [...Array(n).keys()]); }

/** Estimate the phase of p(2 pi phi) on |1> with `bits` counting qubits (0..bits-1); the eigenstate is qubit `bits`. */
export function phaseEstimation(phi: number, bits: number): Circuit {
  const c = new Circuit(bits + 1, bits);
  c.x(bits);
  for (let k = 0; k < bits; k++) c.h(k).cp(2 * Math.PI * phi * 2 ** k, k, bits);
  qft(c, [...Array(bits).keys()], true);
  for (let k = 0; k < bits; k++) c.measure(k, k);
  return c;
}

/** Grover search for the listed basis states. */
export function grover(n: number, marked: readonly number[], iterations?: number): Circuit {
  const qs = [...Array(n).keys()];
  const c = new Circuit(n, n);
  const k = iterations ?? Math.max(1, Math.round(Math.PI / (4 * Math.asin(Math.sqrt(marked.length / 2 ** n))) - 0.5));
  const flip = (m: number): void => {
    for (const q of qs) if (!((m >> q) & 1)) c.x(q);
    c.add('z', [n - 1], [], qs.slice(0, -1));
    for (const q of qs) if (!((m >> q) & 1)) c.x(q);
  };
  for (const q of qs) c.h(q);
  for (let i = 0; i < k; i++) {
    for (const m of marked) flip(m);
    for (const q of qs) c.h(q);
    flip(0);
    for (const q of qs) c.h(q);
  }
  return c.measureAll();
}

/** Permutation |y> -> |a y mod N> on w qubits as a matrix (identity on y >= N). */
export function modMulMatrix(a: number, N: number, w: number): Mat {
  const d = 2 ** w;
  const m = new Mat(d, d);
  for (let y = 0; y < d; y++) m.set(y < N ? (a * y) % N : y, y, 1);
  return m;
}
export function gcd(a: number, b: number): number { return b === 0 ? a : gcd(b, a % b); }

/** Order finding: `bits` counting qubits (low) and a work register holding 1. */
export function orderFinding(a: number, N: number, bits: number): Circuit {
  if (gcd(a, N) !== 1) throw new Error(`${a} and ${N} share a factor`);
  const w = Math.ceil(Math.log2(N));
  const c = new Circuit(bits + w, bits);
  const work = Array.from({ length: w }, (_, i) => bits + i);
  for (let k = 0; k < bits; k++) c.h(k);
  c.x(work[0]);
  let p = a % N;
  for (let k = 0; k < bits; k++) {
    c.ops.push({ kind: 'gate', name: 'unitary', params: [], targets: work, controls: [k], matrix: modMulMatrix(p, N, w) });
    p = (p * p) % N;
  }
  qft(c, [...Array(bits).keys()], true);
  for (let k = 0; k < bits; k++) c.measure(k, k);
  return c;
}

/** Continued-fraction convergents of y / 2^bits with denominator below N. */
export function convergents(y: number, bits: number, N: number): number[] {
  const out: number[] = [];
  let a = y;
  let b = 2 ** bits;
  let q0 = 0;
  let q1 = 1;
  while (b) {
    const t = Math.floor(a / b);
    [a, b] = [b, a - t * b];
    [q0, q1] = [t * q0 + q1, q0];
    if (q0 >= N) break;
    out.push(q0);
  }
  return out;
}

export interface ShorResult { order: number; factors: [number, number] | null; samples: number[] }
/** Factor a small odd N by simulated order finding on base a. */
export function shor(N: number, a: number, seed = 1, shots = 24): ShorResult {
  const bits = 2 * Math.ceil(Math.log2(N));
  if (bits + bits / 2 > 22) throw new Error('that N needs more than 22 qubits');
  const c = orderFinding(a, N, bits);
  const s = new StateVector(c.numQubits);
  for (const g of c.gates()) s.apply(g);
  const marg = new Float64Array(2 ** bits);
  const pr = s.probabilities();
  for (let i = 0; i < pr.length; i++) marg[i & (marg.length - 1)] += pr[i];
  for (let i = 1; i < marg.length; i++) marg[i] += marg[i - 1];
  const rng = new Rng(seed);
  const powMod = (e: number): number => {
    let r = 1;
    for (let i = 0; i < e; i++) r = (r * a) % N;
    return r;
  };
  const samples: number[] = [];
  let order = 0;
  for (let k = 0; k < shots; k++) {
    const y = sampleIndex(marg, rng.next() * marg[marg.length - 1]);
    samples.push(y);
    for (const q of convergents(y, bits, N)) if (powMod(q) === 1 && (order === 0 || q < order)) order = q;
  }
  if (!order) return { order: 0, factors: null, samples };
  if (order % 2 === 1 || powMod(order / 2) === N - 1) return { order, factors: null, samples };
  const f = gcd(powMod(order / 2) - 1, N);
  return { order, factors: f > 1 && f < N ? [f, N / f] : null, samples };
}

/** Teleport the state u(theta, phi, lambda)|0> from qubit 0 to qubit 2 using mid-circuit measurement. */
export function teleport(theta: number, phi: number, lam: number): Circuit {
  const c = new Circuit(3, 2);
  c.add('u', [0], [theta, phi, lam]).h(1).cx(1, 2).cx(0, 1).h(0).measure(0, 0).measure(1, 1);
  const g = (name: 'x' | 'z', bit: number): void =>
    void c.ops.push({ kind: 'if', cond: { t: 'bit', i: bit }, then: [{ kind: 'gate', name, params: [], targets: [2], controls: [] }], else: [] });
  g('x', 1);
  g('z', 0);
  return c;
}

/** CHSH value of a Bell pair for measurement angles in the X-Z plane. */
export function chsh(a0: number, a1: number, b0: number, b1: number): number {
  const corr = (a: number, b: number): number => {
    const s = StateVector.run(new Circuit(2).h(0).cx(0, 1).ry(-a, 0).ry(-b, 1));
    return s.expectation('ZZ');
  };
  return corr(a0, b0) + corr(a0, b1) + corr(a1, b0) - corr(a1, b1);
}

export function ghz(n: number): Circuit {
  const c = new Circuit(n, n).h(0);
  for (let q = 1; q < n; q++) c.cx(q - 1, q);
  return c;
}

/** Discrete-time coined walk on a cycle of 2^m sites: coin is qubit 0, position qubits 1..m. */
export function quantumWalk(m: number, steps: number, start: number): Circuit {
  const c = new Circuit(m + 1, m);
  const pos = Array.from({ length: m }, (_, i) => i + 1);
  for (let i = 0; i < m; i++) if ((start >> i) & 1) c.x(pos[i]);
  // Symmetric initial coin.
  c.h(0).s(0);
  for (let t = 0; t < steps; t++) {
    c.h(0);
    for (let i = m - 1; i >= 0; i--) c.add('x', [pos[i]], [], [0, ...pos.slice(0, i)]); // +1 if coin is 1
    c.x(0);
    for (let i = 0; i < m; i++) c.add('x', [pos[i]], [], [0, ...pos.slice(0, i)]); // -1 if coin is 0
    c.x(0);
  }
  for (let i = 0; i < m; i++) c.measure(pos[i], i);
  return c;
}
