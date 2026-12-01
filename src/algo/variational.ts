import { Circuit, inverseOp, type GateOp } from '../core/circuit.ts';
import { Mat } from '../core/matrix.ts';
import { eigHermitian } from '../core/linalg.ts';
import { StateVector } from '../sim/statevector.ts';

/** Weighted Pauli strings; character i acts on qubit i. */
export interface PauliTerm { coef: number; pauli: string }
export type Hamiltonian = PauliTerm[];

/** |out> = H |s>. */
export function applyHamiltonian(h: Hamiltonian, s: StateVector): StateVector {
  const out = new StateVector(s.n);
  out.re.fill(0);
  for (const t of h) {
    let xm = 0;
    let zm = 0;
    let ys = 0;
    [...t.pauli].forEach((p, q) => {
      if (p === 'X' || p === 'Y') xm |= 1 << q;
      if (p === 'Z' || p === 'Y') zm |= 1 << q;
      if (p === 'Y') ys++;
    });
    // P|i> = i^ys (-1)^{popcount(i & zm)} |i ^ xm>
    const [pr, pi] = [[1, 0], [0, 1], [-1, 0], [0, -1]][ys % 4];
    for (let i = 0; i < s.re.length; i++) {
      let b = i & zm;
      let sign = t.coef;
      for (; b; b &= b - 1) sign = -sign;
      const j = i ^ xm;
      out.re[j] += sign * (pr * s.re[i] - pi * s.im[i]);
      out.im[j] += sign * (pr * s.im[i] + pi * s.re[i]);
    }
  }
  return out;
}
export const energy = (h: Hamiltonian, s: StateVector): number => s.inner(applyHamiltonian(h, s))[0];

/** A circuit whose rotation angles come from a parameter vector: angle = scale * params[index]. */
export interface ParamGate { gate: GateOp; index: number; scale: number }
export interface Ansatz { n: number; params: number; gates: ParamGate[] }

const ROT = new Set(['rx', 'ry', 'rz', 'rxx', 'ryy', 'rzz']);
export class AnsatzBuilder {
  readonly a: Ansatz;
  constructor(n: number, params: number) { this.a = { n, params, gates: [] }; }
  fixed(name: GateOp['name'], targets: number[], controls: number[] = []): this {
    this.a.gates.push({ gate: { kind: 'gate', name, params: [], targets, controls }, index: -1, scale: 0 });
    return this;
  }
  rot(name: 'rx' | 'ry' | 'rz' | 'rxx' | 'ryy' | 'rzz', targets: number[], index: number, scale = 1): this {
    this.a.gates.push({ gate: { kind: 'gate', name, params: [0], targets, controls: [] }, index, scale });
    return this;
  }
}

export function bindAnsatz(a: Ansatz, x: ArrayLike<number>): Circuit {
  const c = new Circuit(a.n);
  for (const g of a.gates) c.ops.push(g.index < 0 ? g.gate : { ...g.gate, params: [g.scale * x[g.index]] });
  return c;
}

/** Generator P of rotation exp(-i theta P / 2), as a gate. */
function applyGenerator(s: StateVector, g: GateOp): void {
  const p = g.name[1] as 'x' | 'y' | 'z';
  for (const q of g.targets) s.apply({ kind: 'gate', name: p, params: [], targets: [q], controls: [] });
}

/** Energy and gradient in one backward sweep (adjoint differentiation): memory for three states only. */
export function adjointGradient(a: Ansatz, h: Hamiltonian, x: ArrayLike<number>): { value: number; grad: Float64Array } {
  const gates = bindAnsatz(a, x).gates();
  const psi = new StateVector(a.n);
  for (const g of gates) psi.apply(g);
  const lam = applyHamiltonian(h, psi);
  const value = psi.inner(lam)[0];
  const grad = new Float64Array(a.params);
  for (let k = gates.length - 1; k >= 0; k--) {
    const { index, scale } = a.gates[k];
    const g = gates[k];
    if (index >= 0) {
      if (!ROT.has(g.name)) throw new Error(`gate ${g.name} has no gradient rule`);
      // dE/dtheta = 2 Re <lam| (-i P / 2) |psi> = Im <lam|P|psi>
      const t = psi.clone();
      applyGenerator(t, g);
      grad[index] += scale * lam.inner(t)[1];
    }
    const inv = inverseOp(g);
    psi.apply(inv);
    lam.apply(inv);
  }
  return { value, grad };
}

export interface OptResult { x: Float64Array; value: number; history: number[]; evaluations: number }
/** Adam with a linearly decaying rate. */
export function minimise(f: (x: Float64Array) => { value: number; grad: Float64Array }, x0: ArrayLike<number>, steps = 300, rate = 0.08): OptResult {
  const x = Float64Array.from(x0);
  const m = new Float64Array(x.length);
  const v = new Float64Array(x.length);
  const history: number[] = [];
  let best = { value: Infinity, x: x.slice() };
  for (let t = 1; t <= steps; t++) {
    const r = f(x);
    history.push(r.value);
    if (r.value < best.value) best = { value: r.value, x: x.slice() };
    for (let i = 0; i < x.length; i++) {
      m[i] = 0.9 * m[i] + 0.1 * r.grad[i];
      v[i] = 0.999 * v[i] + 0.001 * r.grad[i] ** 2;
      x[i] -= ((rate * m[i]) / (1 - 0.9 ** t) / (Math.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-9)) * (1 - t / (steps + 1));
    }
  }
  return { x: best.x, value: best.value, history, evaluations: steps };
}

/** Transverse-field Ising chain: -J sum ZZ - g sum X. */
export function ising(n: number, J: number, g: number, periodic = false): Hamiltonian {
  const at = (ps: [number, string][]): string => Array.from({ length: n }, (_, q) => ps.find((p) => p[0] === q)?.[1] ?? 'I').join('');
  const h: Hamiltonian = [];
  for (let q = 0; q < (periodic && n > 2 ? n : n - 1); q++) h.push({ coef: -J, pauli: at([[q, 'Z'], [(q + 1) % n, 'Z']]) });
  for (let q = 0; q < n; q++) h.push({ coef: -g, pauli: at([[q, 'X']]) });
  return h;
}

export function hamiltonianMatrix(h: Hamiltonian): Mat {
  const n = h[0].pauli.length;
  const d = 2 ** n;
  const m = new Mat(d, d);
  for (let c = 0; c < d; c++) {
    const v = applyHamiltonian(h, new StateVector(n, c));
    for (let r = 0; r < d; r++) m.set(r, c, v.re[r], v.im[r]);
  }
  return m;
}
export const groundEnergy = (h: Hamiltonian): number => eigHermitian(hamiltonianMatrix(h)).w[0];

/** Alternating ry / cz layers. */
export function hardwareEfficient(n: number, layers: number): Ansatz {
  const b = new AnsatzBuilder(n, n * 2 * (layers + 1));
  let k = 0;
  for (let l = 0; l <= layers; l++) {
    for (let q = 0; q < n; q++) b.rot('ry', [q], k++).rot('rz', [q], k++);
    if (l < layers) for (let q = 0; q + 1 < n; q++) b.fixed('z', [q + 1], [q]);
  }
  return b.a;
}

/** Hamiltonian-variational ansatz for the Ising chain: |+> then alternating ZZ and X layers. */
export function isingAnsatz(n: number, layers: number, periodic = false): Ansatz {
  const b = new AnsatzBuilder(n, 2 * layers);
  for (let q = 0; q < n; q++) b.fixed('h', [q]);
  for (let l = 0; l < layers; l++) {
    for (let q = 0; q < (periodic && n > 2 ? n : n - 1); q++) b.rot('rzz', [q, (q + 1) % n], 2 * l);
    for (let q = 0; q < n; q++) b.rot('rx', [q], 2 * l + 1);
  }
  return b.a;
}

/** Max-cut cost as a Hamiltonian to minimise: sum over edges of (ZZ - 1)/2 (minus the number of cut edges). */
export function maxCut(n: number, edges: readonly [number, number][]): Hamiltonian {
  return edges.flatMap(([a, b]) => [
    { coef: 0.5, pauli: Array.from({ length: n }, (_, q) => (q === a || q === b ? 'Z' : 'I')).join('') },
    { coef: -0.5, pauli: 'I'.repeat(n) },
  ]);
}
export function qaoa(n: number, edges: readonly [number, number][], layers: number): Ansatz {
  const b = new AnsatzBuilder(n, 2 * layers);
  for (let q = 0; q < n; q++) b.fixed('h', [q]);
  for (let l = 0; l < layers; l++) {
    for (const [x, y] of edges) b.rot('rzz', [x, y], 2 * l);
    for (let q = 0; q < n; q++) b.rot('rx', [q], 2 * l + 1, 2);
  }
  return b.a;
}

/** Product formula for exp(-i H t) of the Ising chain; order 1 or 2. */
export function trotterIsing(n: number, J: number, g: number, time: number, steps: number, order: 1 | 2): Circuit {
  const c = new Circuit(n);
  const dt = time / steps;
  const zz = (f: number): void => {
    for (let q = 0; q + 1 < n; q++) c.add('rzz', [q, q + 1], [-2 * J * dt * f]);
  };
  const x = (): void => {
    for (let q = 0; q < n; q++) c.rx(-2 * g * dt, q);
  };
  for (let s = 0; s < steps; s++) {
    zz(order === 2 ? 0.5 : 1);
    x();
    if (order === 2) zz(0.5);
  }
  return c;
}

/** exp(-i H t) by eigendecomposition, for checking product formulas. */
export function exactEvolution(h: Hamiltonian, t: number): Mat {
  const { w, v } = eigHermitian(hamiltonianMatrix(h));
  return v.mul(Mat.diag([...w].map((e) => [Math.cos(e * t), -Math.sin(e * t)] as const))).mul(v.dagger());
}
