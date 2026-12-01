import type { GateOp } from '../core/circuit.ts';
import { eigHermitian } from '../core/linalg.ts';
import { det, Mat } from '../core/matrix.ts';
import { cx, gate, phase, synth1, wrap } from './onequbit.ts';

const R = Math.SQRT1_2;
/** Columns are the magic (Bell) basis. */
const MAGIC = Mat.of([
  [R, 0, 0, [0, R]],
  [0, [0, R], R, 0],
  [0, [0, R], -R, 0],
  [R, 0, 0, [0, -R]],
]);

export interface Kak {
  /** U = e^{i phase} (a1 x a0) exp(i (x XX + y YY + z ZZ)) (b1 x b0); index 0 is the low qubit. */
  phase: number;
  a0: Mat;
  a1: Mat;
  b0: Mat;
  b1: Mat;
  x: number;
  y: number;
  z: number;
}

/** Split a tensor product of two one-qubit unitaries, exact up to rounding. */
export function splitKron(m: Mat): { hi: Mat; lo: Mat } {
  let best = 0;
  let bi = 0;
  let bj = 0;
  for (let i = 0; i < 4; i++)
    for (let j = 0; j < 4; j++) {
      const a = Math.hypot(...m.get(i, j));
      if (a > best) {
        best = a;
        bi = i;
        bj = j;
      }
    }
  const lo = m.sub((bi >> 1) * 2, (bj >> 1) * 2, 2, 2);
  const [dr, di] = det(lo);
  const h = Math.sqrt(Math.hypot(dr, di));
  const ang = Math.atan2(di, dr) / 2;
  const loN = lo.scale(Math.cos(ang) / h, -Math.sin(ang) / h); // det 1
  const hi = new Mat(2, 2);
  for (let i = 0; i < 2; i++)
    for (let j = 0; j < 2; j++) {
      const t = m.sub(2 * i, 2 * j, 2, 2).mul(loN.dagger()).trace();
      hi.set(i, j, t[0] / 2, t[1] / 2);
    }
  return { hi, lo: loN };
}

/** Real orthogonal P that diagonalises a symmetric unitary. */
function diagonaliseSymmetric(m: Mat): Mat {
  let best: Mat | null = null;
  let bestErr = Infinity;
  for (const [a, b] of [[1, 0.6180339], [0.3141592, 1], [1, -1.4142135], [-0.2718281, 1], [1, 0], [0, 1]]) {
    const h = new Mat(4, 4);
    for (let k = 0; k < 16; k++) h.re[k] = a * m.re[k] + b * m.im[k];
    for (let i = 0; i < 4; i++)
      for (let j = 0; j < i; j++) {
        const s = (h.get(i, j)[0] + h.get(j, i)[0]) / 2;
        h.set(i, j, s);
        h.set(j, i, s);
      }
    const { v } = eigHermitian(h);
    const t = v.transpose().mul(m).mul(v);
    let off = 0;
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) off = Math.max(off, Math.hypot(...t.get(i, j)));
    if (off < bestErr) {
      bestErr = off;
      best = v;
    }
    if (off < 1e-13) break;
  }
  return best!;
}

const PX = Mat.of([[0, 1], [1, 0]]);
const PY = Mat.of([[0, [0, -1]], [[0, 1], 0]]);
const PZ = Mat.of([[1, 0], [0, -1]]);

/** Cartan decomposition with coordinates in the Weyl chamber pi/4 >= x >= y >= |z|, and z >= 0 on the x = pi/4 face. */
export function kak(u: Mat): Kak {
  if (u.rows !== 4 || u.cols !== 4) throw new Error('KAK needs a 4x4 matrix');
  if (u.unitarityError() > 1e-8) throw new Error('KAK needs a unitary matrix');
  const [dr, di] = det(u);
  const da = Math.atan2(di, dr) / 4;
  const su = u.scale(Math.cos(da), -Math.sin(da));
  const up = MAGIC.dagger().mul(su).mul(MAGIC);
  const p = diagonaliseSymmetric(up.transpose().mul(up));
  if (det(p)[0] < 0) for (let i = 0; i < 4; i++) p.set(i, 0, -p.get(i, 0)[0]);
  const d = p.transpose().mul(up.transpose().mul(up)).mul(p);
  const th = [0, 1, 2, 3].map((i) => Math.atan2(d.get(i, i)[1], d.get(i, i)[0]) / 2);
  const left = (): Mat => up.mul(p).mul(Mat.diag(th.map((t) => [Math.cos(t), -Math.sin(t)] as const)));
  let k1 = left();
  if (det(k1)[0] < 0) {
    th[0] += Math.PI;
    k1 = left();
  }
  const A = splitKron(MAGIC.mul(k1).mul(MAGIC.dagger()));
  const B = splitKron(MAGIC.mul(p.transpose()).mul(MAGIC.dagger()));
  const k: Kak = {
    phase: da + (th[0] + th[1] + th[2] + th[3]) / 4,
    a0: A.lo, a1: A.hi, b0: B.lo, b1: B.hi,
    x: (th[0] + th[1] - th[2] - th[3]) / 4,
    y: (-th[0] + th[1] - th[2] + th[3]) / 4,
    z: (th[0] - th[1] - th[2] + th[3]) / 4,
  };
  canonicalise(k);
  return k;
}

type Axis = 'x' | 'y' | 'z';
const PAULIS: Record<Axis, Mat> = { x: PX, y: PY, z: PZ };

function canonicalise(k: Kak): void {
  const H = Math.PI / 2;
  const axes: Axis[] = ['x', 'y', 'z'];
  // exp(i pi/2 PP) = i P x P: move multiples of pi/2 into the left locals.
  const shift = (ax: Axis, n: number): void => {
    k[ax] -= n * H;
    for (let i = 0; i < ((n % 4) + 4) % 4; i++) {
      k.a0 = k.a0.mul(PAULIS[ax]);
      k.a1 = k.a1.mul(PAULIS[ax]);
      k.phase += H;
    }
  };
  // A pi/2 rotation about the third axis on both qubits swaps two coordinates.
  const swap = (p: Axis, q: Axis): void => {
    const r = axes.find((t) => t !== p && t !== q)!;
    const c = Mat.id(2).scale(R).add(PAULIS[r].scale(0, -R));
    [k[p], k[q]] = [k[q], k[p]];
    k.a0 = k.a0.mul(c);
    k.a1 = k.a1.mul(c);
    k.b0 = c.dagger().mul(k.b0);
    k.b1 = c.dagger().mul(k.b1);
  };
  // Conjugating one qubit by the third Pauli flips the signs of the other two coordinates.
  const flip = (p: Axis, q: Axis): void => {
    const r = axes.find((t) => t !== p && t !== q)!;
    k[p] = -k[p];
    k[q] = -k[q];
    k.a0 = k.a0.mul(PAULIS[r]);
    k.b0 = PAULIS[r].mul(k.b0);
  };
  for (const ax of axes) shift(ax, Math.round(k[ax] / H)); // now in [-pi/4, pi/4]
  if (Math.abs(k.x) < Math.abs(k.y)) swap('x', 'y');
  if (Math.abs(k.y) < Math.abs(k.z)) swap('y', 'z');
  if (Math.abs(k.x) < Math.abs(k.y)) swap('x', 'y');
  if (k.x < 0 && k.y < 0) flip('x', 'y');
  else if (k.x < 0) flip('x', 'z');
  else if (k.y < 0) flip('y', 'z');
  if (k.x > Math.PI / 4 - 1e-9 && k.z < 0) {
    // (pi/4, y, z) ~ (-pi/4, y, z) ~ (pi/4, y, -z)
    mirror(k);
  }
  k.phase = wrap(k.phase);
}

/** The same gate written with coordinates (pi/2 - x, y, -z). */
function mirror(k: Kak): void {
  k.x = Math.PI / 2 - k.x;
  k.z = -k.z;
  k.a0 = k.a0.mul(PX).mul(PY);
  k.a1 = k.a1.mul(PX);
  k.b0 = PY.mul(k.b0);
  k.phase += Math.PI / 2;
}

/** exp(i (x XX + y YY + z ZZ)) as a matrix. */
export function canonicalGate(x: number, y: number, z: number): Mat {
  const th = [x - y + z, x + y - z, -x - y - z, -x + y + z];
  return MAGIC.mul(Mat.diag(th.map((t) => [Math.cos(t), Math.sin(t)] as const))).mul(MAGIC.dagger());
}

export function kakMatrix(k: Kak): Mat {
  return k.a1.kron(k.a0).mul(canonicalGate(k.x, k.y, k.z)).mul(k.b1.kron(k.b0)).scale(Math.cos(k.phase), Math.sin(k.phase));
}

/** Two-qubit template on (low, high) whose canonical class is the given Weyl point. */
function template(x: number, y: number, z: number): { ops: GateOp[]; cnots: number } {
  const e = 1e-9;
  if (x < e && y < e && Math.abs(z) < e) return { ops: [], cnots: 0 };
  if (Math.abs(x - Math.PI / 4) < e && y < e && Math.abs(z) < e) return { ops: [cx(0, 1)], cnots: 1 };
  if (Math.abs(z) < e) return { ops: [cx(0, 1), gate('rx', [0], [-2 * x]), gate('rz', [1], [-2 * y]), cx(0, 1)], cnots: 2 };
  return {
    ops: [cx(1, 0), gate('rz', [0], [Math.PI / 2 - 2 * z]), gate('ry', [1], [2 * x - Math.PI / 2]), cx(0, 1), gate('ry', [1], [Math.PI / 2 - 2 * y]), cx(1, 0)],
    cnots: 3,
  };
}

export const cnotCost = (k: Kak): number => template(k.x, k.y, k.z).cnots;

/** Synthesise any two-qubit unitary with the minimum number of CNOTs (0 to 3). qs[0] is the low bit. */
export function synth2(u: Mat, qs: readonly [number, number]): GateOp[] {
  const k = kak(u);
  const t = template(k.x, k.y, k.z);
  const map = (g: GateOp): GateOp => ({ ...g, targets: g.targets.map((q) => qs[q]), controls: g.controls.map((q) => qs[q]) });
  if (t.cnots === 0) {
    const all = k.a1.kron(k.a0).mul(canonicalGate(k.x, k.y, k.z)).mul(k.b1.kron(k.b0)).scale(Math.cos(k.phase), Math.sin(k.phase));
    const s = splitKron(all);
    return mergePhase([...synth1(s.lo, qs[0]), ...synth1(s.hi, qs[1])]);
  }
  // Decompose the template too; equal Weyl points mean the two differ only by one-qubit gates.
  const v = kak(templateMatrix(t.ops));
  // Within rounding of the edge of the x = pi/4 face the two can land on opposite, equivalent sides of it.
  if (Math.abs(Math.PI / 2 - v.x - k.x) + Math.abs(v.z + k.z) < Math.abs(v.x - k.x) + Math.abs(v.z - k.z)) mirror(v);
  const l0 = k.a0.mul(v.a0.dagger());
  const l1 = k.a1.mul(v.a1.dagger());
  const r0 = v.b0.dagger().mul(k.b0);
  const r1 = v.b1.dagger().mul(k.b1);
  return mergePhase([
    ...synth1(r0, qs[0]), ...synth1(r1, qs[1]), ...t.ops.map(map), ...synth1(l0, qs[0]), ...synth1(l1, qs[1]), phase(k.phase - v.phase),
  ]);
}

function templateMatrix(ops: GateOp[]): Mat {
  let m = Mat.id(4);
  for (const g of ops) {
    let e: Mat;
    if (g.controls.length) {
      e = new Mat(4, 4);
      for (let c = 0; c < 4; c++) e.set((c >> g.controls[0]) & 1 ? c ^ (1 << g.targets[0]) : c, c, 1);
    } else {
      const a = g.params[0] / 2;
      const c = Math.cos(a);
      const s = Math.sin(a);
      const one = g.name === 'rx' ? Mat.of([[c, [0, -s]], [[0, -s], c]]) : g.name === 'ry' ? Mat.of([[c, -s], [s, c]]) : Mat.diag([[c, -s], [c, s]]);
      e = g.targets[0] === 0 ? Mat.id(2).kron(one) : one.kron(Mat.id(2));
    }
    m = e.mul(m);
  }
  return m;
}

/** Gather global phases into at most one gate. */
export function mergePhase(ops: GateOp[]): GateOp[] {
  let a = 0;
  const out: GateOp[] = [];
  for (const g of ops) {
    if (g.name === 'gphase' && g.controls.length === 0) a += g.params[0];
    else out.push(g);
  }
  if (Math.abs(wrap(a)) > 1e-12) out.push(phase(wrap(a)));
  return out;
}
