import { evalExpr, opMatrix, type Circuit, type GateOp, type Op } from '../core/circuit.ts';
import { Mat } from '../core/matrix.ts';
import { channelsAfter, RESET_KRAUS, validateNoise, type NoiseModel } from './noise.ts';
import { bitString } from './runner.ts';
import { StateVector } from './statevector.ts';

/** Density matrix stored as a state of 2n qubits: low n bits index the ket, high n bits the bra. */
export class DensityMatrix {
  readonly n: number;
  private v: StateVector;
  constructor(n: number) {
    if (n > 11) throw new Error(`density matrices are limited to 11 qubits, got ${n}`);
    this.n = n;
    this.v = new StateVector(2 * n);
  }
  clone(): DensityMatrix {
    const d = new DensityMatrix(this.n);
    d.v = this.v.clone();
    return d;
  }
  gate(g: GateOp): void {
    if (g.name === 'gphase' && g.controls.length === 0) return;
    this.v.apply(g);
    const shift = (q: number): number => q + this.n;
    if (g.name === 'gphase') this.v.apply({ ...g, params: [-g.params[0]], controls: g.controls.map(shift) });
    else
      this.v.apply({ kind: 'gate', name: 'unitary', params: [], targets: g.targets.map(shift), controls: g.controls.map(shift), matrix: opMatrix(g).conj() });
  }
  channel(kraus: readonly Mat[], qs: readonly number[]): void {
    const d = kraus[0].rows;
    let sup = new Mat(d * d, d * d);
    for (const k of kraus) sup = sup.add(k.conj().kron(k));
    this.v.applyK(sup, [...qs, ...qs.map((q) => q + this.n)]);
  }
  trace(): number {
    let s = 0;
    const N = 2 ** this.n;
    for (let i = 0; i < N; i++) s += this.v.re[i * N + i];
    return s;
  }
  probabilities(): Float64Array {
    const N = 2 ** this.n;
    return Float64Array.from({ length: N }, (_, i) => this.v.re[i * N + i]);
  }
  /** rho as a matrix with rows as kets. */
  matrix(): Mat {
    const N = 2 ** this.n;
    const m = new Mat(N, N);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) m.set(r, c, this.v.re[c * N + r], this.v.im[c * N + r]);
    return m;
  }
  purity(): number {
    let s = 0;
    for (let i = 0; i < this.v.re.length; i++) s += this.v.re[i] ** 2 + this.v.im[i] ** 2;
    return s;
  }
  project(q: number, value: number): void {
    const a = 1 << q;
    const b = 1 << (q + this.n);
    for (let i = 0; i < this.v.re.length; i++)
      if ((i & a ? 1 : 0) !== value || (i & b ? 1 : 0) !== value) this.v.re[i] = this.v.im[i] = 0;
  }
  addScaled(other: DensityMatrix): void {
    for (let i = 0; i < this.v.re.length; i++) {
      this.v.re[i] += other.v.re[i];
      this.v.im[i] += other.v.im[i];
    }
  }
}

interface Branch {
  rho: DensityMatrix;
  bits: Uint8Array;
  vars: Float64Array;
}

/** Exact outcome distribution with noise: every measurement splits the run into weighted branches,
 *  and branches with the same classical memory are added back together. */
export function runDensity(c: Circuit, noise: NoiseModel = {}): { probs: Record<string, number>; rho: DensityMatrix; branches: number } {
  validateNoise(noise);
  let peak = 1;
  const merge = (bs: Branch[]): Branch[] => {
    const by = new Map<string, Branch>();
    for (const b of bs) {
      if (b.rho.trace() < 1e-13) continue;
      const k = b.bits.join('') + '|' + b.vars.join(',');
      const old = by.get(k);
      if (old) old.rho.addScaled(b.rho);
      else by.set(k, b);
    }
    const out = [...by.values()];
    peak = Math.max(peak, out.length);
    if (out.length > 4096) throw new Error('more than 4096 measurement branches; use trajectories');
    return out;
  };
  const exec = (ops: readonly Op[], start: Branch[]): Branch[] => {
    let bs = start;
    for (const o of ops) {
      switch (o.kind) {
        case 'gate':
          for (const b of bs) {
            b.rho.gate(o);
            for (const ch of channelsAfter(o, noise)) b.rho.channel(ch.kraus, ch.qubits);
          }
          break;
        case 'reset':
          for (const b of bs) b.rho.channel(RESET_KRAUS, [o.qubit]);
          break;
        case 'measure': {
          const next: Branch[] = [];
          for (const b of bs)
            for (const v of [0, 1]) {
              const rho = b.rho.clone();
              rho.project(o.qubit, v);
              const reports = noise.readout ? [v, 1 - v] : [v];
              for (const r of reports) {
                const bits = b.bits.slice();
                bits[o.bit] = r;
                const weighted = rho.clone();
                if (noise.readout) scaleRho(weighted, r === v ? 1 - noise.readout : noise.readout);
                next.push({ rho: weighted, bits, vars: b.vars });
              }
            }
          bs = merge(next);
          break;
        }
        case 'barrier': break;
        case 'if': {
          const yes: Branch[] = [];
          const no: Branch[] = [];
          for (const b of bs) (evalExpr(o.cond, b.bits, b.vars) ? yes : no).push(b);
          bs = merge([...exec(o.then, yes), ...exec(o.else, no)]);
          break;
        }
        case 'while': {
          let active = bs;
          const finished: Branch[] = [];
          for (let k = 0; active.length; k++) {
            const still: Branch[] = [];
            for (const b of active) (evalExpr(o.cond, b.bits, b.vars) ? still : finished).push(b);
            if (!still.length) break;
            if (k > 2000) throw new Error('while loop did not terminate in 2000 branch steps');
            active = merge(exec(o.body, still));
          }
          bs = merge(finished);
          break;
        }
        case 'setbit':
          for (const b of bs) {
            let v = evalExpr(o.value, b.bits, b.vars);
            b.bits = b.bits.slice();
            for (let i = 0; i < o.width; i++) {
              b.bits[o.start + i] = ((v % 2) + 2) % 2;
              v = Math.floor(v / 2);
            }
          }
          bs = merge(bs);
          break;
        case 'setvar':
          for (const b of bs) {
            b.vars = b.vars.slice();
            b.vars[o.i] = evalExpr(o.value, b.bits, b.vars);
          }
          bs = merge(bs);
          break;
      }
    }
    return bs;
  };
  const end = exec(c.ops, [{ rho: new DensityMatrix(c.numQubits), bits: new Uint8Array(c.numBits), vars: new Float64Array(c.vars.length) }]);
  const probs: Record<string, number> = {};
  const total = end[0].rho.clone();
  end.forEach((b, i) => {
    const k = bitString(b.bits);
    probs[k] = (probs[k] ?? 0) + b.rho.trace();
    if (i > 0) total.addScaled(b.rho);
  });
  return { probs, rho: total, branches: peak };
}

function scaleRho(r: DensityMatrix, f: number): void {
  r.channel([Mat.id(2).scale(Math.sqrt(f))], [0]);
}
