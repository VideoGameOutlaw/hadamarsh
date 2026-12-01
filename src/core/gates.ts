import { Mat } from './matrix.ts';

/** Base gates. Controls are never part of a name: a CNOT is `x` with one control. */
export type GateName =
  | 'id' | 'x' | 'y' | 'z' | 'h' | 's' | 'sdg' | 't' | 'tdg' | 'sx' | 'sxdg'
  | 'rx' | 'ry' | 'rz' | 'p' | 'u' | 'swap' | 'iswap' | 'iswapdg' | 'rxx' | 'ryy' | 'rzz' | 'gphase' | 'unitary';

export const GATE_INFO: Record<Exclude<GateName, 'unitary'>, { qubits: number; params: number }> = {
  id: { qubits: 1, params: 0 }, x: { qubits: 1, params: 0 }, y: { qubits: 1, params: 0 }, z: { qubits: 1, params: 0 },
  h: { qubits: 1, params: 0 }, s: { qubits: 1, params: 0 }, sdg: { qubits: 1, params: 0 }, t: { qubits: 1, params: 0 },
  tdg: { qubits: 1, params: 0 }, sx: { qubits: 1, params: 0 }, sxdg: { qubits: 1, params: 0 }, rx: { qubits: 1, params: 1 },
  ry: { qubits: 1, params: 1 }, rz: { qubits: 1, params: 1 }, p: { qubits: 1, params: 1 }, u: { qubits: 1, params: 3 },
  swap: { qubits: 2, params: 0 }, iswap: { qubits: 2, params: 0 }, iswapdg: { qubits: 2, params: 0 },
  rxx: { qubits: 2, params: 1 }, ryy: { qubits: 2, params: 1 }, rzz: { qubits: 2, params: 1 }, gphase: { qubits: 0, params: 1 },
};

const R = Math.SQRT1_2;
const cis = (a: number): [number, number] => [Math.cos(a), Math.sin(a)];

/** Matrix of a base gate. For two-qubit gates the first target is the low bit of the index. */
export function gateMatrix(name: GateName, params: readonly number[]): Mat {
  const a = params[0] ?? 0;
  const c = Math.cos(a / 2);
  const s = Math.sin(a / 2);
  switch (name) {
    case 'id': return Mat.id(2);
    case 'x': return Mat.of([[0, 1], [1, 0]]);
    case 'y': return Mat.of([[0, [0, -1]], [[0, 1], 0]]);
    case 'z': return Mat.of([[1, 0], [0, -1]]);
    case 'h': return Mat.of([[R, R], [R, -R]]);
    case 's': return Mat.of([[1, 0], [0, [0, 1]]]);
    case 'sdg': return Mat.of([[1, 0], [0, [0, -1]]]);
    case 't': return Mat.of([[1, 0], [0, [R, R]]]);
    case 'tdg': return Mat.of([[1, 0], [0, [R, -R]]]);
    case 'sx': return Mat.of([[[0.5, 0.5], [0.5, -0.5]], [[0.5, -0.5], [0.5, 0.5]]]);
    case 'sxdg': return Mat.of([[[0.5, -0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, -0.5]]]);
    case 'rx': return Mat.of([[c, [0, -s]], [[0, -s], c]]);
    case 'ry': return Mat.of([[c, -s], [s, c]]);
    case 'rz': return Mat.of([[[c, -s], 0], [0, [c, s]]]);
    case 'p': return Mat.of([[1, 0], [0, cis(a)]]);
    case 'u': {
      const [, phi = 0, lam = 0] = params;
      const el = cis(lam);
      const ep = cis(phi);
      const epl = cis(phi + lam);
      return Mat.of([[c, [-s * el[0], -s * el[1]]], [[s * ep[0], s * ep[1]], [c * epl[0], c * epl[1]]]]);
    }
    case 'swap': return Mat.of([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]);
    case 'iswap': return Mat.of([[1, 0, 0, 0], [0, 0, [0, 1], 0], [0, [0, 1], 0, 0], [0, 0, 0, 1]]);
    case 'iswapdg': return Mat.of([[1, 0, 0, 0], [0, 0, [0, -1], 0], [0, [0, -1], 0, 0], [0, 0, 0, 1]]);
    case 'rxx': return Mat.of([[c, 0, 0, [0, -s]], [0, c, [0, -s], 0], [0, [0, -s], c, 0], [[0, -s], 0, 0, c]]);
    case 'ryy': return Mat.of([[c, 0, 0, [0, s]], [0, c, [0, -s], 0], [0, [0, -s], c, 0], [[0, s], 0, 0, c]]);
    case 'rzz': return Mat.diag([[c, -s], [c, s], [c, s], [c, -s]]);
    case 'gphase': return Mat.of([[cis(a)]]);
    case 'unitary': throw new Error('a unitary gate carries its own matrix');
  }
}

const INVERSE: Partial<Record<GateName, GateName>> = {
  s: 'sdg', sdg: 's', t: 'tdg', tdg: 't', sx: 'sxdg', sxdg: 'sx', iswap: 'iswapdg', iswapdg: 'iswap',
};

export function inverseGate(name: GateName, params: readonly number[]): { name: GateName; params: number[] } {
  if (name === 'u') return { name, params: [-params[0], -params[2], -params[1]] };
  return { name: INVERSE[name] ?? name, params: params.map((p) => -p) };
}
