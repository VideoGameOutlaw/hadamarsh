import type { Circuit, GateOp } from '../core/circuit.ts';
import type { Prim } from '../core/clifford.ts';
import { Tableau } from '../sim/tableau.ts';
import { cx, gate } from './onequbit.ts';

/** Synthesise a circuit for a tableau by reducing it to the identity, one qubit at a time.
 *  Row i is the image of X_i and row n+i the image of Z_i. Result uses h, s, sdg, x, z, cx. */
export function synthClifford(source: Tableau): GateOp[] {
  const t = source.clone();
  const n = t.n;
  const rec: Prim[] = [];
  const go = (p: Prim): void => {
    t.prim(p);
    rec.push(p);
  };
  // Turn row `row` into X on the pivot, touching only qubits >= lo.
  const toX = (row: number, lo: number, pivot: number): void => {
    for (let q = lo; q < n; q++) {
      if (t.xbit(row, q)) {
        if (t.zbit(row, q)) go(['s', q]);
      } else if (t.zbit(row, q)) go(['h', q]);
    }
    if (!t.xbit(row, pivot)) {
      let other = lo;
      while (!t.xbit(row, other)) other++;
      go(['cx', other, pivot]);
    }
    for (let q = lo; q < n; q++) if (q !== pivot && t.xbit(row, q)) go(['cx', pivot, q]);
  };
  const isOnly = (row: number, q: number, x: number, z: number): boolean => {
    for (let k = 0; k < n; k++) if (t.xbit(row, k) !== (k === q ? x : 0) || t.zbit(row, k) !== (k === q ? z : 0)) return false;
    return true;
  };
  for (let i = 0; i < n; i++) {
    if (!isOnly(i, i, 1, 0)) toX(i, i, i);
    if (!isOnly(n + i, i, 0, 1)) {
      go(['h', i]);
      toX(n + i, i, i);
      go(['h', i]);
    }
    if (t.r[i]) go(['z', i]);
    if (t.r[n + i]) go(['x', i]);
  }
  if (!t.isIdentity()) throw new Error('tableau is not symplectic');
  return rec.reverse().map((p): GateOp => (p[0] === 'cx' || p[0] === 'cz' ? cx(p[1], p[2]) : p[0] === 's' ? gate('sdg', [p[1]]) : gate(p[0], [p[1]])));
}

export function tableauOf(gates: readonly GateOp[], n: number): Tableau {
  const t = new Tableau(n);
  for (const g of gates) t.apply(g);
  return t;
}

/** Resynthesise a Clifford circuit; keeps the original when the result has more two-qubit gates. */
export function resynthClifford(c: Circuit): Circuit {
  const out = c.like(synthClifford(tableauOf(c.gates(), c.numQubits)));
  return out.twoQubitCount() < c.twoQubitCount() ? out : c;
}
