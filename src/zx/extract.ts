import { Circuit, type GateOp } from '../core/circuit.ts';
import { cx, gate, phaseGate } from '../compile/onequbit.ts';
import type { EdgeKind, ZxGraph } from './graph.ts';
import { detach, leafOf, pivot } from './simplify.ts';

/** Circuit extraction from a simplified diagram (Backens et al. 2021): walk from the outputs, peel off phases,
 *  CZs and Hadamards, and use CNOTs (row operations over GF(2)) to free one spider at a time. */
export function extractCircuit(source: ZxGraph): Circuit {
  const g = source.clone();
  const n = g.outputs.length;
  const rev: GateOp[] = []; // collected from the output side
  const inputs = new Set(g.inputs);
  const outputs = new Set(g.outputs);
  const front: number[] = []; // spider (or input) at the end of each wire

  /** Make sure output q is attached to a Z spider (or directly to an input) by a plain edge. */
  const attach = (q: number): void => {
    const o = g.outputs[q];
    const v = g.neighbours(o)[0];
    if (g.edge(o, v) === 2) {
      rev.push(gate('h', [q]));
      g.setEdge(o, v, 1);
    }
    front[q] = v;
  };
  // Every boundary spider should touch exactly one output.
  for (let q = 0; q < n; q++) {
    const o = g.outputs[q];
    const v = g.neighbours(o)[0];
    if (!g.isZ(v)) continue;
    if (g.neighbours(v).some((w) => outputs.has(w) && w !== o)) detach(g, v, o);
  }
  for (let q = 0; q < n; q++) attach(q);

  for (let guard = 0; guard < 20 * (g.v.size + 10); guard++) {
    // Peel phases and CZs off the frontier.
    const wireOf = new Map<number, number>();
    front.forEach((v, q) => g.isZ(v) && wireOf.set(v, q));
    for (const [v, q] of wireOf) {
      if (g.phase(v) !== 0) {
        rev.push(...phaseGate(g.phase(v) * Math.PI, q));
        g.v.get(v)!.phase = 0;
      }
      for (const w of g.neighbours(v)) {
        const r = wireOf.get(w);
        if (r === undefined || r < q) continue;
        rev.push(gate('z', [r], [], [q]));
        g.removeEdge(v, w);
      }
    }
    // Wires whose frontier spider leads only to an input are finished; others must not touch inputs directly.
    let open = 0;
    for (const [v, q] of wireOf) {
      const ns = g.neighbours(v).filter((w) => !outputs.has(w));
      if (ns.length === 1 && inputs.has(ns[0])) {
        const k = g.edge(v, ns[0])!;
        g.remove(v);
        g.setEdge(ns[0], g.outputs[q], 1);
        if (k === 2) rev.push(gate('h', [q]));
        front[q] = ns[0];
        wireOf.delete(v);
        continue;
      }
      open++;
      for (const w of ns) if (inputs.has(w)) padInput(g, v, w);
    }
    if (open === 0) break;
    const rows = [...wireOf.keys()];
    const cols = [...new Set(rows.flatMap((v) => g.neighbours(v).filter((w) => !outputs.has(w))))];
    const colOf = new Map(cols.map((c, i) => [c, i]));
    // A spider joined to exactly one frontier spider with no row work left is found by elimination.
    const M = rows.map((v) => {
      const r = new Uint8Array(cols.length);
      for (const w of g.neighbours(v)) if (colOf.has(w)) r[colOf.get(w)!] = 1;
      return r;
    });
    // Work on a copy that remembers which rows were added, so only the rows that end up with a single 1 cost CNOTs.
    const rows2 = M.map((r, i) => ({ r: r.slice(), comb: new Set([i]) }));
    let rank = 0;
    for (let c = 0; c < cols.length && rank < rows2.length; c++) {
      const p = rows2.findIndex((x, i) => i >= rank && x.r[c]);
      if (p < 0) continue;
      [rows2[p], rows2[rank]] = [rows2[rank], rows2[p]];
      for (let i = 0; i < rows2.length; i++) {
        if (i === rank || !rows2[i].r[c]) continue;
        for (let k = 0; k < cols.length; k++) rows2[i].r[k] ^= rows2[rank].r[k];
        for (const t of rows2[rank].comb) if (!rows2[i].comb.delete(t)) rows2[i].comb.add(t);
      }
      rank++;
    }
    const singles = rows2.filter((x) => x.r.reduce((a, b) => a + b, 0) === 1).sort((a, b) => a.comb.size - b.comb.size);
    if (singles.length) {
      const s = singles[0];
      // Pick the row to keep: one whose own spider is in the combination.
      const comb = [...s.comb];
      const keep = comb[0];
      const vt = rows[keep];
      for (const o of comb.slice(1)) {
        const vs = rows[o];
        // Row keep += row o is a CNOT.
        rev.push(cx(wireOf.get(vt)!, wireOf.get(vs)!));
        for (const w of g.neighbours(vs)) if (colOf.has(w)) toggleH(g, vt, w);
      }
      const q = wireOf.get(vt)!;
      const w = g.neighbours(vt).find((x) => !outputs.has(x))!;
      g.remove(vt);
      rev.push(gate('h', [q]));
      const o = g.outputs[q];
      if (g.neighbours(w).some((x) => outputs.has(x))) throw new Error('extraction met a spider on two wires');
      g.setEdge(w, o, 1);
      front[q] = w;
      continue;
    }
    // Blocked by a phase gadget: pivot its hub with a frontier spider.
    let moved = false;
    for (const hub of cols) {
      const leaf = g.isZ(hub) ? leafOf(g, hub) : null;
      if (leaf === null || !g.interior(hub)) continue;
      const v = g.neighbours(hub).find((x) => wireOf.has(x));
      if (v === undefined) continue;
      const q = wireOf.get(v)!;
      if (g.phase(hub) !== 0 && g.phase(hub) !== 1) continue;
      detach(g, v, g.outputs[q]);
      pivot(g, hub, v);
      attach(q);
      moved = true;
      break;
    }
    if (!moved) throw new Error('extraction is stuck: the diagram has no flow');
  }

  // Only a permutation of wires (with possible Hadamards) is left.
  const perm: number[] = [];
  for (let q = 0; q < n; q++) {
    const o = g.outputs[q];
    const i = g.neighbours(o)[0];
    if (!inputs.has(i)) throw new Error('extraction did not reach the inputs');
    if (g.edge(o, i) === 2) rev.push(gate('h', [q]));
    perm.push(g.inputs.indexOf(i));
  }
  // Output q comes from input perm[q]; undo with swaps on the output side.
  const p = perm.slice();
  for (let q = 0; q < n; q++)
    while (p[q] !== q) {
      const t = p[q];
      rev.push(gate('swap', [q, t]));
      [p[q], p[t]] = [p[t], p[q]];
    }
  return new Circuit(n, 0, rev.reverse());
}

function toggleH(g: ZxGraph, a: number, b: number): void {
  if (g.edge(a, b) !== undefined) g.removeEdge(a, b);
  else g.setEdge(a, b, 2);
}

/** Put two spiders on the wire from v to input b so that v sees a spider through a Hadamard edge. */
function padInput(g: ZxGraph, v: number, b: number): void {
  const k = g.edge(v, b)!;
  const t = g.v.get(b)!;
  g.removeEdge(v, b);
  const w = g.addVertex('Z', 0, t.q, t.x + 0.5);
  g.setEdge(v, w, 2);
  g.setEdge(w, b, (k === 1 ? 2 : 1) as EdgeKind);
}
