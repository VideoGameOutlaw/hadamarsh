import { isCliffordPhase, isPauli, isProperClifford, type EdgeKind, type ZxGraph } from './graph.ts';

export type Rule = 'fusion' | 'identity' | 'local-complementation' | 'pivot' | 'gadget-pivot' | 'gadget-fusion' | 'boundary-pivot';
export interface Step {
  rule: Rule;
  vertices: number[];
  note: string;
}

/** Edges that join two spiders into one when simple. */
function fuse(g: ZxGraph, a: number, b: number): void {
  g.removeEdge(a, b);
  g.addPhase(a, g.phase(b));
  const es = [...g.adj.get(b)!];
  g.remove(b);
  for (const [n, k] of es) g.addEdge(a, n, k);
}

function toggle(g: ZxGraph, a: number, b: number): void {
  if (g.edge(a, b) === 2) g.removeEdge(a, b);
  else g.addEdge(a, b, 2);
}

const allHadamard = (g: ZxGraph, v: number): boolean => [...g.adj.get(v)!.values()].every((k) => k === 2);

/** A phase gadget is a leaf spider hanging off a hub by a Hadamard edge. Returns the leaf of a hub. */
export function leafOf(g: ZxGraph, hub: number): number | null {
  for (const n of g.neighbours(hub)) if (g.isZ(n) && g.degree(n) === 1) return n;
  return null;
}

export function localComplement(g: ZxGraph, v: number): void {
  const ns = g.neighbours(v);
  const p = g.phase(v);
  g.remove(v);
  for (const n of ns) g.addPhase(n, -p);
  for (let i = 0; i < ns.length; i++) for (let j = i + 1; j < ns.length; j++) toggle(g, ns[i], ns[j]);
}

/** Pivot along the Hadamard edge u - v, both with Pauli phases. */
export function pivot(g: ZxGraph, u: number, v: number): void {
  const nu = new Set(g.neighbours(u));
  const nv = new Set(g.neighbours(v));
  nu.delete(v);
  nv.delete(u);
  const both = [...nu].filter((x) => nv.has(x));
  const onlyU = [...nu].filter((x) => !nv.has(x));
  const onlyV = [...nv].filter((x) => !nu.has(x));
  const pu = g.phase(u);
  const pv = g.phase(v);
  g.remove(u);
  g.remove(v);
  for (const x of onlyU) g.addPhase(x, pv);
  for (const x of onlyV) g.addPhase(x, pu);
  for (const x of both) g.addPhase(x, pu + pv + 1);
  for (const a of onlyU) for (const b of onlyV) toggle(g, a, b);
  for (const a of onlyU) for (const b of both) toggle(g, a, b);
  for (const a of onlyV) for (const b of both) toggle(g, a, b);
}

/** Move the phase of v onto a new gadget: v becomes a phaseless spider with a hub and a leaf attached. */
function makeGadget(g: ZxGraph, v: number): number {
  const src = g.v.get(v)!;
  const hub = g.addVertex('Z', 0, src.q - 0.4, src.x + 0.2);
  const leaf = g.addVertex('Z', src.phase, src.q - 0.7, src.x + 0.35);
  src.phase = 0;
  g.setEdge(v, hub, 2);
  g.setEdge(hub, leaf, 2);
  return hub;
}

/** Put a phaseless spider between v and the boundary b so that v becomes interior. */
export function detach(g: ZxGraph, v: number, b: number): number {
  const k = g.edge(v, b)!;
  const s = g.v.get(v)!;
  const t = g.v.get(b)!;
  g.removeEdge(v, b);
  const w = g.addVertex('Z', 0, t.q, (s.x + t.x) / 2);
  g.setEdge(v, w, 2);
  g.setEdge(w, b, k === 1 ? 2 : 1);
  return w;
}

function tryFusion(g: ZxGraph): Step | null {
  for (const [a, m] of g.adj) {
    if (!g.isZ(a)) continue;
    for (const [b, k] of m)
      if (k === 1 && g.isZ(b)) {
        fuse(g, a, b);
        return { rule: 'fusion', vertices: [a, b], note: 'two spiders joined by a plain wire merge and add their phases' };
      }
  }
  return null;
}
function tryIdentity(g: ZxGraph): Step | null {
  for (const [v, m] of g.adj) {
    if (!g.isZ(v) || m.size !== 2 || g.phase(v) !== 0) continue;
    const [[a, ka], [b, kb]] = [...m];
    // Do not join a boundary to a spider it already touches.
    if ((!g.isZ(a) || !g.isZ(b)) && g.edge(a, b) !== undefined) continue;
    g.remove(v);
    g.addEdge(a, b, (ka === kb ? 1 : 2) as EdgeKind);
    return { rule: 'identity', vertices: [v], note: 'a phaseless spider with two legs is just a wire' };
  }
  return null;
}
function tryLocal(g: ZxGraph): Step | null {
  for (const v of g.adj.keys()) {
    if (!g.interior(v) || !isProperClifford(g.phase(v)) || !allHadamard(g, v) || g.degree(v) < 2) continue;
    localComplement(g, v);
    return { rule: 'local-complementation', vertices: [v], note: 'a spider of phase +-pi/2 is removed and the graph on its neighbours is complemented' };
  }
  return null;
}
function tryPivot(g: ZxGraph): Step | null {
  for (const [u, m] of g.adj) {
    if (!g.interior(u) || !isPauli(g.phase(u)) || !allHadamard(g, u) || g.degree(u) < 2 || leafOf(g, u) !== null) continue;
    for (const v of m.keys()) {
      if (!g.interior(v) || !isPauli(g.phase(v)) || !allHadamard(g, v) || g.degree(v) < 2 || leafOf(g, v) !== null) continue;
      pivot(g, u, v);
      return { rule: 'pivot', vertices: [u, v], note: 'two connected spiders of phase 0 or pi are removed by pivoting along their edge' };
    }
  }
  return null;
}
/** Remove an interior Pauli spider next to a non-Clifford one by turning the latter's phase into a gadget. */
function tryGadgetPivot(g: ZxGraph): Step | null {
  for (const [u, m] of g.adj) {
    if (!g.interior(u) || !isPauli(g.phase(u)) || !allHadamard(g, u) || g.degree(u) < 2 || leafOf(g, u) !== null) continue;
    for (const v of m.keys()) {
      if (!g.interior(v) || !allHadamard(g, v) || isCliffordPhase(g.phase(v)) || g.degree(v) < 2 || leafOf(g, v) !== null) continue;
      makeGadget(g, v);
      pivot(g, u, v);
      return { rule: 'gadget-pivot', vertices: [u, v], note: 'a non-Clifford phase is pulled out into a gadget so its spider can be pivoted away' };
    }
  }
  return null;
}
/** Interior Pauli spider whose neighbours all touch the boundary. */
function tryBoundaryPivot(g: ZxGraph): Step | null {
  for (const [u, m] of g.adj) {
    if (!g.interior(u) || !isPauli(g.phase(u)) || !allHadamard(g, u) || g.degree(u) < 2 || leafOf(g, u) !== null) continue;
    for (const v of m.keys()) {
      if (!g.isZ(v) || g.interior(v) || leafOf(g, v) !== null) continue;
      const bs = g.neighbours(v).filter((n) => !g.isZ(n));
      if (g.neighbours(v).some((n) => g.isZ(n) && g.edge(v, n) !== 2)) continue;
      for (const b of bs) detach(g, v, b);
      if (!isPauli(g.phase(v))) makeGadget(g, v);
      pivot(g, u, v);
      return { rule: 'boundary-pivot', vertices: [u, v], note: 'a spider on the boundary is unfused so the Pauli spider next to it can be pivoted away' };
    }
  }
  return null;
}
/** Gadgets on the same set of spiders add up; a gadget on one spider is an ordinary phase. */
function tryGadgetFusion(g: ZxGraph): Step | null {
  const seen = new Map<string, number>();
  for (const hub of [...g.adj.keys()]) {
    if (!g.isZ(hub) || !g.interior(hub) || !isPauli(g.phase(hub)) || g.degree(hub) < 2) continue;
    const leaf = leafOf(g, hub);
    if (leaf === null || g.edge(hub, leaf) !== 2) continue;
    if (g.phase(hub) === 1) {
      // A pi on the hub negates the gadget phase.
      const l = g.v.get(leaf)!;
      l.phase = l.phase === 0 ? 0 : 2 - l.phase;
      g.v.get(hub)!.phase = 0;
    }
    const legs = g.neighbours(hub).filter((n) => n !== leaf).sort((a, b) => a - b);
    if (!legs.every((n) => g.edge(hub, n) === 2) || legs.length === 0) continue;
    if (g.phase(leaf) === 0) {
      g.remove(leaf);
      g.remove(hub);
      return { rule: 'gadget-fusion', vertices: [hub, leaf, ...legs], note: 'a gadget of phase zero disappears' };
    }
    if (legs.length === 1) {
      g.addPhase(legs[0], g.phase(leaf));
      g.remove(leaf);
      g.remove(hub);
      return { rule: 'gadget-fusion', vertices: [hub, leaf, legs[0]], note: 'a gadget with one leg is a phase on that spider' };
    }
    const key = legs.join(',');
    const other = seen.get(key);
    if (other !== undefined && legs.every((n) => n !== other)) {
      const ol = leafOf(g, other)!;
      g.addPhase(ol, g.phase(leaf));
      g.remove(leaf);
      g.remove(hub);
      return { rule: 'gadget-fusion', vertices: [hub, leaf, other, ol], note: 'two gadgets on the same spiders add their phases' };
    }
    seen.set(key, hub);
  }
  return null;
}

/** Apply the first rule that matches. `level` 'clifford' stops before gadgets. */
export function simplifyStep(g: ZxGraph, level: 'clifford' | 'full' = 'full'): Step | null {
  return (
    tryFusion(g) ?? tryIdentity(g) ?? tryLocal(g) ?? tryPivot(g) ??
    (level === 'full' ? (tryGadgetFusion(g) ?? tryGadgetPivot(g)) : null)
  );
}

export function simplify(g: ZxGraph, level: 'clifford' | 'full' = 'full'): Partial<Record<Rule, number>> {
  const log: Partial<Record<Rule, number>> = {};
  const limit = 200 + 40 * (g.v.size + g.edgeCount());
  for (let k = 0; k < limit; k++) {
    const s = simplifyStep(g, level) ?? (level === 'full' ? tryBoundaryPivot(g) : null);
    if (!s) return log;
    log[s.rule] = (log[s.rule] ?? 0) + 1;
  }
  return log;
}

/** True if the diagram is bare wires joining input k to output k. */
export function isIdentityDiagram(g: ZxGraph): boolean {
  if (g.spiderCount() > 0) return false;
  return g.inputs.every((b, q) => g.edge(b, g.outputs[q]) === 1);
}
