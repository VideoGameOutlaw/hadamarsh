import type { Circuit, GateOp } from '../core/circuit.ts';
import { lowerGate } from '../compile/lower.ts';
import { zyz } from '../compile/onequbit.ts';
import { opMatrix } from '../core/circuit.ts';

export type EdgeKind = 1 | 2; // 1 simple, 2 Hadamard
export interface Vertex {
  kind: 'B' | 'Z';
  /** Phase in units of pi, in [0, 2). */
  phase: number;
  /** Layout hints for drawing. */
  q: number;
  x: number;
}

export function normPhase(p: number): number {
  let r = p % 2;
  if (r < 0) r += 2;
  const k = Math.round(r * 4) / 4;
  if (Math.abs(r - k) < 1e-10) r = k;
  return r >= 2 ? 0 : r;
}
export const isPauli = (p: number): boolean => p === 0 || p === 1;
export const isProperClifford = (p: number): boolean => p === 0.5 || p === 1.5;
export const isCliffordPhase = (p: number): boolean => isPauli(p) || isProperClifford(p);

/** Graph-like ZX diagram: Z spiders joined by at most one edge, scalars ignored. X spiders are written as Z
 *  spiders with Hadamard edges. */
export class ZxGraph {
  readonly v = new Map<number, Vertex>();
  readonly adj = new Map<number, Map<number, EdgeKind>>();
  inputs: number[] = [];
  outputs: number[] = [];
  private next = 0;
  clone(): ZxGraph {
    const g = new ZxGraph();
    for (const [k, v] of this.v) g.v.set(k, { ...v });
    for (const [k, m] of this.adj) g.adj.set(k, new Map(m));
    g.inputs = [...this.inputs];
    g.outputs = [...this.outputs];
    g.next = this.next;
    return g;
  }
  addVertex(kind: 'B' | 'Z', phase = 0, q = 0, x = 0): number {
    const id = this.next++;
    this.v.set(id, { kind, phase: normPhase(phase), q, x });
    this.adj.set(id, new Map());
    return id;
  }
  remove(id: number): void {
    for (const n of this.adj.get(id)!.keys()) this.adj.get(n)!.delete(id);
    this.adj.delete(id);
    this.v.delete(id);
  }
  neighbours(id: number): number[] { return [...this.adj.get(id)!.keys()]; }
  degree(id: number): number { return this.adj.get(id)!.size; }
  edge(a: number, b: number): EdgeKind | undefined { return this.adj.get(a)!.get(b); }
  setEdge(a: number, b: number, k: EdgeKind): void {
    this.adj.get(a)!.set(b, k);
    this.adj.get(b)!.set(a, k);
  }
  removeEdge(a: number, b: number): void {
    this.adj.get(a)!.delete(b);
    this.adj.get(b)!.delete(a);
  }
  addPhase(id: number, p: number): void {
    const v = this.v.get(id)!;
    v.phase = normPhase(v.phase + p);
  }
  phase(id: number): number { return this.v.get(id)!.phase; }
  isZ(id: number): boolean { return this.v.get(id)?.kind === 'Z'; }
  /** Add an edge between Z spiders, resolving loops and parallel edges:
   *  a Hadamard loop adds pi, two Hadamard edges cancel, simple + Hadamard leaves simple and adds pi. */
  addEdge(a: number, b: number, k: EdgeKind): void {
    if (a === b) {
      if (k === 2) this.addPhase(a, 1);
      return;
    }
    const old = this.edge(a, b);
    if (old === undefined) return this.setEdge(a, b, k);
    if (!this.isZ(a) || !this.isZ(b)) throw new Error('parallel edge at a boundary');
    if (old === 2 && k === 2) this.removeEdge(a, b);
    else if (old !== k) {
      this.setEdge(a, b, 1);
      this.addPhase(a, 1);
    }
  }
  interior(id: number): boolean {
    return this.isZ(id) && this.neighbours(id).every((n) => this.isZ(n));
  }
  spiderCount(): number {
    let n = 0;
    for (const v of this.v.values()) if (v.kind === 'Z') n++;
    return n;
  }
  edgeCount(): number {
    let n = 0;
    for (const m of this.adj.values()) n += m.size;
    return n / 2;
  }
  /** Spiders whose phase is not a multiple of pi/2. */
  tCount(): number {
    let n = 0;
    for (const v of this.v.values()) if (v.kind === 'Z' && !isCliffordPhase(v.phase)) n++;
    return n;
  }
}

/** Build a graph-like diagram from a circuit of gates. */
export function circuitToZx(c: Circuit): ZxGraph {
  if (!c.isUnitary()) throw new Error('a ZX diagram needs a circuit of gates');
  const g = new ZxGraph();
  const n = c.numQubits;
  const last: number[] = [];
  const kind: EdgeKind[] = [];
  const x: number[] = [];
  for (let q = 0; q < n; q++) {
    const b = g.addVertex('B', 0, q, 0);
    g.inputs.push(b);
    last.push(b);
    kind.push(1);
    x.push(1);
  }
  const flip = (q: number): void => void (kind[q] = kind[q] === 1 ? 2 : 1);
  const spider = (q: number, p: number): number => {
    // Fuse on the fly where the previous spider is joined by a simple edge.
    if (kind[q] === 1 && g.isZ(last[q])) {
      g.addPhase(last[q], p);
      return last[q];
    }
    const s = g.addVertex('Z', p, q, x[q]++);
    g.setEdge(last[q], s, kind[q]);
    last[q] = s;
    kind[q] = 1;
    return s;
  };
  const PI = Math.PI;
  const PH: Record<string, number> = { z: 1, s: 0.5, sdg: 1.5, t: 0.25, tdg: 1.75 };
  const apply = (o: GateOp): void => {
    const [q] = o.targets;
    if (o.name === 'id' || (o.name === 'gphase' && o.controls.length === 0)) return;
    if (o.controls.length === 0 && o.name in PH) return void spider(q, PH[o.name]);
    if (o.controls.length === 0)
      switch (o.name) {
        case 'h': return flip(q);
        case 'x': flip(q); spider(q, 1); return flip(q);
        case 'y': spider(q, 1); flip(q); spider(q, 1); return flip(q);
        case 'rz': case 'p': return void spider(q, o.params[0] / PI);
        case 'rx': flip(q); spider(q, o.params[0] / PI); return flip(q);
        case 'sx': flip(q); spider(q, 0.5); return flip(q);
        case 'sxdg': flip(q); spider(q, 1.5); return flip(q);
        case 'swap': {
          const r = o.targets[1];
          [last[q], last[r]] = [last[r], last[q]];
          [kind[q], kind[r]] = [kind[r], kind[q]];
          return;
        }
        default: break;
      }
    if (o.targets.length === 1 && o.controls.length === 0) {
      // Rz(b) Ry(c) Rz(d) = Rz(b + pi/2) Rx(c) Rz(d - pi/2)
      const { beta, gamma, delta } = zyz(opMatrix(o));
      spider(q, delta / PI - 0.5);
      flip(q);
      spider(q, gamma / PI);
      flip(q);
      spider(q, beta / PI + 0.5);
      return;
    }
    if (o.controls.length === 1 && (o.name === 'x' || o.name === 'z')) {
      const t = o.controls[0];
      if (o.name === 'x') flip(q);
      const a = spider(q, 0);
      const b = spider(t, 0);
      const lane = Math.max(x[q], x[t]);
      x[q] = x[t] = lane;
      g.addEdge(a, b, 2);
      if (o.name === 'x') flip(q);
      return;
    }
    for (const p of lowerGate(o, n)) apply(p);
  };
  for (const o of c.gates()) apply(o);
  const end = Math.max(...x) + 1;
  for (let q = 0; q < n; q++) {
    const b = g.addVertex('B', 0, q, end);
    g.outputs.push(b);
    g.setEdge(last[q], b, kind[q]);
  }
  return g;
}
