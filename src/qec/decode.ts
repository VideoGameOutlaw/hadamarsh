import { minWeightPerfectMatching } from './blossom.ts';
import type { Dem } from './dem.ts';

/** Weighted decoding graph. Node `boundary` stands for the open boundary. */
export interface GraphEdge { a: number; b: number; w: number; obs: number }
export interface DecodingGraph {
  nodes: number;
  boundary: number;
  edges: GraphEdge[];
  adj: number[][];
}

const SCALE = 1024;

/** Turn a graph-like error model (one or two detectors per mechanism) into integer-weighted edges. */
export function decodingGraph(d: Dem): DecodingGraph {
  const best = new Map<string, { p: number; obs: number; a: number; b: number }>();
  for (const e of d.errors) {
    if (e.detectors.length > 2) throw new Error(`mechanism on ${e.detectors.length} detectors is not graph-like`);
    if (e.detectors.length === 0 || e.p <= 0) continue;
    const a = e.detectors[0];
    const b = e.detectors[1] ?? d.detectors;
    const obs = e.observables.reduce((m, o) => m | (1 << o), 0);
    const key = `${a},${b}`;
    const old = best.get(key);
    // Parallel edges with different observables: keep the likelier one.
    if (!old || e.p > old.p) best.set(key, { p: e.p, obs, a, b });
  }
  const edges: GraphEdge[] = [];
  for (const e of best.values()) edges.push({ a: e.a, b: e.b, obs: e.obs, w: Math.max(1, Math.round(SCALE * Math.log((1 - e.p) / e.p))) });
  const adj: number[][] = Array.from({ length: d.detectors + 1 }, () => []);
  edges.forEach((e, i) => {
    adj[e.a].push(i);
    adj[e.b].push(i);
  });
  return { nodes: d.detectors + 1, boundary: d.detectors, edges, adj };
}

export interface Decoded {
  observables: number;
  weight: number;
  /** Edge indices of the correction. */
  edges: number[];
  /** Matched pairs of defects; the boundary appears as its node id. */
  pairs: [number, number][];
}

/** Binary-heap Dijkstra that stops once every target has been settled. The boundary is never passed through. */
function shortest(g: DecodingGraph, src: number, targets: Set<number>, dist: Float64Array, via: Int32Array): void {
  dist.fill(Infinity);
  via.fill(-1);
  dist[src] = 0;
  const heap: [number, number][] = [[0, src]];
  let left = targets.size;
  const push = (x: [number, number]): void => {
    heap.push(x);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (heap[p][0] <= heap[i][0]) break;
      [heap[p], heap[i]] = [heap[i], heap[p]];
      i = p;
    }
  };
  const pop = (): [number, number] => {
    const t = heap[0];
    const l = heap.pop()!;
    if (heap.length) {
      heap[0] = l;
      for (let i = 0; ; ) {
        let c = 2 * i + 1;
        if (c >= heap.length) break;
        if (c + 1 < heap.length && heap[c + 1][0] < heap[c][0]) c++;
        if (heap[i][0] <= heap[c][0]) break;
        [heap[i], heap[c]] = [heap[c], heap[i]];
        i = c;
      }
    }
    return t;
  };
  while (heap.length) {
    const [d, v] = pop();
    if (d > dist[v]) continue;
    if (targets.has(v) && --left === 0) return;
    if (v === g.boundary) continue;
    for (const i of g.adj[v]) {
      const e = g.edges[i];
      const u = e.a === v ? e.b : e.a;
      if (d + e.w < dist[u]) {
        dist[u] = d + e.w;
        via[u] = i;
        push([dist[u], u]);
      }
    }
  }
}

/** Exact minimum-weight perfect matching decoder. */
export class MwpmDecoder {
  readonly g: DecodingGraph;
  constructor(d: Dem) { this.g = decodingGraph(d); }
  decode(syndrome: ArrayLike<number>): Decoded {
    const g = this.g;
    const defects: number[] = [];
    for (let i = 0; i < g.boundary; i++) if (syndrome[i]) defects.push(i);
    const k = defects.length;
    if (k === 0) return { observables: 0, weight: 0, edges: [], pairs: [] };
    const targets = new Set([...defects, g.boundary]);
    const dist: Float64Array[] = [];
    const via: Int32Array[] = [];
    for (const s of defects) {
      const d = new Float64Array(g.nodes);
      const v = new Int32Array(g.nodes);
      shortest(g, s, targets, d, v);
      dist.push(d);
      via.push(v);
    }
    // Pairing two defects may go directly or through the boundary; one extra vertex absorbs odd parity.
    const n = k + (k % 2);
    const direct = (i: number, j: number): number => dist[i][defects[j]];
    const out = (i: number): number => dist[i][g.boundary];
    const w = (i: number, j: number): number => (i >= k ? out(j) : j >= k ? out(i) : Math.min(direct(i, j), out(i) + out(j)));
    const m = minWeightPerfectMatching(n, w);
    const edges: number[] = [];
    const pairs: [number, number][] = [];
    let obs = 0;
    const walk = (i: number, to: number): void => {
      for (let v = to; v !== defects[i]; ) {
        const e = g.edges[via[i][v]];
        edges.push(via[i][v]);
        obs ^= e.obs;
        v = e.a === v ? e.b : e.a;
      }
      pairs.push([defects[i], to]);
    };
    for (let i = 0; i < k; i++) {
      const j = m.mate[i];
      if (j >= k) walk(i, g.boundary);
      else if (j > i) {
        if (direct(i, j) <= out(i) + out(j)) walk(i, defects[j]);
        else {
          walk(i, g.boundary);
          walk(j, g.boundary);
        }
      }
    }
    return { observables: obs, weight: m.weight / SCALE, edges, pairs };
  }
}

/** Union-find decoder (Delfosse and Nickerson 2021) with weighted growth and a peeling step. */
export class UnionFindDecoder {
  readonly g: DecodingGraph;
  private readonly length: Int32Array;
  constructor(d: Dem, levels = 12) {
    this.g = decodingGraph(d);
    // Growth happens in half-edge units; quantise weights so the largest takes `levels` units per side.
    const max = this.g.edges.reduce((m, e) => Math.max(m, e.w), 1);
    this.length = Int32Array.from(this.g.edges, (e) => Math.max(1, Math.round((2 * levels * e.w) / max)));
  }
  decode(syndrome: ArrayLike<number>): Decoded {
    const { g, length } = this;
    const root = Int32Array.from({ length: g.nodes }, (_, i) => i);
    const odd = new Uint8Array(g.nodes);
    const touches = new Uint8Array(g.nodes);
    touches[g.boundary] = 1;
    const members: number[][] = Array.from({ length: g.nodes }, (_, i) => [i]);
    const find = (x: number): number => {
      while (root[x] !== x) x = root[x] = root[root[x]];
      return x;
    };
    for (let i = 0; i < g.boundary; i++) if (syndrome[i]) odd[i] = 1;
    const grown = new Int32Array(g.edges.length);
    let active = new Set<number>();
    for (let i = 0; i < g.boundary; i++) if (odd[i]) active.add(i);
    const need = (r: number): boolean => odd[r] === 1 && touches[r] === 0;
    while (active.size) {
      // Find how far every active cluster can grow before the next edge fills, then grow them all by that much.
      const rate = new Map<number, number>();
      for (const r of active)
        for (const v of members[r])
          for (const i of g.adj[v]) {
            if (grown[i] >= length[i]) continue;
            const e = g.edges[i];
            if (find(e.a) === find(e.b)) continue;
            rate.set(i, (rate.get(i) ?? 0) + 1);
          }
      if (!rate.size) break;
      let step = Infinity;
      for (const [i, k] of rate) step = Math.min(step, Math.ceil((length[i] - grown[i]) / k));
      const full: number[] = [];
      for (const [i, k] of rate) {
        grown[i] += step * k;
        if (grown[i] >= length[i]) full.push(i);
      }
      for (const i of full) {
        let a = find(g.edges[i].a);
        let b = find(g.edges[i].b);
        if (a === b) continue;
        if (members[a].length < members[b].length) [a, b] = [b, a];
        root[b] = a;
        for (const m of members[b]) members[a].push(m);
        members[b] = [];
        odd[a] ^= odd[b];
        touches[a] |= touches[b];
      }
      active = new Set([...active].map(find).filter(need));
    }
    // Peel: take a spanning forest of the filled edges and push every defect towards the root.
    const order: number[] = [];
    const parentEdge = new Int32Array(g.nodes).fill(-1);
    const seen = new Uint8Array(g.nodes);
    const bfs = (s: number): void => {
      seen[s] = 1;
      for (let queue = [s], h = 0; h < queue.length; h++) {
        const v = queue[h];
        order.push(v);
        for (const i of g.adj[v]) {
          if (grown[i] < length[i]) continue;
          const e = g.edges[i];
          const u = e.a === v ? e.b : e.a;
          if (seen[u]) continue;
          seen[u] = 1;
          parentEdge[u] = i;
          queue.push(u);
        }
      }
    };
    bfs(g.boundary);
    for (let i = 0; i < g.boundary; i++) if (!seen[i] && syndrome[i]) bfs(i);
    const left = Uint8Array.from({ length: g.nodes }, (_, i) => (i < g.boundary && syndrome[i] ? 1 : 0));
    const edges: number[] = [];
    let obs = 0;
    let weight = 0;
    for (let k = order.length - 1; k >= 0; k--) {
      const v = order[k];
      if (!left[v]) continue;
      if (parentEdge[v] < 0) {
        if (v === g.boundary) continue;
        throw new Error('no set of mechanisms explains this syndrome');
      }
      const e = g.edges[parentEdge[v]];
      const u = e.a === v ? e.b : e.a;
      left[v] = 0;
      left[u] ^= 1;
      edges.push(parentEdge[v]);
      obs ^= e.obs;
      weight += e.w;
    }
    return { observables: obs, weight: weight / SCALE, edges, pairs: [] };
  }
}

/** Detectors flipped by a set of edges; used to check that a correction explains its syndrome. */
export function edgeSyndrome(g: DecodingGraph, edges: readonly number[]): Uint8Array {
  const s = new Uint8Array(g.boundary);
  for (const i of edges) for (const v of [g.edges[i].a, g.edges[i].b]) if (v !== g.boundary) s[v] ^= 1;
  return s;
}
