import { Circuit, type GateOp, type Op } from '../core/circuit.ts';
import { Rng } from '../core/rng.ts';
import { gate } from './onequbit.ts';

export interface Device {
  name: string;
  n: number;
  edges: [number, number][];
  adj: number[][];
  dist: Int32Array[];
}

export function device(name: string, n: number, edges: [number, number][]): Device {
  const adj: number[][] = Array.from({ length: n }, () => []);
  for (const [a, b] of edges) {
    adj[a].push(b);
    adj[b].push(a);
  }
  const dist = Array.from({ length: n }, (_, s) => {
    const d = new Int32Array(n).fill(-1);
    d[s] = 0;
    const queue = [s];
    for (let h = 0; h < queue.length; h++)
      for (const v of adj[queue[h]])
        if (d[v] < 0) {
          d[v] = d[queue[h]] + 1;
          queue.push(v);
        }
    return d;
  });
  if (n > 0 && dist[0].includes(-1)) throw new Error(`device ${name} is not connected`);
  return { name, n, edges, adj, dist };
}

/** line-N, ring-N, grid-RxC, star-N, full-N or hex-RxC (a brick-wall lattice of degree three). */
export function parseDevice(spec: string): Device {
  const m = /^(line|ring|grid|star|full|hex)-(\d+)(?:x(\d+))?$/.exec(spec);
  if (!m) throw new Error(`unknown device ${spec}; try line-5, ring-8, grid-3x4, hex-3x4, star-6 or full-4`);
  const a = Number(m[2]);
  const b = m[3] === undefined ? 0 : Number(m[3]);
  const lattice = m[1] === 'grid' || m[1] === 'hex';
  if (lattice !== b > 0 || a < 1 || a * Math.max(1, b) > 2000) throw new Error(`device ${spec} has a bad size`);
  const e: [number, number][] = [];
  const n = lattice ? a * b : a;
  if (lattice)
    for (let r = 0; r < a; r++)
      for (let c = 0; c < b; c++) {
        if (c + 1 < b) e.push([r * b + c, r * b + c + 1]);
        if (r + 1 < a && (m[1] === 'grid' || (r + c) % 2 === 0)) e.push([r * b + c, (r + 1) * b + c]);
      }
  else if (m[1] === 'star') for (let i = 1; i < n; i++) e.push([0, i]);
  else if (m[1] === 'full') for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) e.push([i, j]);
  else {
    for (let i = 0; i + 1 < n; i++) e.push([i, i + 1]);
    if (m[1] === 'ring' && n > 2) e.push([n - 1, 0]);
  }
  return device(spec, n, e);
}

export interface Routed {
  circuit: Circuit;
  /** Physical qubit holding each logical qubit, before and after. */
  initial: number[];
  final: number[];
  swaps: number;
}

type Flat = Extract<Op, { kind: 'gate' | 'measure' | 'reset' | 'barrier' }>;
const qubitsOf = (o: Flat): number[] => (o.kind === 'gate' ? [...o.controls, ...o.targets] : o.kind === 'barrier' ? o.qubits : [o.qubit]);
const bitOf = (o: Flat): number => (o.kind === 'measure' ? o.bit : -1);

/** One SABRE pass: take executable gates, otherwise insert the swap that most reduces the look-ahead distance. */
function sabrePass(ops: readonly Flat[], numQubits: number, numBits: number, dev: Device, layout: number[], rng: Rng): { out: Op[]; layout: number[]; swaps: number } {
  const l2p = layout.slice();
  const p2l = new Array<number>(dev.n).fill(-1);
  l2p.forEach((p, l) => (p2l[p] = l));
  // Dependency graph by last writer on each wire (and classical bit).
  const succ: number[][] = ops.map(() => []);
  const indeg = new Array<number>(ops.length).fill(0);
  const last = new Array<number>(numQubits + numBits).fill(-1);
  ops.forEach((o, i) => {
    const wires = qubitsOf(o).slice();
    if (bitOf(o) >= 0) wires.push(numQubits + bitOf(o));
    const preds = new Set<number>();
    for (const q of wires) {
      if (last[q] >= 0) preds.add(last[q]);
      last[q] = i;
    }
    for (const p of preds) {
      succ[p].push(i);
      indeg[i]++;
    }
  });
  let front: number[] = [];
  indeg.forEach((d, i) => d === 0 && front.push(i));
  const out: Op[] = [];
  const decay = new Array<number>(dev.n).fill(1);
  let swaps = 0;
  let stuck = 0;
  const two = (i: number): [number, number] | null => {
    const o = ops[i];
    return o.kind === 'gate' && o.controls.length + o.targets.length === 2 ? (qubitsOf(o) as [number, number]) : null;
  };
  const d = (a: number, b: number): number => dev.dist[l2p[a]][l2p[b]];
  const doSwap = (a: number, b: number): void => {
    out.push(gate('swap', [a, b]));
    swaps++;
    const la = p2l[a];
    const lb = p2l[b];
    p2l[a] = lb;
    p2l[b] = la;
    if (la >= 0) l2p[la] = b;
    if (lb >= 0) l2p[lb] = a;
  };
  while (front.length) {
    const ready = front.filter((i) => {
      const t = two(i);
      return !t || d(t[0], t[1]) === 1;
    });
    if (ready.length) {
      stuck = 0;
      decay.fill(1);
      const next = front.filter((i) => !ready.includes(i));
      for (const i of ready) {
        const o = ops[i];
        if (o.kind === 'gate') out.push({ ...o, targets: o.targets.map((q) => l2p[q]), controls: o.controls.map((q) => l2p[q]) });
        else if (o.kind === 'barrier') out.push({ ...o, qubits: o.qubits.map((q) => l2p[q]) });
        else out.push({ ...o, qubit: l2p[o.qubit] });
        for (const s of succ[i]) if (--indeg[s] === 0) next.push(s);
      }
      front = next.sort((a, b) => a - b);
      continue;
    }
    if (++stuck > 3 * dev.n) {
      // Escape hatch: walk the closest blocked pair together along a shortest path.
      const t = front.map((i) => two(i)!).sort((a, b) => d(...a) - d(...b))[0];
      while (d(t[0], t[1]) > 1) {
        const a = l2p[t[0]];
        doSwap(a, dev.adj[a].find((v) => dev.dist[v][l2p[t[1]]] === dev.dist[a][l2p[t[1]]] - 1)!);
      }
      stuck = 0;
      continue;
    }
    const ext: number[] = [];
    const seen = new Set<number>();
    const queue = [...front];
    for (let h = 0; h < queue.length && ext.length < 20; h++)
      for (const s of succ[queue[h]])
        if (!seen.has(s)) {
          seen.add(s);
          queue.push(s);
          if (two(s)) ext.push(s);
        }
    let best: [number, number] | null = null;
    let bestScore = Infinity;
    const tried = new Set<string>();
    for (const i of front)
      for (const q of two(i)!)
        for (const nb of dev.adj[l2p[q]]) {
          const a = Math.min(l2p[q], nb);
          const b = Math.max(l2p[q], nb);
          const key = `${a},${b}`;
          if (tried.has(key)) continue;
          tried.add(key);
          const at = (l: number): number => (l2p[l] === a ? b : l2p[l] === b ? a : l2p[l]);
          const total = (list: number[]): number => list.reduce((s, k) => {
            const [x, y] = two(k)!;
            return s + dev.dist[at(x)][at(y)];
          }, 0);
          const score = Math.max(decay[a], decay[b]) * (total(front) / front.length + (ext.length ? (0.5 * total(ext)) / ext.length : 0)) + rng.next() * 1e-6;
          if (score < bestScore) {
            bestScore = score;
            best = [a, b];
          }
        }
    doSwap(...best!);
    decay[best![0]] += 0.001;
    decay[best![1]] += 0.001;
  }
  return { out, layout: l2p, swaps };
}

/** Route a circuit of one- and two-qubit gates, measurements and resets onto a device. */
export function route(c: Circuit, dev: Device, seed = 1, trials = 4): Routed {
  if (c.numQubits > dev.n) throw new Error(`circuit has ${c.numQubits} qubits but ${dev.name} has ${dev.n}`);
  const flat: Flat[] = c.ops.map((o) => {
    if (o.kind === 'if' || o.kind === 'while' || o.kind === 'setbit' || o.kind === 'setvar') throw new Error('routing does not support classical control');
    if (o.kind === 'gate' && o.controls.length + o.targets.length > 2) throw new Error('lower the circuit to two-qubit gates before routing');
    return o;
  });
  const gatesOnly = flat.filter((o) => o.kind === 'gate');
  const rev = [...gatesOnly].reverse();
  let best: Routed | null = null;
  const rng = new Rng(seed);
  for (let t = 0; t < trials; t++) {
    let layout = Array.from({ length: c.numQubits }, (_, i) => i);
    if (t > 0) layout = rng.shuffle(Array.from({ length: dev.n }, (_, i) => i)).slice(0, c.numQubits);
    // Forward-backward passes settle on a good starting layout.
    for (let k = 0; k < 2; k++) {
      layout = sabrePass(gatesOnly, c.numQubits, c.numBits, dev, layout, rng).layout;
      layout = sabrePass(rev, c.numQubits, c.numBits, dev, layout, rng).layout;
    }
    const r = sabrePass(flat, c.numQubits, c.numBits, dev, layout, rng);
    if (!best || r.swaps < best.swaps) {
      const out = new Circuit(dev.n, c.numBits, r.out);
      out.cregs = c.cregs;
      best = { circuit: out, initial: layout, final: r.layout, swaps: r.swaps };
    }
  }
  return best!;
}

/** Rebuild a logical-order circuit from a routed one so it can be compared with the original: relabel every
 *  swap inserted by the router as a change of layout and drop nothing else. */
export function unroute(r: Routed, original: Circuit): Circuit {
  const n = r.circuit.numQubits;
  const wide = new Circuit(n, original.numBits);
  // Logical qubit l starts on physical initial[l]; unused physical qubits take the remaining labels.
  const label = new Array<number>(n).fill(-1);
  r.initial.forEach((p, l) => (label[p] = l));
  let next = r.initial.length;
  for (let p = 0; p < n; p++) if (label[p] < 0) label[p] = next++;
  for (const o of r.circuit.gates()) wide.ops.push({ ...o, targets: o.targets.map((q) => label[q]), controls: o.controls.map((q) => label[q]) });
  // Bring every logical qubit home with explicit swaps.
  const home = r.final.map((p) => label[p]); // where logical l ends, in logical labels
  const pos = new Map<number, number>(home.map((w, l) => [l, w]));
  for (let l = 0; l < home.length; l++) {
    const w = pos.get(l)!;
    if (w === l) continue;
    wide.swap(w, l);
    for (const [k, v] of pos) if (v === l) pos.set(k, w);
    pos.set(l, l);
  }
  return wide;
}

/** Every two-qubit gate sits on a device edge. */
export function respects(c: Circuit, dev: Device): boolean {
  const bad = (g: GateOp): boolean => {
    const q = [...g.controls, ...g.targets];
    return q.length === 2 ? !dev.adj[q[0]].includes(q[1]) : q.length > 2;
  };
  return !c.gates().some(bad);
}
