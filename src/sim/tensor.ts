import { fullMatrix, type Circuit, type GateOp } from '../core/circuit.ts';
import { Rng } from '../core/rng.ts';

/** A tensor whose every index has dimension two. data index: idx[0] is the most significant bit. */
export interface Tensor {
  idx: number[];
  re: Float64Array;
  im: Float64Array;
}

const gateTensor = (g: GateOp, outs: number[], ins: number[]): Tensor => {
  // Matrix rows use targets as low bits, so reverse to put the high bit first.
  const m = fullMatrix(g);
  return { idx: [...outs.slice().reverse(), ...ins.slice().reverse()], re: m.re.slice(), im: m.im.slice() };
};

/** Network for the amplitude <x|C|0...0>. */
export function amplitudeNetwork(c: Circuit, x: number | bigint): Tensor[] {
  if (!c.isUnitary()) throw new Error('tensor networks need a circuit of gates');
  const out: Tensor[] = [];
  let next = 0;
  const wire: number[] = [];
  const bits = BigInt(x);
  for (let q = 0; q < c.numQubits; q++) {
    wire.push(next);
    out.push({ idx: [next++], re: Float64Array.of(1, 0), im: new Float64Array(2) });
  }
  for (const g of c.gates()) {
    if (g.name === 'id') continue;
    const qs = [...g.targets, ...g.controls];
    const ins = qs.map((q) => wire[q]);
    const outs = qs.map(() => next++);
    qs.forEach((q, i) => (wire[q] = outs[i]));
    out.push(gateTensor(g, outs, ins));
  }
  for (let q = 0; q < c.numQubits; q++) {
    const b = Number((bits >> BigInt(q)) & 1n);
    out.push({ idx: [wire[q]], re: Float64Array.of(1 - b, b), im: new Float64Array(2) });
  }
  return out;
}

/** Contraction tree as a sequence of pairs. Inputs are 0..n-1; step k creates tensor n + k. */
export interface Plan {
  steps: [number, number][];
  /** log2 of the total number of complex multiplications. */
  log2flops: number;
  /** log2 of the largest intermediate tensor. */
  width: number;
}

interface TreeNode {
  id: number;
  left: TreeNode | null;
  right: TreeNode | null;
  set: Set<number>;
}

/** Indices surviving a pairwise contraction (each index joins exactly two tensors). */
function symDiff(a: Set<number>, b: Set<number>): Set<number> {
  const o = new Set<number>();
  for (const i of a) if (!b.has(i)) o.add(i);
  for (const i of b) if (!a.has(i)) o.add(i);
  return o;
}
function unionSize(a: Set<number>, b: Set<number>): number {
  let n = a.size;
  for (const i of b) if (!a.has(i)) n++;
  return n;
}

/** Randomised greedy: repeatedly join the neighbouring pair that grows the network least. */
function greedy(sets: Set<number>[], rng: Rng, temperature: number): TreeNode {
  const live = new Map<number, TreeNode>();
  const where = new Map<number, Set<number>>();
  sets.forEach((s, id) => {
    live.set(id, { id, left: null, right: null, set: s });
    for (const i of s) {
      if (!where.has(i)) where.set(i, new Set());
      where.get(i)!.add(id);
    }
  });
  let next = sets.length;
  const score = (a: TreeNode, b: TreeNode): number => {
    const r = symDiff(a.set, b.set).size;
    const base = 2 ** r - 2 ** a.set.size - 2 ** b.set.size;
    // Gumbel noise scaled to the score turns the argmin into a sample.
    return temperature === 0 ? base : base + temperature * Math.log(-Math.log(1 - rng.next())) * (1 + Math.abs(base));
  };
  let cand: { a: number; b: number; s: number }[] = [];
  const push = (n: TreeNode): void => {
    const nb = new Set<number>();
    for (const i of n.set) for (const o of where.get(i)!) if (o !== n.id) nb.add(o);
    for (const o of nb) cand.push({ a: n.id, b: o, s: score(n, live.get(o)!) });
  };
  for (const n of live.values()) push(n);
  cand = cand.filter((c) => c.a < c.b);
  while (live.size > 1) {
    let best = -1;
    let w = 0;
    for (let i = 0; i < cand.length; i++) {
      const c = cand[i];
      if (!live.has(c.a) || !live.has(c.b)) continue;
      cand[w++] = c;
      if (best < 0 || c.s < cand[best].s) best = w - 1;
    }
    cand.length = w;
    let a: TreeNode;
    let b: TreeNode;
    if (best >= 0) {
      a = live.get(cand[best].a)!;
      b = live.get(cand[best].b)!;
    } else {
      // Disconnected pieces: join the two smallest.
      [a, b] = [...live.values()].sort((p, q) => p.set.size - q.set.size);
    }
    const n: TreeNode = { id: next++, left: a, right: b, set: symDiff(a.set, b.set) };
    live.delete(a.id);
    live.delete(b.id);
    for (const t of [a, b]) for (const i of t.set) where.get(i)!.delete(t.id);
    for (const i of n.set) where.get(i)!.add(n.id);
    live.set(n.id, n);
    push(n);
  }
  return [...live.values()][0];
}

const nodeCost = (n: TreeNode): number => (n.left && n.right ? 2 ** unionSize(n.left.set, n.right.set) : 0);
function walkTree(n: TreeNode, f: (n: TreeNode) => void): void {
  if (n.left) walkTree(n.left, f);
  if (n.right) walkTree(n.right, f);
  f(n);
}

/** Local search with tree rotations ((A B) C) -> (A (B C)) or ((A C) B). */
function refine(root: TreeNode, rng: Rng, rounds: number): void {
  for (let r = 0; r < rounds; r++) {
    let changed = false;
    walkTree(root, (n) => {
      if (!n.left || !n.right) return;
      for (const side of ['left', 'right'] as const) {
        const inner = n[side]!;
        const other = n[side === 'left' ? 'right' : 'left']!;
        if (!inner.left || !inner.right) continue;
        const old = nodeCost(n) + nodeCost(inner);
        const [keep, move] = rng.next() < 0.5 ? [inner.left, inner.right] : [inner.right, inner.left];
        const set = symDiff(move.set, other.set);
        const cost = 2 ** unionSize(move.set, other.set) + 2 ** unionSize(keep.set, set);
        if (cost < old) {
          const fresh: TreeNode = { id: inner.id, left: move, right: other, set };
          n.left = keep;
          n.right = fresh;
          changed = true;
          break;
        }
      }
    });
    if (!changed && r > 3) break;
  }
}

/** Search for a cheap contraction order: greedy restarts with noise, then rotations on each tree. */
export function optimiseOrder(tensors: readonly Tensor[], trials = 12, seed = 1): Plan {
  const rng = new Rng(seed);
  const sets = tensors.map((t) => new Set(t.idx));
  let best: Plan | null = null;
  for (let t = 0; t < trials; t++) {
    const root = greedy(sets, rng, t === 0 ? 0 : 0.15 * (1 + (t % 4)));
    if (t > 0) refine(root, rng, 30);
    const steps: [number, number][] = [];
    const id = new Map<TreeNode, number>();
    let flops = 0;
    let width = 0;
    walkTree(root, (n) => {
      if (!n.left || !n.right) {
        id.set(n, n.id);
        return;
      }
      id.set(n, sets.length + steps.length);
      steps.push([id.get(n.left)!, id.get(n.right)!]);
      flops += nodeCost(n);
      width = Math.max(width, n.set.size);
    });
    const plan: Plan = { steps, log2flops: Math.log2(Math.max(1, flops)), width };
    if (!best || plan.log2flops < best.log2flops) best = plan;
  }
  return best!;
}

/** Move a tensor's indices into a new order. */
function permute(t: Tensor, order: number[]): Tensor {
  if (order.every((v, i) => v === t.idx[i])) return t;
  const n = order.length;
  const bitOf = order.map((i) => n - 1 - t.idx.indexOf(i));
  const N = 2 ** n;
  const re = new Float64Array(N);
  const im = new Float64Array(N);
  // Split the index map into two lookup tables so each element costs one addition.
  const lowBits = n >> 1;
  const lowSize = 2 ** lowBits;
  const lo = new Int32Array(lowSize);
  const hi = new Int32Array(2 ** (n - lowBits));
  for (let v = 0; v < lowSize; v++) for (let b = 0; b < lowBits; b++) if ((v >> b) & 1) lo[v] |= 1 << bitOf[n - 1 - b];
  for (let v = 0; v < hi.length; v++) for (let b = 0; b < n - lowBits; b++) if ((v >> b) & 1) hi[v] |= 1 << bitOf[n - 1 - lowBits - b];
  let k = 0;
  for (let h = 0; h < hi.length; h++)
    for (let l = 0; l < lowSize; l++, k++) {
      const s = hi[h] | lo[l];
      re[k] = t.re[s];
      im[k] = t.im[s];
    }
  return { idx: order, re, im };
}

export function contractPair(a: Tensor, b: Tensor): Tensor {
  const shared = a.idx.filter((i) => b.idx.includes(i));
  const fa = a.idx.filter((i) => !shared.includes(i));
  const fb = b.idx.filter((i) => !shared.includes(i));
  const A = permute(a, [...fa, ...shared]);
  const B = permute(b, [...shared, ...fb]);
  const n = 2 ** fa.length;
  const k = 2 ** shared.length;
  const m = 2 ** fb.length;
  const re = new Float64Array(n * m);
  const im = new Float64Array(n * m);
  for (let i = 0; i < n; i++)
    for (let s = 0; s < k; s++) {
      const x = A.re[i * k + s];
      const y = A.im[i * k + s];
      if (x === 0 && y === 0) continue;
      const o = i * m;
      const p = s * m;
      for (let j = 0; j < m; j++) {
        const u = B.re[p + j];
        const v = B.im[p + j];
        re[o + j] += x * u - y * v;
        im[o + j] += x * v + y * u;
      }
    }
  return { idx: [...fa, ...fb], re, im };
}

export function contract(tensors: readonly Tensor[], plan: Plan): Tensor {
  if (plan.width > 26) throw new Error(`contraction needs a tensor with 2^${plan.width} entries; the limit is 2^26`);
  const all: (Tensor | null)[] = [...tensors];
  for (const [a, b] of plan.steps) {
    all.push(contractPair(all[a]!, all[b]!));
    all[a] = all[b] = null;
  }
  return all[all.length - 1]!;
}

export function tensorAmplitude(c: Circuit, x: number | bigint, trials = 12): { re: number; im: number; plan: Plan } {
  const net = amplitudeNetwork(c, x);
  const plan = optimiseOrder(net, trials);
  const t = contract(net, plan);
  return { re: t.re[0], im: t.im[0], plan };
}
