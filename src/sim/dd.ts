import { inverseOp, opMatrix, type Circuit, type GateOp } from '../core/circuit.ts';
import { Rng } from '../core/rng.ts';

/** Decision diagrams for vectors (two children) and matrices (four children). Nodes are shared through a
 *  unique table; edge weights are complex numbers snapped to a table so equal values compare equal. */
interface Weight { re: number; im: number; id: number }
interface Node { id: number; level: number; e: Edge[] }
export interface Edge { w: Weight; n: Node }

const TOL = 1e-10;

export class DdPackage {
  readonly n: number;
  private weights = new Map<string, Weight[]>();
  private nextW = 0;
  private nextN = 0;
  private unique = new Map<string, Node>();
  private cacheAdd = new Map<string, Edge>();
  private cacheMul = new Map<string, Edge>();
  private ids: Edge[] = [];
  readonly zeroW: Weight;
  readonly oneW: Weight;
  readonly terminal: Node;
  constructor(n: number) {
    this.n = n;
    this.terminal = { id: this.nextN++, level: -1, e: [] };
    this.zeroW = this.weight(0, 0);
    this.oneW = this.weight(1, 0);
  }
  private weight(re: number, im: number): Weight {
    if (Math.abs(re) < TOL) re = 0;
    if (Math.abs(im) < TOL) im = 0;
    // Look in the cell and its neighbours so values either side of a cell border still unify.
    const cr = Math.round(re / (4 * TOL));
    const ci = Math.round(im / (4 * TOL));
    for (let a = -1; a <= 1; a++)
      for (let b = -1; b <= 1; b++)
        for (const w of this.weights.get(`${cr + a},${ci + b}`) ?? []) if (Math.abs(w.re - re) < TOL && Math.abs(w.im - im) < TOL) return w;
    const w: Weight = { re, im, id: this.nextW++ };
    const key = `${cr},${ci}`;
    const cell = this.weights.get(key);
    if (cell) cell.push(w);
    else this.weights.set(key, [w]);
    return w;
  }
  private mulW(a: Weight, b: Weight): Weight {
    if (a === this.zeroW || b === this.zeroW) return this.zeroW;
    if (a === this.oneW) return b;
    if (b === this.oneW) return a;
    return this.weight(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
  }
  zero(): Edge { return { w: this.zeroW, n: this.terminal }; }
  /** Create a normalised, shared node: divide by the first child of largest magnitude. */
  private node(level: number, e: Edge[]): Edge {
    let best = -1;
    let mag = 0;
    e.forEach((x, i) => {
      const m = Math.hypot(x.w.re, x.w.im);
      if (m > mag * (1 + 1e-6)) {
        mag = m;
        best = i;
      }
    });
    if (best < 0) return this.zero();
    const top = e[best].w;
    const inv = top.re * top.re + top.im * top.im;
    const kids = e.map((x, i): Edge => {
      if (x.w === this.zeroW) return this.zero();
      if (i === best) return { w: this.oneW, n: x.n };
      const w = this.weight((x.w.re * top.re + x.w.im * top.im) / inv, (x.w.im * top.re - x.w.re * top.im) / inv);
      return w === this.zeroW ? this.zero() : { w, n: x.n };
    });
    const key = level + ':' + kids.map((x) => x.w.id + '.' + x.n.id).join(',');
    let node = this.unique.get(key);
    if (!node) {
      node = { id: this.nextN++, level, e: kids };
      this.unique.set(key, node);
    }
    return { w: top, n: node };
  }
  identity(level = this.n - 1): Edge {
    if (level < 0) return { w: this.oneW, n: this.terminal };
    while (this.ids.length <= level) {
      const l = this.ids.length;
      const sub: Edge = l === 0 ? { w: this.oneW, n: this.terminal } : this.ids[l - 1];
      this.ids.push(this.node(l, [sub, this.zero(), this.zero(), sub]));
    }
    return this.ids[level];
  }
  basis(x: number | bigint): Edge {
    let e: Edge = { w: this.oneW, n: this.terminal };
    for (let q = 0; q < this.n; q++) e = this.node(q, (BigInt(x) >> BigInt(q)) & 1n ? [this.zero(), e] : [e, this.zero()]);
    return e;
  }
  private add(a: Edge, b: Edge): Edge {
    if (a.w === this.zeroW) return b;
    if (b.w === this.zeroW) return a;
    if (a.n === b.n) {
      const w = this.weight(a.w.re + b.w.re, a.w.im + b.w.im);
      return w === this.zeroW ? this.zero() : { w, n: a.n };
    }
    if (a.n.id > b.n.id) [a, b] = [b, a];
    const key = `${a.w.id}.${a.n.id}+${b.w.id}.${b.n.id}`;
    const hit = this.cacheAdd.get(key);
    if (hit) return hit;
    const kids = a.n.e.map((x, i) => this.add({ w: this.mulW(a.w, x.w), n: x.n }, { w: this.mulW(b.w, b.n.e[i].w), n: b.n.e[i].n }));
    const r = this.node(a.n.level, kids.map((k) => (k.w === this.zeroW ? this.zero() : k)));
    if (this.cacheAdd.size > 400_000) this.cacheAdd.clear();
    this.cacheAdd.set(key, r);
    return r;
  }
  /** Matrix times matrix or matrix times vector. */
  mul(a: Edge, b: Edge): Edge {
    if (a.w === this.zeroW || b.w === this.zeroW) return this.zero();
    const w = this.mulW(a.w, b.w);
    if (a.n === this.terminal) return { w, n: b.n };
    const key = a.n.id + '*' + b.n.id;
    let r = this.cacheMul.get(key);
    if (!r) {
      const cols = b.n.e.length / 2;
      const kids: Edge[] = [];
      for (let i = 0; i < 2; i++)
        for (let j = 0; j < cols; j++) kids.push(this.add(this.mul(a.n.e[2 * i], b.n.e[j]), this.mul(a.n.e[2 * i + 1], b.n.e[cols + j])));
      r = this.node(a.n.level, kids);
      if (this.cacheMul.size > 400_000) this.cacheMul.clear();
      this.cacheMul.set(key, r);
    }
    const ww = this.mulW(w, r.w);
    return ww === this.zeroW ? this.zero() : { w: ww, n: r.n };
  }
  /** Matrix diagram of one gate with any number of controls and up to two targets. */
  gate(g: GateOp): Edge {
    const m = g.name === 'gphase' ? null : opMatrix(g);
    if (g.targets.length > 2) throw new Error('decision diagrams take unitaries on at most two qubits; lower the circuit first');
    const ctl = new Set(g.controls);
    if (!m || m.rows === 1) {
      const z = Math.cos(g.params[0]);
      const s = Math.sin(g.params[0]);
      const rec = (l: number): Edge => {
        if (l < 0) return { w: this.weight(z, s), n: this.terminal };
        const sub = rec(l - 1);
        return ctl.has(l) ? this.node(l, [this.identity(l - 1), this.zero(), this.zero(), sub]) : this.node(l, [sub, this.zero(), this.zero(), sub]);
      };
      return rec(this.n - 1);
    }
    // For each matrix entry (r, c), build the diagram of the levels seen so far.
    const build = (l: number, r: number, c: number): Edge => {
      if (l < 0) {
        const [x, y] = m.get(r, c);
        const w = this.weight(x, y);
        return w === this.zeroW ? this.zero() : { w, n: this.terminal };
      }
      const t = g.targets.indexOf(l);
      if (t >= 0) {
        const kids: Edge[] = [];
        for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) kids.push(build(l - 1, r | (i << t), c | (j << t)));
        return this.node(l, kids);
      }
      const sub = build(l - 1, r, c);
      if (!ctl.has(l)) return this.node(l, [sub, this.zero(), this.zero(), sub]);
      // Control off: identity below, including targets lower than l; entries where r and c disagree vanish.
      return this.node(l, [this.off(g.targets, l - 1, r, c), this.zero(), this.zero(), sub]);
    };
    return build(this.n - 1, 0, 0);
  }
  /** Identity on levels 0..l, restricted to matching values of targets that lie above l. */
  private off(targets: number[], l: number, r: number, c: number): Edge {
    for (let t = 0; t < targets.length; t++) if (targets[t] > l && ((r >> t) & 1) !== ((c >> t) & 1)) return this.zero();
    return this.identity(l);
  }
  amplitude(e: Edge, x: number | bigint): [number, number] {
    let re = e.w.re;
    let im = e.w.im;
    let n = e.n;
    while (n !== this.terminal) {
      const k = n.e[Number((BigInt(x) >> BigInt(n.level)) & 1n)];
      [re, im] = [re * k.w.re - im * k.w.im, re * k.w.im + im * k.w.re];
      n = k.n;
      if (re === 0 && im === 0) return [0, 0];
    }
    return [re, im];
  }
  size(e: Edge): number {
    const seen = new Set<Node>();
    const walk = (n: Node): void => {
      if (seen.has(n)) return;
      seen.add(n);
      for (const k of n.e) if (k.w !== this.zeroW) walk(k.n);
    };
    walk(e.n);
    return seen.size;
  }
  isIdentity(e: Edge): boolean {
    return e.n === this.identity().n && Math.abs(Math.hypot(e.w.re, e.w.im) - 1) < 1e-6;
  }
  run(c: Circuit, start: number | bigint = 0): Edge {
    let e = this.basis(start);
    for (const g of c.gates()) e = this.mul(this.gate(g), e);
    return e;
  }
  /** Sample basis states from a vector diagram. */
  sampler(e: Edge): (rng: Rng) => bigint {
    const mass = new Map<Node, number>();
    const m = (n: Node): number => {
      if (n === this.terminal) return 1;
      let v = mass.get(n);
      if (v === undefined) {
        v = n.e.reduce((s, k) => s + (k.w === this.zeroW ? 0 : (k.w.re ** 2 + k.w.im ** 2) * m(k.n)), 0);
        mass.set(n, v);
      }
      return v;
    };
    m(e.n);
    return (rng) => {
      let n = e.n;
      let x = 0n;
      while (n !== this.terminal) {
        const p = n.e.map((k) => (k.w === this.zeroW ? 0 : (k.w.re ** 2 + k.w.im ** 2) * m(k.n)));
        const b = rng.next() * (p[0] + p[1]) < p[1] ? 1 : 0;
        if (b) x |= 1n << BigInt(n.level);
        n = n.e[b].n;
      }
      return x;
    };
  }
}

/** Alternating equivalence check: apply one circuit from the left and the inverse of the other from the right,
 *  at rates proportional to their lengths, so the product stays close to the identity. */
export function ddEquivalent(a: Circuit, b: Circuit, nodeLimit = 200_000): { equal: boolean; peak: number } | null {
  const dd = new DdPackage(a.numQubits);
  const ga = a.gates();
  const gb = b.gates();
  let e = dd.identity();
  let i = 0;
  let j = 0;
  let peak = 0;
  let step = 0;
  while (i < ga.length || j < gb.length) {
    // e <- A_i e, or e <- e B_j^dagger.
    if (j >= gb.length || (i < ga.length && i * gb.length <= j * ga.length)) e = dd.mul(dd.gate(ga[i++]), e);
    else {
      const g = gb[j++];
      e = dd.mul(e, dd.gate(inverseOp(g)));
    }
    if (++step % 16 === 0) {
      const s = dd.size(e);
      peak = Math.max(peak, s);
      if (s > nodeLimit) return null;
    }
  }
  return { equal: dd.isIdentity(e), peak: Math.max(peak, dd.size(e)) };
}
