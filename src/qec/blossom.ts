/** Exact maximum-weight matching in general graphs: Edmonds' blossom algorithm with dual variables, O(n^3).
 *  Vertices are 1..n; contracted odd cycles ("blossoms") take ids above n. All weights must be integers, and
 *  duals are kept doubled so they stay integral. */
class Matcher {
  readonly n: number;
  private nx: number;
  private readonly W: number;
  private readonly weight: Float64Array;
  private readonly eu: Int32Array;
  private readonly ev: Int32Array;
  private readonly lab: Float64Array;
  readonly mate: Int32Array;
  private readonly slack: Int32Array;
  private readonly top: Int32Array;
  private readonly parent: Int32Array;
  private readonly from: Int32Array;
  private readonly label: Int8Array; // -1 free, 0 even, 1 odd
  private readonly seen: Int32Array;
  private stamp = 0;
  private readonly flower: number[][];
  private queue: number[] = [];
  constructor(n: number, w: (i: number, j: number) => number) {
    this.n = n;
    this.nx = n;
    const M = n + (n >> 1) + 2;
    this.W = M;
    this.weight = new Float64Array(M * M);
    this.eu = new Int32Array(M * M);
    this.ev = new Int32Array(M * M);
    this.lab = new Float64Array(M);
    this.mate = new Int32Array(M);
    this.slack = new Int32Array(M);
    this.top = new Int32Array(M);
    this.parent = new Int32Array(M);
    this.from = new Int32Array(M * M);
    this.label = new Int8Array(M);
    this.seen = new Int32Array(M);
    this.flower = Array.from({ length: M }, () => []);
    let max = 0;
    for (let i = 1; i <= n; i++) {
      this.top[i] = i;
      for (let j = 1; j <= n; j++) {
        const k = i * M + j;
        this.eu[k] = i;
        this.ev[k] = j;
        this.from[k] = i === j ? i : 0;
        if (i !== j) {
          const v = w(i - 1, j - 1);
          this.weight[k] = v;
          if (v > max) max = v;
        }
      }
    }
    for (let i = 1; i <= n; i++) this.lab[i] = max;
  }
  /** Doubled slack of the edge stored in cell (a, b). */
  private delta(a: number, b: number): number {
    const k = a * this.W + b;
    const u = this.eu[k];
    const v = this.ev[k];
    return this.lab[u] + this.lab[v] - 2 * this.weight[u * this.W + v];
  }
  private tighten(u: number, x: number): void {
    if (!this.slack[x] || this.delta(u, x) < this.delta(this.slack[x], x)) this.slack[x] = u;
  }
  private resetSlack(x: number): void {
    this.slack[x] = 0;
    for (let u = 1; u <= this.n; u++)
      if (this.weight[u * this.W + x] > 0 && this.top[u] !== x && this.label[this.top[u]] === 0) this.tighten(u, x);
  }
  private enqueue(x: number): void {
    if (x <= this.n) this.queue.push(x);
    else for (const y of this.flower[x]) this.enqueue(y);
  }
  private setTop(x: number, b: number): void {
    this.top[x] = b;
    if (x > this.n) for (const y of this.flower[x]) this.setTop(y, b);
  }
  /** Position of xr in blossom b, with the cycle reversed if needed so the position is even. */
  private evenPosition(b: number, xr: number): number {
    const f = this.flower[b];
    const p = f.indexOf(xr);
    if (p % 2 === 0) return p;
    this.flower[b] = [f[0], ...f.slice(1).reverse()];
    return f.length - p;
  }
  private setMate(u: number, v: number): void {
    const k = u * this.W + v;
    this.mate[u] = this.ev[k];
    if (u <= this.n) return;
    const xr = this.from[u * this.W + this.eu[k]];
    const p = this.evenPosition(u, xr);
    const f = this.flower[u];
    for (let i = 0; i < p; i++) this.setMate(f[i], f[i ^ 1]);
    this.setMate(xr, v);
    this.flower[u] = [...f.slice(p), ...f.slice(0, p)];
  }
  private augment(u: number, v: number): void {
    for (;;) {
      const next = this.top[this.mate[u]];
      this.setMate(u, v);
      if (!next) return;
      const p = this.top[this.parent[next]];
      this.setMate(next, p);
      u = p;
      v = next;
    }
  }
  private ancestor(u: number, v: number): number {
    this.stamp++;
    while (u || v) {
      if (u) {
        if (this.seen[u] === this.stamp) return u;
        this.seen[u] = this.stamp;
        u = this.top[this.mate[u]];
        if (u) u = this.top[this.parent[u]];
      }
      [u, v] = [v, u];
    }
    return 0;
  }
  private shrink(u: number, lca: number, v: number): void {
    let b = this.n + 1;
    while (b <= this.nx && this.top[b]) b++;
    if (b > this.nx) this.nx++;
    this.lab[b] = 0;
    this.label[b] = 0;
    this.mate[b] = this.mate[lca];
    const arm = (start: number): number[] => {
      const out: number[] = [];
      for (let x = start; x !== lca; ) {
        const y = this.top[this.mate[x]];
        out.push(x, y);
        this.enqueue(y);
        x = this.top[this.parent[y]];
      }
      return out;
    };
    const left = arm(u);
    this.flower[b] = [lca, ...left.reverse(), ...arm(v)];
    this.setTop(b, b);
    const W = this.W;
    for (let x = 1; x <= this.nx; x++) this.weight[b * W + x] = this.weight[x * W + b] = 0;
    for (let x = 1; x <= this.n; x++) this.from[b * W + x] = 0;
    for (const s of this.flower[b]) {
      for (let x = 1; x <= this.nx; x++)
        if (this.weight[b * W + x] === 0 || this.delta(s, x) < this.delta(b, x)) {
          for (const [d, e] of [[b * W + x, s * W + x], [x * W + b, x * W + s]]) {
            this.weight[d] = this.weight[e];
            this.eu[d] = this.eu[e];
            this.ev[d] = this.ev[e];
          }
        }
      for (let x = 1; x <= this.n; x++) if (this.from[s * W + x]) this.from[b * W + x] = s;
    }
    this.resetSlack(b);
  }
  private expand(b: number): void {
    for (const s of this.flower[b]) this.setTop(s, s);
    const xr = this.from[b * this.W + this.eu[b * this.W + this.parent[b]]];
    const p = this.evenPosition(b, xr);
    const f = this.flower[b];
    for (let i = 0; i < p; i += 2) {
      const x = f[i];
      const y = f[i + 1];
      this.parent[x] = this.eu[y * this.W + x];
      this.label[x] = 1;
      this.label[y] = 0;
      this.slack[x] = 0;
      this.resetSlack(y);
      this.enqueue(y);
    }
    this.label[xr] = 1;
    this.parent[xr] = this.parent[b];
    for (let i = p + 1; i < f.length; i++) {
      this.label[f[i]] = -1;
      this.resetSlack(f[i]);
    }
    this.top[b] = 0;
  }
  /** Handle a tight edge; true if it completed an augmenting path. */
  private tight(a: number, b: number): boolean {
    const k = a * this.W + b;
    const u = this.top[this.eu[k]];
    const v = this.top[this.ev[k]];
    if (this.label[v] === -1) {
      this.parent[v] = this.eu[k];
      this.label[v] = 1;
      const w = this.top[this.mate[v]];
      this.slack[v] = this.slack[w] = 0;
      this.label[w] = 0;
      this.enqueue(w);
    } else if (this.label[v] === 0) {
      const l = this.ancestor(u, v);
      if (!l) {
        this.augment(u, v);
        this.augment(v, u);
        return true;
      }
      this.shrink(u, l, v);
    }
    return false;
  }
  /** Grow alternating trees until one augmentation; false when no further improvement exists. */
  phase(): boolean {
    this.label.fill(-1);
    this.slack.fill(0);
    this.queue = [];
    for (let x = 1; x <= this.nx; x++)
      if (this.top[x] === x && !this.mate[x]) {
        this.parent[x] = 0;
        this.label[x] = 0;
        this.enqueue(x);
      }
    if (!this.queue.length) return false;
    for (;;) {
      for (let h = 0; h < this.queue.length; h++) {
        const u = this.queue[h];
        if (this.label[this.top[u]] === 1) continue;
        for (let v = 1; v <= this.n; v++) {
          if (this.weight[u * this.W + v] <= 0 || this.top[u] === this.top[v]) continue;
          if (this.delta(u, v) === 0) {
            if (this.tight(u, v)) return true;
          } else this.tighten(u, this.top[v]);
        }
      }
      let d = Infinity;
      for (let b = this.n + 1; b <= this.nx; b++) if (this.top[b] === b && this.label[b] === 1) d = Math.min(d, this.lab[b] / 2);
      for (let x = 1; x <= this.nx; x++) {
        if (this.top[x] !== x || !this.slack[x]) continue;
        if (this.label[x] === -1) d = Math.min(d, this.delta(this.slack[x], x));
        else if (this.label[x] === 0) d = Math.min(d, this.delta(this.slack[x], x) / 2);
      }
      // A vertex dual may not go negative: reaching zero first means no augmentation gains weight.
      let room = Infinity;
      for (let u = 1; u <= this.n; u++) if (this.label[this.top[u]] === 0) room = Math.min(room, this.lab[u]);
      const last = room <= d;
      if (last) d = room;
      for (let u = 1; u <= this.n; u++) {
        if (this.label[this.top[u]] === 0) this.lab[u] -= d;
        else if (this.label[this.top[u]] === 1) this.lab[u] += d;
      }
      for (let b = this.n + 1; b <= this.nx; b++) {
        if (this.top[b] !== b) continue;
        if (this.label[b] === 0) this.lab[b] += 2 * d;
        else if (this.label[b] === 1) this.lab[b] -= 2 * d;
      }
      if (last) return false;
      this.queue = [];
      for (let x = 1; x <= this.nx; x++)
        if (this.top[x] === x && this.slack[x] && this.top[this.slack[x]] !== x && this.delta(this.slack[x], x) === 0)
          if (this.tight(this.slack[x], x)) return true;
      for (let b = this.n + 1; b <= this.nx; b++) if (this.top[b] === b && this.label[b] === 1 && this.lab[b] === 0) this.expand(b);
    }
  }
  /** Lower bound certificate: sum of vertex duals plus blossom duals, in doubled units. */
  dualValue(): number {
    let s = 0;
    for (let u = 1; u <= this.n; u++) s += this.lab[u];
    for (let b = this.n + 1; b <= this.nx; b++) if (this.top[b] !== 0 && this.flower[b].length) s += (this.lab[b] * (this.leaves(b) - 1)) / 2;
    return s;
  }
  private leaves(b: number): number {
    return b <= this.n ? 1 : this.flower[b].reduce((s, x) => s + this.leaves(x), 0);
  }
}
export interface Matching {
  mate: Int32Array; // 0-based, -1 if unmatched
  weight: number;
  /** Dual objective; equals the weight exactly when the matching is optimal. */
  dual: number;
}

/** Maximum-weight matching; entries <= 0 mean "no edge". Weights must be integers. */
export function maxWeightMatching(n: number, w: (i: number, j: number) => number): Matching {
  const m = new Matcher(n, w);
  while (m.phase());
  const mate = new Int32Array(n).fill(-1);
  let weight = 0;
  for (let i = 1; i <= n; i++)
    if (m.mate[i]) {
      mate[i - 1] = m.mate[i] - 1;
      if (m.mate[i] < i) weight += w(i - 1, m.mate[i] - 1);
    }
  return { mate, weight, dual: m.dualValue() / 2 };
}

/** Minimum-weight perfect matching on a complete graph with an even number of vertices.
 *  Infinity marks a missing edge. Weights must be non-negative integers. */
export function minWeightPerfectMatching(n: number, w: (i: number, j: number) => number): Matching {
  if (n % 2) throw new Error('a perfect matching needs an even number of vertices');
  if (n === 0) return { mate: new Int32Array(0), weight: 0, dual: 0 };
  let max = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) if (Number.isFinite(w(i, j))) max = Math.max(max, w(i, j));
  // A bonus per edge larger than any total weight forces maximum cardinality.
  const bonus = max * (n / 2) + max + 1;
  const r = maxWeightMatching(n, (i, j) => (Number.isFinite(w(i, j)) ? bonus - w(i, j) : 0));
  if (r.mate.includes(-1)) throw new Error('no perfect matching exists');
  return { mate: r.mate, weight: (bonus * n) / 2 - r.weight, dual: (bonus * n) / 2 - r.dual };
}

/** Exponential reference used by tests. */
export function brutePerfectMatching(n: number, w: (i: number, j: number) => number): number {
  const memo = new Float64Array(1 << n).fill(-1);
  const rec = (mask: number): number => {
    if (mask === (1 << n) - 1) return 0;
    if (memo[mask] >= 0) return memo[mask];
    let i = 0;
    while ((mask >> i) & 1) i++;
    let best = Infinity;
    for (let j = i + 1; j < n; j++) if (!((mask >> j) & 1)) best = Math.min(best, w(i, j) + rec(mask | (1 << i) | (1 << j)));
    memo[mask] = best;
    return best;
  };
  return rec(0);
}
