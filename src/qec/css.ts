/** CSS codes over GF(2). Matrices are arrays of 0/1 rows. */
export type Bits = Uint8Array;

export function rowReduce(rows: readonly Bits[]): { rows: Bits[]; pivots: number[] } {
  const m = rows.map((r) => r.slice());
  const pivots: number[] = [];
  let r = 0;
  const cols = m[0]?.length ?? 0;
  for (let c = 0; c < cols && r < m.length; c++) {
    const p = m.findIndex((x, i) => i >= r && x[c]);
    if (p < 0) continue;
    [m[r], m[p]] = [m[p], m[r]];
    for (let i = 0; i < m.length; i++) if (i !== r && m[i][c]) for (let k = 0; k < cols; k++) m[i][k] ^= m[r][k];
    pivots.push(c);
    r++;
  }
  return { rows: m.slice(0, r), pivots };
}
export const rank = (rows: readonly Bits[]): number => rowReduce(rows).rows.length;

export function nullspace(rows: readonly Bits[], n: number): Bits[] {
  const { rows: m, pivots } = rowReduce(rows);
  const out: Bits[] = [];
  for (let c = 0; c < n; c++) {
    if (pivots.includes(c)) continue;
    const v = new Uint8Array(n);
    v[c] = 1;
    pivots.forEach((p, i) => (v[p] = m[i][c]));
    out.push(v);
  }
  return out;
}
const dotBits = (a: Bits, b: Bits): number => a.reduce((s, x, i) => s ^ (x & b[i]), 0);

export class CssCode {
  readonly name: string;
  readonly n: number;
  readonly hx: Bits[];
  readonly hz: Bits[];
  constructor(name: string, n: number, hx: Bits[], hz: Bits[]) {
    this.name = name;
    this.n = n;
    this.hx = hx;
    this.hz = hz;
    for (const a of hx) for (const b of hz) if (dotBits(a, b)) throw new Error(`${name}: an X and a Z check anticommute`);
  }
  get k(): number { return this.n - rank(this.hx) - rank(this.hz); }
  /** Independent logical operators: kernel of one check matrix modulo the row space of the other. */
  logicals(type: 'X' | 'Z'): Bits[] {
    const [own, other] = type === 'X' ? [this.hx, this.hz] : [this.hz, this.hx];
    const out: Bits[] = [];
    let span = own.slice();
    let r = rank(span);
    for (const v of nullspace(other, this.n)) {
      const t = [...span, v];
      if (rank(t) > r) {
        out.push(v);
        span = t;
        r++;
      }
    }
    return out;
  }
  /** Smallest weight of a logical of the given type, by exhaustive search over growing weights. */
  distance(type: 'X' | 'Z', limit = 7): number | null {
    const other = type === 'X' ? this.hz : this.hx;
    const dual = this.logicals(type === 'X' ? 'Z' : 'X');
    // Column syndromes as bigints make the search cheap.
    const col = Array.from({ length: this.n }, (_, q) => {
      let s = 0n;
      other.forEach((r, i) => r[q] && (s |= 1n << BigInt(i)));
      dual.forEach((r, i) => r[q] && (s |= 1n << BigInt(other.length + i)));
      return s;
    });
    const mask = (1n << BigInt(other.length)) - 1n;
    const rec = (start: number, left: number, s: bigint): boolean => {
      if (left === 0) return (s & mask) === 0n && s >> BigInt(other.length) !== 0n;
      for (let q = start; q <= this.n - left; q++) if (rec(q + 1, left - 1, s ^ col[q])) return true;
      return false;
    };
    for (let w = 1; w <= Math.min(limit, this.n); w++) if (rec(0, w, 0n)) return w;
    return null;
  }
}

const row = (n: number, on: readonly number[]): Bits => {
  const r = new Uint8Array(n);
  for (const q of on) r[q] = 1;
  return r;
};

export function repetitionCode(d: number): CssCode {
  return new CssCode(`repetition-${d}`, d, [], Array.from({ length: d - 1 }, (_, i) => row(d, [i, i + 1])));
}
export function steaneCode(): CssCode {
  const h = [[3, 4, 5, 6], [1, 2, 5, 6], [0, 2, 4, 6]].map((s) => row(7, s));
  return new CssCode('steane', 7, h, h.map((r) => r.slice()));
}
export function shorCode(): CssCode {
  const z = [[0, 1], [1, 2], [3, 4], [4, 5], [6, 7], [7, 8]].map((s) => row(9, s));
  return new CssCode('shor', 9, [row(9, [0, 1, 2, 3, 4, 5]), row(9, [3, 4, 5, 6, 7, 8])], z);
}

export interface Plaquette {
  type: 'X' | 'Z';
  /** Corner position: the plaquette covers data (r, c), (r, c+1), (r+1, c), (r+1, c+1). */
  r: number;
  c: number;
  /** Data qubits in the order NW, NE, SW, SE; -1 where the lattice ends. */
  corners: [number, number, number, number];
}

/** Rotated surface code. Logical Z runs along row 0, logical X down column 0. */
export class SurfaceCode extends CssCode {
  readonly d: number;
  readonly plaquettes: Plaquette[];
  readonly logicalZ: number[];
  readonly logicalX: number[];
  constructor(d: number) {
    if (d < 2) throw new Error('distance must be at least 2');
    const ps: Plaquette[] = [];
    const at = (r: number, c: number): number => (r >= 0 && r < d && c >= 0 && c < d ? r * d + c : -1);
    for (let r = -1; r < d; r++)
      for (let c = -1; c < d; c++) {
        const type = (r + c) % 2 === 0 ? 'X' : 'Z';
        const topBottom = r === -1 || r === d - 1;
        const leftRight = c === -1 || c === d - 1;
        if (topBottom && leftRight) continue;
        if (topBottom && type !== 'X') continue;
        if (leftRight && type !== 'Z') continue;
        ps.push({ type, r, c, corners: [at(r, c), at(r, c + 1), at(r + 1, c), at(r + 1, c + 1)] });
      }
    const rows = (t: 'X' | 'Z'): Bits[] => ps.filter((p) => p.type === t).map((p) => row(d * d, p.corners.filter((q) => q >= 0)));
    super(`surface-${d}`, d * d, rows('X'), rows('Z'));
    this.d = d;
    this.plaquettes = ps;
    this.logicalZ = Array.from({ length: d }, (_, c) => c);
    this.logicalX = Array.from({ length: d }, (_, r) => r * d);
  }
}
