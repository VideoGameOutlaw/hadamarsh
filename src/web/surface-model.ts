import { SurfaceCode } from '../qec/css.ts';
import { edgeSyndrome, MwpmDecoder, UnionFindDecoder, type Decoded } from '../qec/decode.ts';
import type { Dem } from '../qec/dem.ts';
import type { Rng } from '../core/rng.ts';

export type PauliErr = 'I' | 'X' | 'Y' | 'Z';
export interface SideResult {
  /** Plaquette indices that fire. */
  lit: number[];
  correction: number[];
  /** Chains of data qubits, one per decoded edge, with the plaquettes they join (null is the boundary). */
  links: { data: number; a: number; b: number | null }[];
  logicalFlip: boolean;
}

/** A planar patch under independent X and Z errors with perfect syndrome measurement. */
export class SurfaceLab {
  readonly code: SurfaceCode;
  readonly errors: PauliErr[];
  private readonly sides: Record<'X' | 'Z', { checks: number[]; dem: Dem; dataOf: Map<string, number> }>;
  constructor(d: number) {
    this.code = new SurfaceCode(d);
    this.errors = new Array<PauliErr>(this.code.n).fill('I');
    this.sides = { X: this.side('X'), Z: this.side('Z') };
  }
  /** Error species X is seen by Z plaquettes and flips the logical Z reading, and the other way round. */
  private side(species: 'X' | 'Z'): { checks: number[]; dem: Dem; dataOf: Map<string, number> } {
    const seenBy = species === 'X' ? 'Z' : 'X';
    const checks = this.code.plaquettes.map((p, i) => (p.type === seenBy ? i : -1)).filter((i) => i >= 0);
    const logical = species === 'X' ? this.code.logicalZ : this.code.logicalX;
    const dataOf = new Map<string, number>();
    const errors = Array.from({ length: this.code.n }, (_, q) => {
      const detectors = checks.map((pi, k) => (this.code.plaquettes[pi].corners.includes(q) ? k : -1)).filter((k) => k >= 0);
      const observables = logical.includes(q) ? [0] : [];
      dataOf.set(`${detectors[0]},${detectors[1] ?? checks.length},${observables.length}`, q);
      return { p: 0.1, detectors, observables };
    });
    return { checks, dem: { detectors: checks.length, observables: 1, errors }, dataOf };
  }
  private hits(species: 'X' | 'Z', q: number): boolean {
    return this.errors[q] === species || this.errors[q] === 'Y';
  }
  decode(species: 'X' | 'Z', decoder: 'mwpm' | 'uf'): SideResult {
    const { checks, dem, dataOf } = this.sides[species];
    const syn = new Uint8Array(checks.length);
    let actual = 0;
    const logical = species === 'X' ? this.code.logicalZ : this.code.logicalX;
    for (let q = 0; q < this.code.n; q++) {
      if (!this.hits(species, q)) continue;
      for (const k of dem.errors[q].detectors) syn[k] ^= 1;
      if (logical.includes(q)) actual ^= 1;
    }
    const dec = decoder === 'mwpm' ? new MwpmDecoder(dem) : new UnionFindDecoder(dem);
    const r: Decoded = dec.decode(syn);
    const check = edgeSyndrome(dec.g, r.edges);
    if (check.some((v, i) => v !== syn[i])) throw new Error('the correction does not explain the syndrome');
    const links = r.edges.map((e) => {
      const g = dec.g.edges[e];
      const data = dataOf.get(`${g.a},${g.b},${g.obs}`)!;
      return { data, a: checks[g.a], b: g.b === dec.g.boundary ? null : checks[g.b] };
    });
    return {
      lit: checks.filter((_, k) => syn[k]),
      correction: links.map((l) => l.data),
      links,
      logicalFlip: (actual ^ r.observables) === 1,
    };
  }
  cycle(q: number): void {
    const next: Record<PauliErr, PauliErr> = { I: 'X', X: 'Z', Z: 'Y', Y: 'I' };
    this.errors[q] = next[this.errors[q]];
  }
  clear(): void { this.errors.fill('I'); }
  scatter(p: number, rng: Rng): void {
    for (let q = 0; q < this.code.n; q++) this.errors[q] = rng.next() < p ? rng.pick(['X', 'Y', 'Z'] as const) : 'I';
  }
}
