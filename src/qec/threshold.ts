import { Rng } from '../core/rng.ts';
import { demFromCircuit, demSampler, repetitionDem, surfaceDem, surfaceMemoryCircuit, type Dem } from './dem.ts';
import { MwpmDecoder, UnionFindDecoder } from './decode.ts';

export type NoiseKind = 'capacity' | 'phenomenological' | 'circuit';
export interface Experiment { code: 'repetition' | 'surface'; d: number; rounds: number; p: number; noise: NoiseKind }

export function buildDem(e: Experiment): Dem {
  if (!Number.isInteger(e.d) || e.d < 2 || e.d > 25) throw new Error('distance must be an integer from 2 to 25');
  if (!(e.p > 0 && e.p < 0.5)) throw new Error('error rate must be between 0 and 0.5');
  if (e.noise === 'circuit') {
    if (e.code !== 'surface') throw new Error('circuit noise is implemented for the surface code');
    return demFromCircuit(surfaceMemoryCircuit(e.d, e.rounds, e.p));
  }
  const q = e.noise === 'phenomenological' ? e.p : 0;
  const rounds = e.noise === 'capacity' ? 1 : e.rounds;
  return e.code === 'surface' ? surfaceDem(e.d, rounds, e.p, q) : repetitionDem(e.d, rounds, e.p, q);
}

/** Wilson score interval at 95 percent. */
export function wilson(failures: number, shots: number): [number, number] {
  const z = 1.959964;
  const p = failures / shots;
  const c = (p + (z * z) / (2 * shots)) / (1 + (z * z) / shots);
  const h = (z / (1 + (z * z) / shots)) * Math.sqrt((p * (1 - p)) / shots + (z * z) / (4 * shots * shots));
  return [Math.max(0, c - h), Math.min(1, c + h)];
}

export interface Point { d: number; p: number; shots: number; failures: number; rate: number; low: number; high: number; decoder: 'mwpm' | 'uf' }

export function logicalErrorRate(e: Experiment, shots: number, decoder: 'mwpm' | 'uf', seed = 1): Point {
  const dem = buildDem(e);
  const dec = decoder === 'mwpm' ? new MwpmDecoder(dem) : new UnionFindDecoder(dem);
  const sample = demSampler(dem);
  const rng = new Rng(seed);
  let failures = 0;
  for (let i = 0; i < shots; i++) {
    const s = sample(rng);
    if (dec.decode(s.syndrome).observables !== s.observables) failures++;
  }
  const [low, high] = wilson(failures, shots);
  return { d: e.d, p: e.p, shots, failures, rate: failures / shots, low, high, decoder };
}

/** Where the two largest distances cross, by log-linear interpolation; null if they do not cross in range. */
export function crossing(points: readonly Point[]): number | null {
  const ds = [...new Set(points.map((x) => x.d))].sort((a, b) => a - b);
  if (ds.length < 2) return null;
  const [a, b] = ds.slice(-2);
  const series = (d: number): Point[] => points.filter((x) => x.d === d && x.failures > 0).sort((x, y) => x.p - y.p);
  const A = series(a);
  const B = series(b);
  const diff = A.map((x) => {
    const y = B.find((t) => t.p === x.p);
    return y ? { p: x.p, v: Math.log(y.rate / x.rate) } : null;
  }).filter((x) => x !== null);
  for (let i = 1; i < diff.length; i++)
    if (diff[i - 1].v < 0 && diff[i].v >= 0) {
      const t = diff[i - 1].v / (diff[i - 1].v - diff[i].v);
      return Math.exp(Math.log(diff[i - 1].p) * (1 - t) + Math.log(diff[i].p) * t);
    }
  return null;
}
