import type { Rng } from '../core/rng.ts';
import { SurfaceCode } from './css.ts';

/** One independent error mechanism: with probability p it flips the listed detectors and observables. */
export interface DemError { p: number; detectors: number[]; observables: number[] }
export interface Dem { detectors: number; observables: number; errors: DemError[] }

/** Merge mechanisms with identical symptoms: p = p1(1-p2) + p2(1-p1). */
export function mergeErrors(errors: Iterable<DemError>): DemError[] {
  const by = new Map<string, DemError>();
  for (const e of errors) {
    if (e.p <= 0 || (e.detectors.length === 0 && e.observables.length === 0)) continue;
    const k = e.detectors.join(',') + '|' + e.observables.join(',');
    const o = by.get(k);
    if (o) o.p = o.p * (1 - e.p) + e.p * (1 - o.p);
    else by.set(k, { ...e });
  }
  return [...by.values()];
}

/** Text form, one line per mechanism: `error(0.01) D0 D3 L0`. */
export function printDem(d: Dem): string {
  return d.errors.map((e) => `error(${e.p}) ${[...e.detectors.map((x) => 'D' + x), ...e.observables.map((x) => 'L' + x)].join(' ')}`).join('\n') + '\n';
}
/** Sorted indices that occur an odd number of times: flipping twice is not flipping. */
function odd(list: readonly number[]): number[] {
  const s = new Set<number>();
  for (const v of list) if (!s.delete(v)) s.add(v);
  return [...s].sort((a, b) => a - b);
}
export function parseDem(text: string): Dem {
  const errors: DemError[] = [];
  let nd = 0;
  let no = 0;
  text.split('\n').forEach((raw, i) => {
    const line = raw.replace(/#.*/, '').trim();
    if (!line) return;
    const fail = (m: string): never => {
      throw new Error(`line ${i + 1}: ${m}`);
    };
    const head = /^(?:error\(([^)]*)\)|detector(?:\([^)]*\))?|logical_observable)(?=\s|$)/.exec(line);
    if (!head) return fail(`cannot read ${JSON.stringify(line)}`);
    const isErr = line.startsWith('error');
    const p = isErr ? Number(head[1]) : 0;
    if (isErr && !(p >= 0 && p <= 0.5)) fail('probability must be between 0 and 0.5');
    const dets: number[] = [];
    const obs: number[] = [];
    for (const t of line.slice(head[0].length).trim().split(/\s+/).filter(Boolean)) {
      const k = /^([DL])(\d+)$/.exec(t);
      if (!k) fail(`unknown target ${t}`);
      const v = Number(k![2]);
      // Observables are packed into the bits of one 32-bit integer.
      if (v > (k![1] === 'D' ? 1_000_000 : 31)) fail(`index ${v} is too large`);
      if (k![1] === 'D') {
        dets.push(v);
        nd = Math.max(nd, v + 1);
      } else {
        obs.push(v);
        no = Math.max(no, v + 1);
      }
    }
    if (isErr) {
      if (!dets.length && !obs.length) fail('an error needs at least one target');
      errors.push({ p, detectors: odd(dets), observables: odd(obs) });
    }
  });
  return { detectors: nd, observables: no, errors };
}

export interface Shot { syndrome: Uint8Array; observables: number }
/** Sample mechanisms independently, skipping geometrically inside groups of equal probability. */
export function demSampler(d: Dem): (rng: Rng) => Shot {
  const groups = new Map<number, DemError[]>();
  for (const e of d.errors) {
    if (e.p <= 0) continue;
    const g = groups.get(e.p);
    if (g) g.push(e);
    else groups.set(e.p, [e]);
  }
  return (rng) => {
    const syndrome = new Uint8Array(d.detectors);
    let observables = 0;
    for (const [p, es] of groups) {
      const l = Math.log(1 - p);
      for (let i = Math.floor(Math.log(1 - rng.next()) / l); i < es.length; i += 1 + Math.floor(Math.log(1 - rng.next()) / l)) {
        for (const x of es[i].detectors) syndrome[x] ^= 1;
        for (const o of es[i].observables) observables ^= 1 << o;
      }
    }
    return { syndrome, observables };
  };
}

/** Independent flips on d bits, seen by `rounds` noisy parity measurements plus a final perfect one. */
export function repetitionDem(d: number, rounds: number, p: number, q: number): Dem {
  return phenomenological(d - 1, d, (b) => [b - 1, b].filter((s) => s >= 0 && s < d - 1), (b) => b === 0, rounds, p, q);
}
/** Surface code under X errors only, with perfect (rounds = 1, q = 0) or noisy syndrome measurement. */
export function surfaceDem(d: number, rounds: number, p: number, q: number): Dem {
  const code = new SurfaceCode(d);
  const checks: number[][] = Array.from({ length: code.n }, () => []);
  code.hz.forEach((r, i) => r.forEach((v, b) => v && checks[b].push(i)));
  return phenomenological(code.hz.length, code.n, (b) => checks[b], (b) => code.logicalZ.includes(b), rounds, p, q);
}
function phenomenological(checks: number, bits: number, touch: (b: number) => number[], logical: (b: number) => boolean, rounds: number, p: number, q: number): Dem {
  const layers = q > 0 ? rounds + 1 : rounds;
  const errors: DemError[] = [];
  for (let t = 0; t < (q > 0 ? rounds : layers); t++) {
    for (let b = 0; b < bits; b++) errors.push({ p, detectors: touch(b).map((c) => t * checks + c), observables: logical(b) ? [0] : [] });
    if (q > 0) for (let c = 0; c < checks; c++) errors.push({ p: q, detectors: [t * checks + c, (t + 1) * checks + c], observables: [] });
  }
  return { detectors: layers * checks, observables: 1, errors: mergeErrors(errors) };
}

/** Instructions of a noisy Clifford circuit, used to derive detector error models. */
export type NoisyOp =
  | { k: 'h'; q: number } | { k: 'cx'; c: number; t: number } | { k: 'r'; q: number } | { k: 'm'; q: number }
  | { k: 'dep1'; q: number; p: number } | { k: 'dep2'; a: number; b: number; p: number } | { k: 'xerr'; q: number; p: number };
export interface NoisyCircuit { qubits: number; ops: NoisyOp[]; detectors: number[][]; observables: number[][] }

/** Push every elementary fault through the circuit as a Pauli frame and record what it flips. */
export function demFromCircuit(c: NoisyCircuit): Dem {
  const detOf: number[][] = [];
  const obsOf: number[][] = [];
  c.detectors.forEach((ms, d) => ms.forEach((m) => (detOf[m] ??= []).push(d)));
  c.observables.forEach((ms, o) => ms.forEach((m) => (obsOf[m] ??= []).push(o)));
  const measBefore: number[] = [];
  let count = 0;
  for (const o of c.ops) {
    measBefore.push(count);
    if (o.k === 'm') count++;
  }
  const x = new Uint8Array(c.qubits);
  const z = new Uint8Array(c.qubits);
  const propagate = (start: number, faults: [number, 'X' | 'Y' | 'Z'][], p: number): DemError => {
    x.fill(0);
    z.fill(0);
    for (const [q, P] of faults) {
      if (P !== 'Z') x[q] = 1;
      if (P !== 'X') z[q] = 1;
    }
    let m = measBefore[start];
    const dets = new Set<number>();
    const obs = new Set<number>();
    const toggle = (s: Set<number>, v: number): void => void (s.delete(v) || s.add(v));
    for (let i = start; i < c.ops.length; i++) {
      const o = c.ops[i];
      if (o.k === 'h') [x[o.q], z[o.q]] = [z[o.q], x[o.q]];
      else if (o.k === 'cx') {
        x[o.t] ^= x[o.c];
        z[o.c] ^= z[o.t];
      } else if (o.k === 'r') x[o.q] = z[o.q] = 0;
      else if (o.k === 'm') {
        if (x[o.q]) {
          for (const d of detOf[m] ?? []) toggle(dets, d);
          for (const d of obsOf[m] ?? []) toggle(obs, d);
        }
        z[o.q] = 0;
        m++;
      }
    }
    return { p, detectors: [...dets].sort((a, b) => a - b), observables: [...obs].sort((a, b) => a - b) };
  };
  const errors: DemError[] = [];
  const P = ['X', 'Y', 'Z'] as const;
  c.ops.forEach((o, i) => {
    if (o.k === 'xerr') errors.push(propagate(i, [[o.q, 'X']], o.p));
    if (o.k === 'dep1') for (const a of P) errors.push(propagate(i, [[o.q, a]], o.p / 3));
    if (o.k === 'dep2')
      for (const a of ['I', ...P] as const)
        for (const b of ['I', ...P] as const) {
          if (a === 'I' && b === 'I') continue;
          const f: [number, 'X' | 'Y' | 'Z'][] = [];
          if (a !== 'I') f.push([o.a, a]);
          if (b !== 'I') f.push([o.b, b]);
          errors.push(propagate(i, f, o.p / 15));
        }
  });
  return { detectors: c.detectors.length, observables: c.observables.length, errors: mergeErrors(errors) };
}

/** Z-basis memory experiment on the rotated surface code with depolarizing noise after every gate, flipped
 *  resets and flipped measurements. Only Z-type detectors are kept. Idle qubits are noiseless. */
export function surfaceMemoryCircuit(d: number, rounds: number, p: number): NoisyCircuit {
  const code = new SurfaceCode(d);
  const n = code.n;
  const ops: NoisyOp[] = [];
  const anc = code.plaquettes.map((_, i) => n + i);
  const reset = (q: number): void => void ops.push({ k: 'r', q }, { k: 'xerr', q, p });
  const meas = (q: number): void => void ops.push({ k: 'xerr', q, p }, { k: 'm', q });
  for (let q = 0; q < n; q++) reset(q);
  const detectors: number[][] = [];
  let m = 0;
  const prev: number[] = [];
  for (let t = 0; t < rounds; t++) {
    code.plaquettes.forEach((_, i) => reset(anc[i]));
    const had = (): void => code.plaquettes.forEach((pl, i) => {
      if (pl.type === 'X') ops.push({ k: 'h', q: anc[i] }, { k: 'dep1', q: anc[i], p });
    });
    had();
    // X checks sweep row by row and Z checks column by column, so hook errors lie across the logical they threaten.
    const order = { X: [0, 1, 2, 3], Z: [0, 2, 1, 3] };
    for (let s = 0; s < 4; s++)
      code.plaquettes.forEach((pl, i) => {
        const q = pl.corners[order[pl.type][s]];
        if (q < 0) return;
        const [c, tt] = pl.type === 'X' ? [anc[i], q] : [q, anc[i]];
        ops.push({ k: 'cx', c, t: tt }, { k: 'dep2', a: c, b: tt, p });
      });
    had();
    code.plaquettes.forEach((pl, i) => {
      meas(anc[i]);
      if (pl.type === 'Z') {
        detectors.push(t === 0 ? [m] : [m, prev[i]]);
        prev[i] = m;
      }
      m++;
    });
  }
  const data: number[] = [];
  for (let q = 0; q < n; q++) {
    meas(q);
    data.push(m++);
  }
  code.plaquettes.forEach((pl, i) => {
    if (pl.type === 'Z') detectors.push([prev[i], ...pl.corners.filter((q) => q >= 0).map((q) => data[q])]);
  });
  return { qubits: n + anc.length, ops, detectors, observables: [code.logicalZ.map((q) => data[q])] };
}
