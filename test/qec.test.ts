import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Rng } from '../src/core/rng.ts';
import { brutePerfectMatching, maxWeightMatching, minWeightPerfectMatching } from '../src/qec/blossom.ts';
import { CssCode, nullspace, rank, repetitionCode, shorCode, steaneCode, SurfaceCode } from '../src/qec/css.ts';
import { decodingGraph, edgeSyndrome, MwpmDecoder, UnionFindDecoder } from '../src/qec/decode.ts';
import { demFromCircuit, demSampler, mergeErrors, parseDem, printDem, repetitionDem, surfaceDem, surfaceMemoryCircuit, type Dem } from '../src/qec/dem.ts';
import { buildDem, crossing, logicalErrorRate, wilson } from '../src/qec/threshold.ts';
import { Tableau } from '../src/sim/tableau.ts';
import { thresholdSvg } from '../src/view/plot.ts';

test('blossom equals brute force on 40000 random complete graphs, with a tight dual certificate', () => {
  const rng = new Rng(1);
  for (let it = 0; it < 40000; it++) {
    const n = 2 * (1 + rng.int(6));
    const top = rng.pick([2, 4, 10, 100, 100000]);
    const m = new Float64Array(n * n);
    for (let a = 0; a < n; a++) for (let b = 0; b < a; b++) m[a * n + b] = m[b * n + a] = rng.int(top);
    const w = (a: number, b: number): number => m[a * n + b];
    const r = minWeightPerfectMatching(n, w);
    let s = 0;
    for (let a = 0; a < n; a++) {
      assert.equal(r.mate[r.mate[a]], a);
      assert.notEqual(r.mate[a], a);
      if (r.mate[a] > a) s += w(a, r.mate[a]);
    }
    assert.equal(s, r.weight);
    assert.equal(r.weight, brutePerfectMatching(n, w));
    assert.equal(r.dual, r.weight);
  }
});

test('blossom on sparse graphs: 10000 cases with missing edges, and maximum-weight matching', () => {
  const rng = new Rng(2);
  let none = 0;
  for (let it = 0; it < 10000; it++) {
    const n = 2 * (1 + rng.int(5));
    const m = new Float64Array(n * n).fill(Infinity);
    for (let a = 0; a < n; a++) for (let b = 0; b < a; b++) if (rng.next() < 0.4) m[a * n + b] = m[b * n + a] = rng.int(50);
    const w = (a: number, b: number): number => m[a * n + b];
    const best = brutePerfectMatching(n, w);
    if (best === Infinity) {
      none++;
      assert.throws(() => minWeightPerfectMatching(n, w), /no perfect matching/);
    } else assert.equal(minWeightPerfectMatching(n, w).weight, best);
    // Maximum weight, not necessarily perfect: pad with zero-weight edges and reuse the oracle.
    const v = (a: number, b: number): number => (m[a * n + b] === Infinity ? 0 : m[a * n + b]);
    const mw = maxWeightMatching(n, v);
    assert.equal(mw.weight, 1000 * (n / 2) - brutePerfectMatching(n, (a, b) => 1000 - v(a, b)));
    assert.equal(mw.dual, mw.weight);
  }
  assert.ok(none > 100);
});

test('blossom on large graphs is certified by its dual', () => {
  const rng = new Rng(3);
  for (const n of [40, 80, 150]) {
    const m = new Float64Array(n * n);
    for (let a = 0; a < n; a++) for (let b = 0; b < a; b++) m[a * n + b] = m[b * n + a] = rng.int(1000);
    const r = minWeightPerfectMatching(n, (a, b) => m[a * n + b]);
    assert.equal(r.dual, r.weight);
  }
});

test('code parameters', () => {
  assert.deepEqual([steaneCode().k, steaneCode().distance('X'), steaneCode().distance('Z')], [1, 3, 3]);
  assert.deepEqual([shorCode().k, shorCode().distance('X'), shorCode().distance('Z')], [1, 3, 3]);
  assert.deepEqual([repetitionCode(5).k, repetitionCode(5).distance('X'), repetitionCode(5).distance('Z')], [1, 5, 1]);
  for (const d of [2, 3, 4, 5]) {
    const c = new SurfaceCode(d);
    assert.deepEqual([c.n, c.k, c.distance('X'), c.distance('Z')], [d * d, 1, d, d]);
    assert.equal(c.plaquettes.length, d * d - 1);
    // The stated logicals commute with every check and anticommute with each other.
    const over = (a: number[], r: Uint8Array): number => a.reduce((s, q) => s ^ r[q], 0);
    for (const r of c.hx) assert.equal(over(c.logicalZ, r), 0);
    for (const r of c.hz) assert.equal(over(c.logicalX, r), 0);
    assert.equal(c.logicalZ.filter((q) => c.logicalX.includes(q)).length % 2, 1);
  }
  assert.equal(nullspace([new Uint8Array([1, 1, 0])], 3).length, 2);
  assert.equal(rank([new Uint8Array([1, 1]), new Uint8Array([1, 1])]), 1);
  assert.throws(() => new CssCode('bad', 2, [new Uint8Array([1, 0])], [new Uint8Array([1, 0])]), /anticommute/);
});

test('the noiseless memory circuit has deterministic detectors', () => {
  const rng = new Rng(4);
  for (const [d, rounds] of [[2, 2], [3, 3], [4, 2], [5, 2]]) {
    const c = surfaceMemoryCircuit(d, rounds, 0.01);
    const t = new Tableau(c.qubits);
    const m: number[] = [];
    const coin = (): 0 | 1 => (rng.next() < 0.5 ? 1 : 0);
    for (const o of c.ops) {
      if (o.k === 'h') t.h(o.q);
      else if (o.k === 'cx') t.cx(o.c, o.t);
      else if (o.k === 'm') m.push(t.measure(o.q, coin).value);
      else if (o.k === 'r' && t.measure(o.q, coin).value) t.px(o.q);
    }
    for (const s of [...c.detectors, ...c.observables]) assert.equal(s.reduce((a, k) => a ^ m[k], 0), 0);
  }
});

test('fault propagation agrees with tableau simulation of each fault', () => {
  const c = surfaceMemoryCircuit(3, 2, 0.01);
  const rng = new Rng(5);
  const sites = c.ops.map((o, i) => [o, i] as const).filter(([o]) => o.k === 'dep1' || o.k === 'dep2' || o.k === 'xerr');
  const run = (at: number, faults: [number, string][]): { dets: number[]; obs: number[] } => {
    const t = new Tableau(c.qubits);
    const coinRng = new Rng(1);
    const coin = (): 0 | 1 => (coinRng.next() < 0.5 ? 1 : 0);
    const m: number[] = [];
    c.ops.forEach((o, i) => {
      if (i === at) for (const [q, p] of faults) {
        if (p !== 'Z') t.px(q);
        if (p !== 'X') t.pz(q);
      }
      if (o.k === 'h') t.h(o.q);
      else if (o.k === 'cx') t.cx(o.c, o.t);
      else if (o.k === 'm') m.push(t.measure(o.q, coin).value);
      else if (o.k === 'r' && t.measure(o.q, coin).value) t.px(o.q);
    });
    const par = (s: number[][]): number[] => s.flatMap((x, k) => (x.reduce((a, j) => a ^ m[j], 0) ? [k] : []));
    return { dets: par(c.detectors), obs: par(c.observables) };
  };
  const dem = demFromCircuit(c);
  const known = new Set(dem.errors.map((e) => e.detectors.join() + '|' + e.observables.join()));
  for (let it = 0; it < 250; it++) {
    const [o, i] = rng.pick(sites);
    const P = ['X', 'Y', 'Z'];
    const faults: [number, string][] = o.k === 'xerr' ? [[o.q, 'X']] : o.k === 'dep1' ? [[o.q, rng.pick(P)]] : o.k === 'dep2' ? ([[o.a, rng.pick(P)], [o.b, rng.pick(P)]] as [number, string][]).slice(0, 1 + rng.int(2)) : [];
    const r = run(i, faults);
    if (r.dets.length || r.obs.length) assert.ok(known.has(r.dets.join() + '|' + r.obs.join()), `fault ${JSON.stringify(faults)} at ${i} gives ${JSON.stringify(r)}`);
  }
});

test('circuit-level models are graph-like and no single fault defeats distance 3', () => {
  for (const d of [3, 5]) {
    const dem = buildDem({ code: 'surface', d, rounds: d, p: 0.001, noise: 'circuit' });
    for (const e of dem.errors) assert.ok(e.detectors.length >= 1 && e.detectors.length <= 2, JSON.stringify(e));
  }
  for (const dem of [surfaceDem(3, 1, 0.05, 0), surfaceDem(3, 3, 0.02, 0.02), buildDem({ code: 'surface', d: 3, rounds: 3, p: 0.001, noise: 'circuit' }), repetitionDem(5, 3, 0.02, 0.02)]) {
    const m = new MwpmDecoder(dem);
    const u = new UnionFindDecoder(dem);
    for (const e of dem.errors) {
      const s = new Uint8Array(dem.detectors);
      for (const x of e.detectors) s[x] ^= 1;
      const want = e.observables.includes(0) ? 1 : 0;
      assert.equal(m.decode(s).observables, want, 'mwpm');
      assert.equal(u.decode(s).observables, want, 'uf');
    }
  }
});

/** Exhaustive minimum-weight explanation of a syndrome over subsets of edges. */
function bruteDecode(dem: Dem, syn: Uint8Array): number {
  const g = decodingGraph(dem);
  const masks = g.edges.map((e) => (e.a === g.boundary ? 0 : 1 << e.a) ^ (e.b === g.boundary ? 0 : 1 << e.b));
  const N = 1 << dem.detectors;
  let dist = new Float64Array(N).fill(Infinity);
  dist[0] = 0;
  g.edges.forEach((e, i) => {
    const next = dist.slice();
    for (let s = 0; s < N; s++) next[s] = Math.min(dist[s], dist[s ^ masks[i]] + e.w);
    dist = next;
  });
  let t = 0;
  syn.forEach((v, i) => v && (t |= 1 << i));
  return dist[t] / 1024;
}

test('the matching decoder finds the minimum weight on every syndrome of small codes', () => {
  const rng = new Rng(6);
  const dems = [surfaceDem(3, 1, 0.1, 0), repetitionDem(4, 3, 0.07, 0.03), surfaceDem(3, 2, 0.04, 0.09)];
  for (const base of dems) {
    // Random probabilities make every weight different.
    const dem: Dem = { ...base, errors: mergeErrors(base.errors.map((e) => ({ ...e, p: 0.01 + 0.3 * rng.next() }))) };
    const m = new MwpmDecoder(dem);
    const u = new UnionFindDecoder(dem);
    for (let s = 0; s < 2 ** dem.detectors; s++) {
      const syn = Uint8Array.from({ length: dem.detectors }, (_, i) => (s >> i) & 1);
      const r = m.decode(syn);
      assert.deepEqual(edgeSyndrome(m.g, r.edges), syn);
      assert.ok(Math.abs(r.weight - bruteDecode(dem, syn)) < 1e-9, `${s}`);
      const f = u.decode(syn);
      assert.deepEqual(edgeSyndrome(u.g, f.edges), syn);
      assert.ok(f.weight >= r.weight - 1e-9);
    }
  }
});

test('union-find always explains the syndrome on 3000 random large cases', () => {
  const rng = new Rng(7);
  const dem = surfaceDem(7, 5, 0.04, 0.04);
  const u = new UnionFindDecoder(dem);
  const sample = demSampler(dem);
  for (let it = 0; it < 3000; it++) {
    const s = sample(rng);
    assert.deepEqual(edgeSyndrome(u.g, u.decode(s.syndrome).edges), s.syndrome);
  }
});

test('the sampler has the right rates', () => {
  const dem: Dem = { detectors: 2, observables: 1, errors: [{ p: 0.1, detectors: [0], observables: [] }, { p: 0.1, detectors: [0, 1], observables: [0] }, { p: 0.3, detectors: [1], observables: [] }] };
  const draw = demSampler(dem);
  const rng = new Rng(8);
  const seen = [0, 0, 0];
  const N = 100000;
  for (let i = 0; i < N; i++) {
    const s = draw(rng);
    seen[0] += s.syndrome[0];
    seen[1] += s.syndrome[1];
    seen[2] += s.observables;
  }
  [0.18, 0.34, 0.1].forEach((p, k) => assert.ok(Math.abs(seen[k] / N - p) < 0.006, `${seen[k] / N}`));
});

test('distance suppresses errors below threshold and not above', () => {
  const at = (d: number, p: number): number => logicalErrorRate({ code: 'surface', d, rounds: 1, p, noise: 'capacity' }, 4000, 'mwpm', 5).rate;
  assert.ok(at(7, 0.04) < at(3, 0.04) / 2);
  assert.ok(at(7, 0.16) > at(3, 0.16));
  // Repetition code under bit flips has an exact answer: majority vote.
  const d = 5;
  const p = 0.2;
  let exact = 0;
  for (let k = 3; k <= 5; k++) exact += [1, 5, 10, 10, 5, 1][k] * p ** k * (1 - p) ** (5 - k);
  const r = logicalErrorRate({ code: 'repetition', d, rounds: 1, p, noise: 'capacity' }, 40000, 'mwpm', 6);
  assert.ok(Math.abs(r.rate - exact) < 4 * Math.sqrt((exact * (1 - exact)) / r.shots), `${r.rate} against ${exact}`);
  const uf = logicalErrorRate({ code: 'repetition', d, rounds: 1, p, noise: 'capacity' }, 40000, 'uf', 6);
  assert.ok(Math.abs(uf.rate - exact) < 4 * Math.sqrt((exact * (1 - exact)) / uf.shots));
});

test('statistics, crossing and text formats', () => {
  const [lo, hi] = wilson(0, 100);
  assert.ok(lo === 0 && Math.abs(hi - 0.03699) < 1e-4);
  const [a, b] = wilson(50, 100);
  assert.ok(Math.abs(a - 0.4038) < 1e-3 && Math.abs(b - 0.5962) < 1e-3);
  const pt = (d: number, p: number, rate: number) => ({ d, p, shots: 1000, failures: 1, rate, low: rate / 2, high: rate * 2, decoder: 'mwpm' as const });
  const x = crossing([pt(3, 0.1, 0.1), pt(3, 0.2, 0.2), pt(5, 0.1, 0.05), pt(5, 0.2, 0.4)]);
  assert.ok(x !== null && Math.abs(x - Math.sqrt(0.02)) < 1e-9);
  assert.equal(crossing([pt(3, 0.1, 0.1), pt(5, 0.1, 0.05)]), null);
  assert.match(thresholdSvg([pt(3, 0.1, 0.1), pt(3, 0.2, 0.3)], 'x'), /^<svg[^]*<\/svg>\n$/);
  const dem = surfaceDem(3, 2, 0.01, 0.02);
  const again = parseDem(printDem(dem));
  assert.deepEqual(again, dem);
  assert.throws(() => parseDem('error(2) D0'), /line 1: probability/);
  assert.throws(() => parseDem('\nwat D0'), /line 2: cannot read/);
  assert.throws(() => parseDem('error(0.1) Q0'), /unknown target/);
  assert.throws(() => parseDem('error(0.1)'), /at least one target/);
});

test('union-find stays close to exact matching', () => {
  const at = (dec: 'mwpm' | 'uf'): number => logicalErrorRate({ code: 'surface', d: 7, rounds: 1, p: 0.05, noise: 'capacity' }, 6000, dec, 9).rate;
  const m = at('mwpm');
  const u = at('uf');
  assert.ok(u < 2 * m + 0.004, `${u} against ${m}`);
});

test('Z faults spread through CNOT to an X check', () => {
  const round = [{ k: 'r', q: 1 }, { k: 'h', q: 1 }, { k: 'cx', c: 1, t: 0 }, { k: 'h', q: 1 }, { k: 'm', q: 1 }] as const;
  const dem = demFromCircuit({ qubits: 2, ops: [{ k: 'r', q: 0 }, ...round, { k: 'dep1', q: 0, p: 0.3 }, ...round], detectors: [[0, 1]], observables: [] });
  // Y and Z flip the check, X does not: 0.1 and 0.1 combine to 0.18.
  assert.equal(dem.errors.length, 1);
  assert.ok(Math.abs(dem.errors[0].p - 0.18) < 1e-12);
});

test('odd error models: zero probability, repeated targets, many observables, unexplained syndromes', () => {
  assert.throws(() => parseDem('error(0.1) D0 L32'), /too large/);
  assert.equal(new MwpmDecoder(parseDem('error(0.1) D0 L31')).decode([1]).observables >>> 31, 1);
  // Flipping D0 twice is not flipping it, so this mechanism joins D1 to the boundary.
  assert.deepEqual(parseDem('error(0.1) D0 D0 D1 L0').errors, [{ p: 0.1, detectors: [1], observables: [0] }]);
  for (const D of [MwpmDecoder, UnionFindDecoder]) {
    const zero = new D(parseDem('error(0) D0\nerror(0.1) D0 D1\nerror(0.1) D1'));
    assert.ok(zero.g.edges.every((e) => Number.isFinite(e.w)));
    assert.ok(Math.abs(zero.decode([1, 0]).weight - 2 * Math.log(9)) < 2e-3);
    assert.throws(() => new D(parseDem('error(0.1) D0 D1')).decode([1, 0]), /perfect matching|explains/);
  }
});
