import assert from 'node:assert/strict';
import { test } from 'node:test';
import { synthClifford, tableauOf } from '../src/compile/clifford.ts';
import { checkEquivalence } from '../src/compile/equivalence.ts';
import { exactSynth, gridsynth } from '../src/compile/gridsynth.ts';
import { canonicalGate, cnotCost, kak, kakMatrix, splitKron, synth2 } from '../src/compile/kak.ts';
import { synth1 } from '../src/compile/onequbit.ts';
import { mcx } from '../src/compile/multicontrol.ts';
import { peephole, resynthBlocks, toZsx } from '../src/compile/peephole.ts';
import { certifySegments, compile, toCliffordT, type CompileOptions } from '../src/compile/pipeline.ts';
import { qsd, qsdCnotBound } from '../src/compile/qsd.ts';
import { isPrime, solveNorm, sqrtMod, z2, zw, type Z2, type Zw } from '../src/compile/ring.ts';
import { device, parseDevice, respects, route, unroute } from '../src/compile/route.ts';
import { Circuit } from '../src/core/circuit.ts';
import { gateMatrix } from '../src/core/gates.ts';
import { randomUnitary } from '../src/core/linalg.ts';
import { Mat } from '../src/core/matrix.ts';
import { Rng } from '../src/core/rng.ts';
import { parseQasm } from '../src/qasm/elaborate.ts';
import { blockUnitary, circuitUnitary } from '../src/sim/statevector.ts';
import { runDensity } from '../src/sim/density.ts';
import { randomCircuit, randomCliffordT } from './util.ts';

test('KAK reconstructs 3000 unitaries with canonical coordinates', () => {
  const rng = new Rng(1);
  for (let it = 0; it < 3000; it++) {
    let u: Mat;
    const local = (): Mat => randomUnitary(2, rng).kron(randomUnitary(2, rng));
    const pick = (): number => (rng.int(5) * Math.PI) / 8;
    if (it % 3 === 0) u = randomUnitary(4, rng);
    else if (it % 3 === 1) u = local().mul(canonicalGate(pick(), pick(), pick())).mul(local());
    else u = local();
    const k = kak(u);
    assert.ok(kakMatrix(k).maxDiff(u) < 1e-10);
    const e = 1e-9;
    assert.ok(k.x <= Math.PI / 4 + e && k.x >= k.y - e && k.y >= Math.abs(k.z) - e, `${k.x} ${k.y} ${k.z}`);
    const g = synth2(u, [0, 1]);
    assert.ok(blockUnitary(g, [0, 1]).matrix!.maxDiff(u) < 1e-9);
    assert.equal(g.filter((x) => x.controls.length).length, cnotCost(k));
    if (it % 3 === 0) assert.equal(cnotCost(k), 3);
    if (it % 3 === 2) assert.equal(cnotCost(k), 0);
  }
});

test('CNOT counts of named gates are minimal', () => {
  const cost = (m: Mat): number => cnotCost(kak(m));
  assert.equal(cost(gateMatrix('swap', [])), 3);
  assert.equal(cost(gateMatrix('iswap', [])), 2);
  assert.equal(cost(gateMatrix('rzz', [0.3])), 2);
  assert.equal(cost(gateMatrix('rzz', [Math.PI / 2])), 1);
  assert.equal(cost(Mat.id(4)), 0);
  const s = splitKron(gateMatrix('h', []).kron(gateMatrix('t', [])));
  assert.ok(s.hi.kron(s.lo).maxDiff(gateMatrix('h', []).kron(gateMatrix('t', []))) < 1e-14);
});

test('quantum Shannon decomposition', () => {
  const rng = new Rng(2);
  for (let n = 1; n <= 5; n++)
    for (let it = 0; it < (n < 5 ? 10 : 2); it++) {
      const u = it === 1 ? Mat.id(2 ** n) : randomUnitary(2 ** n, rng);
      const qs = rng.shuffle([...Array(n).keys()]);
      const g = qsd(u, qs);
      assert.ok(blockUnitary(g, qs).matrix!.maxDiff(u) < 1e-9);
      assert.ok(g.filter((x) => x.controls.length).length <= qsdCnotBound(n));
    }
});

test('multi-controlled X with every number of borrowed qubits', () => {
  for (let k = 0; k <= 5; k++)
    for (let d = 0; d <= 4 && k + 1 + d <= 8; d++) {
      const n = k + 1 + d;
      const cs = [...Array(k).keys()];
      const c = new Circuit(n, 0, mcx(cs, k, [...Array(d).keys()].map((i) => k + 1 + i)));
      const want = new Circuit(n).add('x', [k], [], cs);
      assert.ok(circuitUnitary(c).maxDiff(circuitUnitary(want)) < 1e-9, `${k} controls, ${d} borrowed`);
    }
});

test('Clifford synthesis round-trips 400 tableaus up to 30 qubits', () => {
  const rng = new Rng(3);
  for (let it = 0; it < 400; it++) {
    const n = 1 + rng.int(it % 10 === 0 ? 30 : 6);
    const c = randomCliffordT(n, 60, 0, rng);
    const t = tableauOf(c.gates(), n);
    assert.ok(tableauOf(synthClifford(t), n).equals(t));
  }
});

test('ring arithmetic: primes, square roots, norm equations', () => {
  const primes = [2, 3, 5, 7, 11, 13, 101, 7919, 1000003].map(BigInt);
  for (const p of primes) assert.ok(isPrime(p));
  for (const c of [1n, 4n, 561n, 3215031751n, 341550071728321n]) assert.ok(!isPrime(c));
  for (const p of [3n, 17n, 41n, 1000003n, 999983n]) for (let a = 1n; a < 30n; a++) {
    const r = sqrtMod(a, p);
    if (r !== null) assert.equal((r * r) % p, a % p);
  }
  const rng = new Rng(4);
  let solved = 0;
  for (let it = 0; it < 500; it++) {
    const r = (): bigint => BigInt(rng.int(41) - 20);
    const t: Zw = [r(), r(), r(), r()];
    const xi: Z2 = zw.abs2(t);
    const s = solveNorm(xi);
    if (s) {
      assert.deepEqual(zw.abs2(s), xi);
      solved++;
    }
  }
  assert.ok(solved > 450, `${solved} of 500 solvable norms were solved`);
  assert.equal(solveNorm([-1n, 0n]), null);
  assert.equal(solveNorm([7n, 0n]) === null || z2.norm(zw.abs2(solveNorm([7n, 0n])!)) === 49n, true);
});

const word = (gates: readonly ('h' | 't' | 's' | 'x')[], phase8: number): Mat => {
  let m = Mat.id(2);
  for (const g of gates) m = gateMatrix(g, []).mul(m);
  const a = (phase8 * Math.PI) / 4;
  return m.scale(Math.cos(a), Math.sin(a));
};

test('exact synthesis inverts random Clifford+T words', () => {
  const rng = new Rng(5);
  for (let it = 0; it < 100; it++) {
    // Build a special-unitary column exactly from a random word in H T^j.
    let u: Zw = [1n, 0n, 0n, 0n];
    let t: Zw = [0n, 0n, 0n, 0n];
    const len = 1 + rng.int(20);
    for (let k = 0; k < len; k++) {
      const r = zw.timesOmega(t, rng.int(8));
      [u, t] = [zw.add(u, r), zw.sub(u, r)];
    }
    const w = exactSynth(u, t, len);
    const m = word(w.gates, w.phase8);
    const f = 2 ** (-len / 2);
    const a = zw.toComplex(u);
    const b = zw.toComplex(t);
    assert.ok(Math.hypot(m.get(0, 0)[0] - a[0] * f, m.get(0, 0)[1] - a[1] * f) < 1e-10);
    assert.ok(Math.hypot(m.get(1, 0)[0] - b[0] * f, m.get(1, 0)[1] - b[1] * f) < 1e-10);
    assert.ok(Math.hypot(m.get(1, 1)[0] - a[0] * f, m.get(1, 1)[1] + a[1] * f) < 1e-10, 'determinant one');
  }
});

test('Rz approximation meets its precision with near-optimal T count', () => {
  const rng = new Rng(6);
  for (const eps of [0.3, 1e-1, 1e-2, 1e-3, 1e-5, 1e-7, 1e-9]) {
    let total = 0;
    for (let k = 0; k < 8; k++) {
      const a = rng.next() * 4 * Math.PI - 2 * Math.PI;
      const r = gridsynth(a, eps);
      const d = word(r.gates, r.phase8).maxDiff(gateMatrix('rz', [a]));
      assert.ok(r.error <= eps * (1 + 1e-9) && d <= r.error + 1e-12, `${d} against ${eps}`);
      assert.equal(r.gates.filter((g) => g === 't').length, r.tCount);
      total += r.tCount;
    }
    if (eps < 0.01) assert.ok(total / 8 < 3 * Math.log2(1 / eps) + 12, `${total / 8} T gates at ${eps}`);
  }
  assert.equal(gridsynth(Math.PI / 4, 1e-10).tCount, 1);
  assert.equal(gridsynth(Math.PI / 2, 1e-10).tCount, 0);
  // Just outside a multiple of pi/4, where the lattice is nearly degenerate.
  for (const a of [1e-9, Math.PI / 4 + 3e-10, Math.PI + 1e-8]) {
    const r = gridsynth(a, 1e-10);
    assert.ok(r.error <= 1e-10 && word(r.gates, r.phase8).maxDiff(gateMatrix('rz', [a])) < 1e-10 + 1e-12);
  }
  const fine = gridsynth(0.1, 1e-25);
  assert.ok(fine.error <= 1e-25 && fine.tCount < 270);
  assert.throws(() => gridsynth(1, 0), /precision/);
});

test('gate-list passes keep the operator on 400 random circuits', () => {
  const rng = new Rng(7);
  for (let it = 0; it < 400; it++) {
    const n = 1 + rng.int(4);
    const c = randomCircuit(n, 25, rng);
    const u = circuitUnitary(c);
    const p = c.like(peephole(c.gates()));
    assert.ok(circuitUnitary(p).maxDiff(u) < 1e-10, 'peephole');
    assert.ok(p.ops.length <= c.ops.length + 1);
    const two = c.like(c.gates().filter((g) => g.targets.length + g.controls.length <= 2));
    assert.ok(circuitUnitary(two.like(resynthBlocks(two.gates()))).maxDiff(circuitUnitary(two)) < 1e-9, 'blocks');
    assert.ok(circuitUnitary(c.like(toZsx(c.gates(), 'cz'))).maxDiff(u) < 1e-10, 'zsx');
  }
});

test('peephole finds the cancellations it should', () => {
  const p = (s: string): number => peephole(parseQasm(`OPENQASM 3.0; include "stdgates.inc"; qubit[3] q; ${s}`).gates()).filter((g) => g.name !== 'gphase').length;
  assert.equal(p('h q[0]; h q[0];'), 0);
  assert.equal(p('cx q[0], q[1]; t q[0]; cx q[0], q[1]; tdg q[0];'), 0);
  assert.equal(p('cx q[0], q[1]; x q[1]; cx q[0], q[1]; x q[1];'), 0);
  assert.equal(p('cz q[0], q[1]; rz(0.2) q[1]; cz q[1], q[0]; rz(-0.2) q[1];'), 0);
  assert.equal(p('rx(0.2) q[0]; rx(0.3) q[0];'), 1);
  assert.equal(p('cx q[0], q[1]; h q[1]; cx q[0], q[1];'), 3);
  assert.equal(p('ccx q[0], q[1], q[2]; ccx q[1], q[0], q[2];'), 0);
});

test('Clifford+T translation stays inside its error bound', () => {
  const rng = new Rng(8);
  for (let it = 0; it < 12; it++) {
    const c = randomCircuit(2, 5, rng);
    const low = compile(c, { level: 0, certify: false }).circuit;
    const r = toCliffordT(low.gates(), 1e-4);
    assert.ok(circuitUnitary(c.like(r.gates)).maxDiffPhase(circuitUnitary(c)) <= r.bound + 1e-9);
    assert.ok(r.gates.every((g) => ['h', 's', 'sdg', 't', 'tdg', 'x', 'y', 'z', 'sx', 'sxdg', 'gphase'].includes(g.name)), [...new Set(r.gates.map((g) => g.name))].join());
  }
});

test('equivalence checking: no false positives or negatives on 400 pairs', () => {
  const rng = new Rng(9);
  const methods = new Set<string>();
  for (let it = 0; it < 400; it++) {
    const n = 1 + rng.int(4);
    const c = it % 4 === 0 ? randomCliffordT(n, 25, 0, rng) : it % 4 === 1 ? randomCliffordT(n, 25, 8, rng) : randomCircuit(n, 12, rng);
    const good = compile(c, { level: rng.pick([0, 1, 2, 3]), certify: false }).circuit;
    const v = checkEquivalence(c, good);
    methods.add(v.method);
    assert.equal(v.equal, true, v.detail);
    const bad = c.like(c.ops.filter((_, i) => i !== rng.int(c.ops.length)));
    const really = circuitUnitary(bad).maxDiffPhase(circuitUnitary(c)) < 1e-9;
    assert.equal(checkEquivalence(c, bad).equal, really);
  }
  for (const m of ['stabilizer', 'zx']) assert.ok(methods.has(m), [...methods].join());
});

test('subtle differences are caught', () => {
  const c = new Circuit(3).h(0).cx(0, 1).t(1).cx(1, 2);
  assert.equal(checkEquivalence(c, new Circuit(3).h(0).cx(0, 1).rz(Math.PI / 4 + 1e-4, 1).cx(1, 2)).equal, false);
  assert.equal(checkEquivalence(c, new Circuit(3).h(0).cx(0, 1).rz(Math.PI / 4, 1).cx(1, 2)).equal, true);
  const a = new Circuit(60);
  for (let q = 0; q < 59; q++) a.h(q).cx(q, q + 1).t(q);
  const b = a.inverse().inverse();
  assert.equal(checkEquivalence(a, b).equal, true);
  assert.equal(certifySegments(new Circuit(1, 1).h(0).measure(0, 0), new Circuit(1, 1).measure(0, 0))[0].equal, false);
});

test('every compiler setting certifies itself on 160 random circuits', () => {
  const rng = new Rng(10);
  const settings: CompileOptions[] = [{ level: 0 }, { level: 1 }, { level: 2 }, { level: 3 }, { level: 2, basis: 'zsx' }, { level: 3, basis: 'cz' }, { level: 2, device: 'line-6' }, { level: 1, device: 'ring-5' }, { level: 2, device: 'grid-2x3', basis: 'zsx' }, { level: 1, basis: 'clifford+t', epsilon: 1e-3 }];
  for (let it = 0; it < 160; it++) {
    const n = 2 + rng.int(3);
    const c = it % 2 ? randomCircuit(n, 6, rng) : randomCliffordT(n, 25, 6, rng);
    const o = settings[it % settings.length];
    const r = compile(c, o);
    assert.ok(r.certified, JSON.stringify(o) + JSON.stringify(r.reports.map((x) => x.verdicts)));
    if (o.device) assert.ok(respects(r.circuit, parseDevice(o.device)));
    if (!o.device && o.basis !== 'clifford+t') assert.ok(circuitUnitary(r.circuit).maxDiffPhase(circuitUnitary(c)) < 1e-8);
  }
});

test('a sabotaged pass is refused', () => {
  const c = new Circuit(2).h(0).cx(0, 1).t(1);
  const dev = parseDevice('line-3');
  const r = route(c, dev);
  assert.equal(checkEquivalence(new Circuit(3, 0, c.gates()), unroute(r, c)).equal, true);
  const broken = { ...r, final: [r.final[1], r.final[0]] };
  assert.equal(checkEquivalence(new Circuit(3, 0, c.gates()), unroute(broken, c)).equal, false);
});

test('routing reaches known optima and rejects bad devices', () => {
  const c = new Circuit(5).cx(0, 1).cx(1, 2).cx(2, 3).cx(3, 4);
  assert.equal(route(c, parseDevice('line-5')).swaps, 0);
  const tri = new Circuit(3).cx(0, 1).cx(1, 2).cx(0, 2);
  assert.equal(route(tri, parseDevice('line-3')).swaps, 1);
  assert.equal(route(tri, parseDevice('ring-3')).swaps, 0);
  assert.throws(() => parseDevice('grid-3'), /bad size/);
  assert.throws(() => parseDevice('blob-3'), /unknown device/);
  assert.throws(() => device('split', 3, [[0, 1]]), /not connected/);
  assert.throws(() => route(new Circuit(4), parseDevice('line-3')), /4 qubits/);
});

test('programs with measurement and control flow compile to the same distribution', () => {
  const src = 'OPENQASM 3.0; include "stdgates.inc"; qubit[3] q; bit[3] c; h q; ccx q[0], q[1], q[2]; c[0] = measure q[0]; if (c[0]) { cswap q[0], q[1], q[2]; ry(0.4) q[1]; } else { ch q[1], q[2]; } c[1:2] = measure q[1:2];';
  const c = parseQasm(src);
  const want = runDensity(c).probs;
  for (const o of [{ level: 1 }, { level: 2 }, { level: 3 }, { level: 2, basis: 'cz' }] as CompileOptions[]) {
    const r = compile(c, o);
    assert.ok(r.certified);
    const got = runDensity(r.circuit).probs;
    for (const k of Object.keys(want)) assert.ok(Math.abs(want[k] - (got[k] ?? 0)) < 1e-9);
  }
});

test('two-qubit synthesis at the edges of the Weyl chamber', () => {
  const rng = new Rng(77);
  const locals = (): Mat => gateMatrix('u', [rng.next() * 6, rng.next() * 6, rng.next() * 6]).kron(gateMatrix('u', [rng.next() * 6, rng.next() * 6, rng.next() * 6]));
  const near = (): number => rng.pick([0, Math.PI / 8, Math.PI / 4, -Math.PI / 4, Math.PI / 2]) + rng.pick([0, 1e-5, 1e-7, 1e-8, -1e-8, 1e-9, -1e-9, 1e-10, 1e-12, 0.2]);
  const check = (m: Mat, why: string): void => {
    const c = new Circuit(2);
    c.ops.push(...synth2(m, [0, 1]));
    const d = circuitUnitary(c).maxDiff(m);
    assert.ok(d < 2e-8, `${why}: ${d}`);
  };
  // x within rounding of pi/4 - 1e-9 used to be placed on different faces in the target and in the template.
  const e = Math.PI / 4;
  for (const p of [[-e + 1e-9, Math.PI / 8, -e - 1e-9], [-e - 1e-9, e - 1e-9, e + 1e-7], [-e + 1e-9, -e - 1e-8, 0.59]]) check(locals().mul(canonicalGate(p[0], p[1], p[2])).mul(locals()), p.join());
  for (let k = 0; k < 3000; k++) {
    const p = [near(), near(), near()];
    check(locals().mul(canonicalGate(p[0], p[1], p[2])).mul(locals()), p.join());
  }
});

test('a one-qubit matrix with a tiny diagonal keeps its off-diagonal phases', () => {
  const rng = new Rng(5);
  for (let k = 0; k < 2000; k++) {
    const u = gateMatrix('u', [rng.pick([0, Math.PI]) + rng.pick([1, -1]) * 10 ** -(6 + 6 * rng.next()), rng.next() * 6, rng.next() * 6]);
    // A product of rotations leaves rounding noise in the tiny entries.
    const m = gateMatrix('ry', [1.1]).mul(gateMatrix('ry', [-1.1]).mul(u));
    const c = new Circuit(1);
    c.ops.push(...synth1(m, 0));
    assert.ok(circuitUnitary(c).maxDiff(m) < 3e-10);
  }
});
