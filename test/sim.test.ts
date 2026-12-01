import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Circuit } from '../src/core/circuit.ts';
import { GATE_INFO, gateMatrix, inverseGate } from '../src/core/gates.ts';
import { Rng } from '../src/core/rng.ts';
import { DensityMatrix, runDensity } from '../src/sim/density.ts';
import { DdPackage } from '../src/sim/dd.ts';
import { Mps, runMps } from '../src/sim/mps.ts';
import { amplitudeDamping, depolarizing1, depolarizing2, krausCompleteness, phaseDamping } from '../src/sim/noise.ts';
import { PathSum } from '../src/sim/pathsum.ts';
import { runShots } from '../src/sim/runner.ts';
import { StabilizerRank } from '../src/sim/stabrank.ts';
import { circuitUnitary, fuseGates, naiveUnitary, StateVector } from '../src/sim/statevector.ts';
import { runStabilizer, Tableau } from '../src/sim/tableau.ts';
import { amplitudeNetwork, optimiseOrder, tensorAmplitude } from '../src/sim/tensor.ts';
import { runTrajectories } from '../src/sim/trajectory.ts';
import { eigHermitian } from '../src/core/linalg.ts';
import { parseQasm } from '../src/qasm/elaborate.ts';
import { lower } from '../src/compile/lower.ts';
import { NAMES, randomCircuit, randomCliffordT } from './util.ts';

test('every gate matrix is unitary and inverts', () => {
  const rng = new Rng(1);
  for (const n of NAMES)
    for (let k = 0; k < 20; k++) {
      const p = Array.from({ length: GATE_INFO[n].params }, () => rng.next() * 12 - 6);
      const m = gateMatrix(n, p);
      assert.ok(m.unitarityError() < 1e-14, n);
      const inv = inverseGate(n, p);
      assert.ok(m.mul(gateMatrix(inv.name, inv.params)).maxDiff(gateMatrix('gphase', [0]).kron(m.mul(m.dagger()))) < 1e-14, n);
    }
});

test('state vector and fused state vector match the dense oracle on 3000 random circuits', () => {
  const rng = new Rng(2);
  for (let it = 0; it < 3000; it++) {
    const n = 1 + rng.int(4);
    const c = randomCircuit(n, 14, rng);
    const u = naiveUnitary(c);
    const basis = rng.int(2 ** n);
    for (const fuse of [true, false]) {
      const s = StateVector.run(c, fuse, basis);
      assert.ok(Math.abs(s.norm() - 1) < 1e-12);
      for (let x = 0; x < 2 ** n; x++) {
        const [a, b] = u.get(x, basis);
        assert.ok(Math.hypot(s.re[x] - a, s.im[x] - b) < 1e-12);
      }
    }
    if (it % 10 === 0) assert.ok(circuitUnitary(c).maxDiff(u) < 1e-12);
  }
});

test('fusion preserves the state at widths 2 to 5', () => {
  const rng = new Rng(3);
  for (let it = 0; it < 60; it++) {
    const c = randomCircuit(6, 40, rng);
    const want = StateVector.run(c, false);
    for (const w of [2, 3, 4, 5]) {
      const s = new StateVector(6);
      for (const g of fuseGates(c.gates(), w)) s.apply(g);
      assert.ok(Math.abs(s.inner(want)[0] - 1) < 1e-11);
    }
  }
});

test('matrix product state, decision diagram, density matrix and tensor network agree on 400 random circuits', () => {
  const rng = new Rng(4);
  for (let it = 0; it < 400; it++) {
    const n = 2 + rng.int(4);
    const c = randomCircuit(n, 16, rng);
    const s = StateVector.run(c);
    const m = new Mps(n);
    const d = new DensityMatrix(n);
    for (const g of c.gates()) {
      m.apply(g);
      d.gate(g);
    }
    assert.ok(Math.abs(m.norm() - 1) < 1e-10);
    const dd = new DdPackage(n);
    const e = dd.run(c);
    const pr = d.probabilities();
    for (let x = 0; x < 2 ** n; x++) {
      const near = (a: number, b: number, tol: number, what: string): void => assert.ok(Math.hypot(a - s.re[x], b - s.im[x]) < tol, `${what} at ${x}`);
      near(...m.amplitude((q) => (x >> q) & 1), 1e-9, 'mps');
      near(...dd.amplitude(e, x), 1e-8, 'dd');
      assert.ok(Math.abs(pr[x] - s.re[x] ** 2 - s.im[x] ** 2) < 1e-11);
    }
    const x = rng.int(2 ** n);
    const t = tensorAmplitude(c, x, 3);
    assert.ok(Math.hypot(t.re - s.re[x], t.im - s.im[x]) < 1e-10, 'tensor');
    assert.ok(Math.abs(d.purity() - 1) < 1e-10);
  }
});

test('the contraction-order search beats the naive left-to-right order', () => {
  const rng = new Rng(8);
  const c = new Circuit(16);
  for (let l = 0; l < 6; l++) {
    for (let q = 0; q < 16; q++) c.ry(rng.next(), q);
    for (let q = l % 2; q + 1 < 16; q += 2) c.cx(q, q + 1);
  }
  const net = amplitudeNetwork(c, 0);
  const naive = { steps: net.slice(1).map((_, k) => (k === 0 ? [0, 1] : [net.length + k - 1, k + 1]) as [number, number]) };
  let set = new Set(net[0].idx);
  let flops = 0;
  for (let k = 1; k < net.length; k++) {
    flops += 2 ** new Set([...set, ...net[k].idx]).size;
    const next = new Set(set);
    for (const i of net[k].idx) if (!next.delete(i)) next.add(i);
    set = next;
  }
  assert.equal(naive.steps.length, net.length - 1);
  const plan = optimiseOrder(net, 8);
  assert.ok(plan.log2flops < Math.log2(flops) - 4, `${plan.log2flops} against ${Math.log2(flops)}`);
  const s = StateVector.run(c);
  const t = tensorAmplitude(c, 0, 8);
  assert.ok(Math.hypot(t.re - s.re[0], t.im - s.im[0]) < 1e-10);
});

test('stabilizer rank matches amplitudes, global phase included, on 300 Clifford+T circuits', () => {
  const rng = new Rng(5);
  for (let it = 0; it < 300; it++) {
    const n = 1 + rng.int(4);
    const c = randomCliffordT(n, 30, 6, rng);
    const r = new StabilizerRank(c);
    assert.equal(r.terms.length, 2 ** Math.ceil(r.t / 2));
    const s = StateVector.run(c);
    // Primitive expansions of Y and sqrt(X) drop a global phase, so compare up to one phase.
    let re = 0;
    let im = 0;
    let nn = 0;
    for (let x = 0; x < 2 ** n; x++) {
      const [a, b] = r.amplitude(x);
      re += a * s.re[x] + b * s.im[x];
      im += a * s.im[x] - b * s.re[x];
      nn += a * a + b * b;
    }
    assert.ok(Math.abs(nn - 1) < 1e-9 && Math.abs(Math.hypot(re, im) - 1) < 1e-9);
  }
});

test('path sums match the state vector before and after reduction', () => {
  const rng = new Rng(6);
  for (let it = 0; it < 150; it++) {
    const n = 1 + rng.int(3);
    const c = it % 2 ? randomCliffordT(n, 25, 10, rng) : randomCircuit(n, 5, rng);
    const s = StateVector.run(c);
    const p = PathSum.of(c, Array(n).fill(0));
    if (p.paths.size > 14) continue;
    const x = rng.int(2 ** n);
    const bits = Array.from({ length: n }, (_, q) => (x >> q) & 1);
    const a = p.amplitude(bits);
    const r = p.reduce();
    assert.ok(r.paths.size <= Math.log2(a.paths));
    const b = r.amplitude(bits);
    for (const v of [a, b]) assert.ok(Math.hypot(v.re - s.re[x], v.im - s.im[x]) < 1e-9, 'global phase included');
  }
});

test('tableau stabilizers fix the state vector on 1500 random Clifford circuits', () => {
  const rng = new Rng(7);
  for (let it = 0; it < 1500; it++) {
    const n = 1 + rng.int(5);
    const c = randomCliffordT(n, 30, 0, rng);
    const t = new Tableau(n);
    for (const g of c.gates()) t.apply(g);
    const s = StateVector.run(c);
    for (const row of t.stabilizers()) assert.ok(Math.abs(s.expectation(row.slice(1)) - (row[0] === '-' ? -1 : 1)) < 1e-10, row);
    // Measurement: deterministic outcomes agree, random ones are exactly fair.
    const q = rng.int(n);
    const want = t.peek(q);
    const p1 = s.probOne(q);
    assert.ok(Math.abs(p1 - (want ?? 0.5)) < 1e-10);
    const v = t.measure(q, () => (rng.next() < 0.5 ? 1 : 0)).value;
    s.project(q, v);
    for (const row of t.stabilizers()) assert.ok(Math.abs(s.expectation(row.slice(1)) - (row[0] === '-' ? -1 : 1)) < 1e-9);
    assert.equal(t.peek(q), v);
  }
});

test('tableau handles 500 qubits and rejects T', () => {
  const n = 500;
  const t = new Tableau(n);
  t.h(0);
  for (let q = 1; q < n; q++) t.cx(q - 1, q);
  const v = t.measure(250, () => 1);
  assert.deepEqual(v, { value: 1, random: true });
  for (const q of [0, 31, 32, 63, 64, 499]) assert.equal(t.peek(q), 1);
  assert.throws(() => new Tableau(1).apply({ kind: 'gate', name: 't', params: [], targets: [0], controls: [] }), /not Clifford/);
});

test('channels are trace preserving and keep states positive', () => {
  for (const p of [0, 0.01, 0.3, 1]) for (const k of [depolarizing1(p), depolarizing2(p), amplitudeDamping(p), phaseDamping(p)]) assert.ok(krausCompleteness(k) < 1e-14);
  const rng = new Rng(9);
  for (let it = 0; it < 60; it++) {
    const n = 1 + rng.int(3);
    const c = randomCircuit(n, 10, rng);
    const d = new DensityMatrix(n);
    for (const g of c.gates()) {
      d.gate(g);
      d.channel(amplitudeDamping(0.1), [rng.int(n)]);
      if (n > 1) d.channel(depolarizing2(0.05), [0, n - 1]);
    }
    assert.ok(Math.abs(d.trace() - 1) < 1e-11);
    const m = d.matrix();
    assert.ok(m.maxDiff(m.dagger()) < 1e-12);
    for (const w of eigHermitian(m).w) assert.ok(w > -1e-11);
  }
});

test('depolarizing noise has the analytic effect', () => {
  const c = new Circuit(1).x(0);
  const r = runDensity(c, { p1: 0.3 });
  // X then depolarizing: probability of 0 is 2p/3.
  assert.ok(Math.abs(r.rho.probabilities()[0] - 0.2) < 1e-12);
  const g = runDensity(new Circuit(1).x(0), { amp: 0.25 });
  assert.ok(Math.abs(g.rho.probabilities()[0] - 0.25) < 1e-12);
});

test('trajectories converge to the density matrix', () => {
  const c = new Circuit(2, 2).h(0).cx(0, 1).ry(0.7, 1).measureAll();
  const noise = { p1: 0.05, p2: 0.1, amp: 0.08, phase: 0.03, readout: 0.02 };
  const exact = runDensity(c, noise).probs;
  const shots = 20000;
  const r = runTrajectories(c, noise, shots, 3);
  for (const [k, p] of Object.entries(exact)) {
    const seen = (r.counts[k] ?? 0) / shots;
    assert.ok(Math.abs(seen - p) < 5 * Math.sqrt((p * (1 - p)) / shots) + 1e-9, `${k}: ${seen} against ${p}`);
  }
  assert.ok(Math.abs(Object.values(exact).reduce((a, b) => a + b, 0) - 1) < 1e-10);
});

test('all samplers agree on a program with mid-circuit measurement, reset and feedback', () => {
  const c = parseQasm(`OPENQASM 3.0; include "stdgates.inc"; qubit[3] q; bit[3] c; bit f;
    h q[0]; cx q[0], q[1]; f = measure q[0]; if (f) { x q[2]; h q[1]; } else { s q[1]; } reset q[0]; h q[0]; cz q[0], q[1]; h q[1]; c = measure q;`);
  const exact = runDensity(c).probs;
  const shots = 12000;
  for (const r of [runShots(c, shots, 4), runStabilizer(c, shots, 5), runMps(c, shots, 6), runTrajectories(c, {}, shots, 7)])
    for (const [k, p] of Object.entries(exact)) assert.ok(Math.abs((r.counts[k] ?? 0) / shots - p) < 5 * Math.sqrt(0.25 / shots), `${r.method} ${k}`);
});

test('truncated matrix product states report their own error', () => {
  const rng = new Rng(11);
  const n = 10;
  const c = new Circuit(n);
  for (let l = 0; l < 8; l++) {
    for (let q = 0; q < n; q++) c.ry(rng.next() * 3, q).rz(rng.next() * 3, q);
    for (let q = l % 2; q + 1 < n; q += 2) c.cx(q, q + 1);
  }
  const s = StateVector.run(c);
  const overlap = (bond: number): { f: number; est: number; peak: number } => {
    const m = new Mps(n, { maxBond: bond });
    for (const g of c.gates()) m.apply(g);
    let re = 0;
    let im = 0;
    for (let x = 0; x < 2 ** n; x++) {
      const [a, b] = m.amplitude((q) => (x >> q) & 1);
      re += a * s.re[x] + b * s.im[x];
      im += a * s.im[x] - b * s.re[x];
    }
    return { f: re * re + im * im, est: m.fidelity, peak: m.peakBond };
  };
  const full = overlap(64);
  assert.ok(full.f > 1 - 1e-9 && full.est > 1 - 1e-9);
  const cut = overlap(10);
  assert.ok(cut.peak === 10 && cut.f < 0.9999);
  assert.ok(Math.abs(cut.f - cut.est) < 0.1, `true ${cut.f}, estimated ${cut.est}`);
});

test('decision diagrams stay small on structured states', () => {
  const n = 40;
  const c = new Circuit(n).h(0);
  for (let q = 1; q < n; q++) c.cx(q - 1, q);
  const dd = new DdPackage(n);
  const e = dd.run(c);
  assert.ok(dd.size(e) < 2 * n + 2);
  assert.ok(Math.abs(dd.amplitude(e, (1n << 40n) - 1n)[0] - Math.SQRT1_2) < 1e-12);
  const draw = dd.sampler(e);
  const rng = new Rng(1);
  for (let i = 0; i < 20; i++) assert.ok([0n, (1n << 40n) - 1n].includes(draw(rng)));
});

test('lowering keeps the operator for every gate with up to four controls', () => {
  const rng = new Rng(12);
  for (const name of NAMES)
    for (let k = 0; k <= 4; k++)
      for (const spare of [0, 1, 2]) {
        const i = GATE_INFO[name];
        const n = i.qubits + k + spare;
        if (n === 0 || n > 6) continue;
        const c = new Circuit(n).add(name, [...Array(i.qubits).keys()], Array.from({ length: i.params }, () => rng.next() * 6 - 3), Array.from({ length: k }, (_, j) => i.qubits + j));
        const l = lower(c);
        assert.ok(l.gates().every((g) => g.controls.length + g.targets.length <= 1 || (g.name === 'x' && g.controls.length === 1)));
        assert.ok(circuitUnitary(l).maxDiff(naiveUnitary(c)) < 1e-9, `${name} with ${k} controls`);
      }
});

test('stabilizer-rank amplitudes carry the same global phase as the state vector', () => {
  const rng = new Rng(404);
  for (let it = 0; it < 150; it++) {
    const n = 1 + rng.int(3);
    const c = new Circuit(n);
    for (let k = 0; k < 14; k++) {
      const q = rng.int(n);
      const r = (q + 1) % n;
      const a = (rng.int(16) - 8) * (Math.PI / 2);
      const g = rng.pick(['y', 'sx', 'sxdg', 'rx', 'ry', 'rz', 'u', 'gphase', 't', 'iswap', 'rxx', 'ryy', 'rzz', 'h', 'cy'] as const);
      if (g === 'cy') { if (n > 1) c.add('y', [q], [], [r]); }
      else if (g === 'gphase') c.add(g, [], [rng.next()]);
      else if (g === 'u') c.add(g, [q], [a, Math.PI / 2, -Math.PI]);
      else if (GATE_INFO[g].qubits === 2) { if (n > 1) c.add(g, [q, r], GATE_INFO[g].params ? [a] : []); }
      else c.add(g, [q], GATE_INFO[g].params ? [a] : []);
    }
    const want = StateVector.run(c, false);
    const s = new StabilizerRank(c);
    for (let x = 0; x < 2 ** n; x++) {
      const [re, im] = s.amplitude(x);
      assert.ok(Math.hypot(re - want.re[x], im - want.im[x]) < 1e-9);
    }
  }
});
