import assert from 'node:assert/strict';
import { test } from 'node:test';
import { chsh, convergents, ghz, grover, orderFinding, phaseEstimation, qftCircuit, quantumWalk, shor, teleport } from '../src/algo/algorithms.ts';
import { adjointGradient, AnsatzBuilder, applyHamiltonian, bindAnsatz, energy, exactEvolution, groundEnergy, hardwareEfficient, hamiltonianMatrix, ising, isingAnsatz, maxCut, minimise, qaoa, trotterIsing } from '../src/algo/variational.ts';
import { Rng } from '../src/core/rng.ts';
import { circuitUnitary, StateVector } from '../src/sim/statevector.ts';
import { runDensity } from '../src/sim/density.ts';
import { runShots } from '../src/sim/runner.ts';
import { runStabilizer } from '../src/sim/tableau.ts';
import { Circuit } from '../src/core/circuit.ts';

test('QFT equals the discrete Fourier matrix', () => {
  for (let n = 1; n <= 6; n++) {
    const u = circuitUnitary(qftCircuit(n));
    const N = 2 ** n;
    for (let r = 0; r < N; r++)
      for (let c = 0; c < N; c++) {
        const a = (2 * Math.PI * r * c) / N;
        assert.ok(Math.hypot(u.get(r, c)[0] - Math.cos(a) / Math.sqrt(N), u.get(r, c)[1] - Math.sin(a) / Math.sqrt(N)) < 1e-12);
      }
  }
});

test('phase estimation reads exact phases and concentrates on others', () => {
  assert.deepEqual(Object.keys(runShots(phaseEstimation(5 / 16, 4), 200).counts), ['0101']);
  const r = runShots(phaseEstimation(1 / 3, 6), 4000, 2).counts;
  const best = Object.entries(r).sort((a, b) => b[1] - a[1])[0][0];
  assert.equal(Number.parseInt(best, 2), Math.round(64 / 3));
});

test('Grover success probability follows sin^2((2k+1) theta)', () => {
  for (const [n, marked, k] of [[3, [5], 2], [4, [3], 3], [5, [1, 30], 3]] as [number, number[], number][]) {
    const c = grover(n, marked, k);
    const s = StateVector.run(new Circuit(n, 0, c.gates()));
    const p = marked.reduce((t, m) => t + s.re[m] ** 2 + s.im[m] ** 2, 0);
    const th = Math.asin(Math.sqrt(marked.length / 2 ** n));
    assert.ok(Math.abs(p - Math.sin((2 * k + 1) * th) ** 2) < 1e-10);
  }
});

test('Shor: order finding factors 15 and 21', () => {
  assert.deepEqual(convergents(171, 9, 21).includes(3), true);
  const a = shor(15, 7, 1);
  assert.equal(a.order, 4);
  assert.deepEqual(a.factors, [3, 5]);
  const b = shor(21, 2, 3);
  assert.equal(b.order, 6);
  assert.deepEqual([...b.factors!].sort(), [3, 7]);
  assert.equal(shor(15, 14, 1).factors, null); // a^(r/2) = -1
  assert.throws(() => orderFinding(5, 15, 4), /share a factor/);
});

test('teleportation moves 200 random states', () => {
  const rng = new Rng(4);
  for (let it = 0; it < 200; it++) {
    const [t, f, l] = [rng.next() * 3, rng.next() * 6, rng.next() * 6];
    const c = teleport(t, f, l);
    const r = runDensity(c);
    const m = r.rho.matrix();
    const want = StateVector.run(new Circuit(1).add('u', [0], [t, f, l]));
    // Reduced state of qubit 2.
    let fid = 0;
    for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) {
      let re = 0;
      let im = 0;
      for (let k = 0; k < 4; k++) {
        const [x, y] = m.get(a * 4 + k, b * 4 + k);
        re += x;
        im += y;
      }
      // <psi|rho|psi>
      const cr = want.re[a] * want.re[b] + want.im[a] * want.im[b];
      const ci = want.re[a] * want.im[b] - want.im[a] * want.re[b];
      fid += re * cr - im * ci;
    }
    assert.ok(Math.abs(fid - 1) < 1e-10, `${fid}`);
  }
});

test('CHSH reaches 2 sqrt 2 and never more', () => {
  assert.ok(Math.abs(chsh(0, Math.PI / 2, Math.PI / 4, -Math.PI / 4) - 2 * Math.SQRT2) < 1e-12);
  const rng = new Rng(5);
  for (let i = 0; i < 300; i++) assert.ok(Math.abs(chsh(rng.next() * 7, rng.next() * 7, rng.next() * 7, rng.next() * 7)) <= 2 * Math.SQRT2 + 1e-12);
});

test('GHZ on 300 qubits by stabilizer sampling', () => {
  const r = runStabilizer(ghz(300).measureAll(), 200, 6);
  assert.deepEqual(Object.keys(r.counts).sort(), ['0'.repeat(300), '1'.repeat(300)]);
});

test('quantum walk matches a direct recurrence', () => {
  const m = 5;
  const N = 2 ** m;
  const steps = 10;
  // Independent simulation on arrays: coin 0 moves left, coin 1 right.
  let a0 = Array.from({ length: N }, () => [0, 0]);
  let a1 = Array.from({ length: N }, () => [0, 0]);
  a0[16] = [Math.SQRT1_2, 0];
  a1[16] = [0, Math.SQRT1_2];
  for (let t = 0; t < steps; t++) {
    const b0 = a0.map((x, i) => [(x[0] + a1[i][0]) * Math.SQRT1_2, (x[1] + a1[i][1]) * Math.SQRT1_2]);
    const b1 = a0.map((x, i) => [(x[0] - a1[i][0]) * Math.SQRT1_2, (x[1] - a1[i][1]) * Math.SQRT1_2]);
    a0 = b0.map((_, i) => b0[(i + 1) % N]);
    a1 = b1.map((_, i) => b1[(i + N - 1) % N]);
  }
  const s = StateVector.run(new Circuit(m + 1, 0, quantumWalk(m, steps, 16).gates()));
  for (let x = 0; x < N; x++) {
    const p = s.re[2 * x] ** 2 + s.im[2 * x] ** 2 + s.re[2 * x + 1] ** 2 + s.im[2 * x + 1] ** 2;
    assert.ok(Math.abs(p - a0[x][0] ** 2 - a0[x][1] ** 2 - a1[x][0] ** 2 - a1[x][1] ** 2) < 1e-12);
  }
});

test('adjoint gradients match central differences on 60 random ansaetze', () => {
  const rng = new Rng(7);
  for (let it = 0; it < 60; it++) {
    const n = 2 + rng.int(3);
    const b = new AnsatzBuilder(n, 4);
    for (let k = 0; k < 12; k++) {
      const q = rng.int(n);
      const r = (q + 1 + rng.int(n - 1)) % n;
      const name = rng.pick(['rx', 'ry', 'rz', 'rxx', 'ryy', 'rzz'] as const);
      b.rot(name, name.length === 2 ? [q] : [q, r], rng.int(4), rng.normal());
      if (k % 3 === 0) b.fixed('x', [q], [r]);
    }
    const h = Array.from({ length: 4 }, () => ({ coef: rng.normal(), pauli: Array.from({ length: n }, () => rng.pick(['I', 'X', 'Y', 'Z'])).join('') }));
    const x = Float64Array.from({ length: 4 }, () => rng.normal());
    const g = adjointGradient(b.a, h, x);
    const f = (y: Float64Array): number => energy(h, StateVector.run(bindAnsatz(b.a, y)));
    assert.ok(Math.abs(g.value - f(x)) < 1e-10);
    for (let k = 0; k < 4; k++) {
      const e = 1e-5;
      const up = x.slice();
      const dn = x.slice();
      up[k] += e;
      dn[k] -= e;
      assert.ok(Math.abs((f(up) - f(dn)) / (2 * e) - g.grad[k]) < 1e-8);
    }
  }
});

test('Hamiltonian application matches Pauli expectation values', () => {
  const s = StateVector.run(new Circuit(3).h(0).cx(0, 1).ry(0.4, 2).rz(0.3, 1).cx(1, 2));
  for (const p of ['XYZ', 'ZZI', 'YIY', 'IXX', 'YYY']) assert.ok(Math.abs(s.inner(applyHamiltonian([{ coef: 1, pauli: p }], s))[0] - s.expectation(p)) < 1e-12);
  const m = hamiltonianMatrix(ising(3, 1, 0.5));
  assert.ok(m.maxDiff(m.dagger()) < 1e-14);
});

test('VQE reaches the Ising ground energy; QAOA cuts the 5-ring', () => {
  const h = ising(6, 1, 1, true);
  const exact = groundEnergy(h);
  // Free-fermion answer for the periodic chain at criticality: -2 / sin(pi / 2n).
  assert.ok(Math.abs(exact + 2 / Math.sin(Math.PI / 12)) < 1e-9);
  const a = isingAnsatz(6, 3, true);
  const r = minimise((x) => adjointGradient(a, h, x), new Float64Array(6).fill(0.3), 300, 0.06);
  assert.ok(r.value > exact - 1e-9 && r.value < exact + 1e-3, `${r.value} against ${exact}`);
  const small = ising(3, 1, 0.7);
  const he = hardwareEfficient(3, 2);
  const rng = new Rng(8);
  const v = minimise((x) => adjointGradient(he, small, x), Float64Array.from({ length: he.params }, () => rng.normal() * 0.2), 400, 0.08);
  assert.ok(v.value < groundEnergy(small) + 0.02, `${v.value} against ${groundEnergy(small)}`);
  const edges: [number, number][] = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]];
  const q = qaoa(5, edges, 2);
  const c = minimise((x) => adjointGradient(q, maxCut(5, edges), x), Float64Array.of(0.4, 0.3, 0.6, 0.2), 300, 0.05);
  assert.ok(Math.abs(c.value + 4) < 1e-6, `${c.value}`); // two layers reach the maximum cut of 4
  // One layer on a ring has the known optimum of 3/4 of the edges.
  const one = qaoa(6, [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0]], 1);
  const o = minimise((x) => adjointGradient(one, maxCut(6, [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0]]), x), Float64Array.of(0.5, 0.3), 300, 0.05);
  assert.ok(Math.abs(o.value + 4.5) < 1e-3, `${o.value}`);
});

test('Trotter error shrinks at the right order', () => {
  const h = ising(4, 1, 0.8);
  const exact = exactEvolution(h, 1);
  const err = (steps: number, order: 1 | 2): number => circuitUnitary(trotterIsing(4, 1, 0.8, 1, steps, order)).maxDiff(exact);
  assert.ok(Math.abs(Math.log2(err(16, 1) / err(32, 1)) - 1) < 0.1);
  assert.ok(Math.abs(Math.log2(err(16, 2) / err(32, 2)) - 2) < 0.1);
});
