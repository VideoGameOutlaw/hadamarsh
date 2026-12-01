// Honest timings on the machine at hand. Prints a Markdown table.
import { Circuit } from '../src/core/circuit.ts';
import { randomUnitary } from '../src/core/linalg.ts';
import { Rng } from '../src/core/rng.ts';
import { gridsynth } from '../src/compile/gridsynth.ts';
import { compile } from '../src/compile/pipeline.ts';
import { qsd } from '../src/compile/qsd.ts';
import { qftCircuit } from '../src/algo/algorithms.ts';
import { MwpmDecoder, UnionFindDecoder } from '../src/qec/decode.ts';
import { demSampler, surfaceDem } from '../src/qec/dem.ts';
import { fuseGates, StateVector } from '../src/sim/statevector.ts';
import { Tableau } from '../src/sim/tableau.ts';
import { Mps } from '../src/sim/mps.ts';
import { circuitToZx } from '../src/zx/graph.ts';
import { simplify } from '../src/zx/simplify.ts';
import { tensorAmplitude } from '../src/sim/tensor.ts';
import { StabilizerRank } from '../src/sim/stabrank.ts';

const rows: [string, string][] = [];
const time = (what: string, f: () => unknown): void => {
  const t = performance.now();
  const note = f();
  const ms = performance.now() - t;
  rows.push([what + (typeof note === 'string' ? `, ${note}` : ''), ms < 10 ? `${ms.toFixed(2)} ms` : ms < 1000 ? `${ms.toFixed(0)} ms` : `${(ms / 1000).toFixed(2)} s`]);
};
const rng = new Rng(1);
const brick = (n: number, layers: number): Circuit => {
  const c = new Circuit(n);
  for (let l = 0; l < layers; l++) {
    for (let q = 0; q < n; q++) c.ry(rng.next() * 3, q).rz(rng.next() * 3, q);
    for (let q = l % 2; q + 1 < n; q += 2) c.cx(q, q + 1);
  }
  return c;
};
for (const n of [16, 20, 22]) {
  const c = brick(n, 10);
  const plain = new StateVector(n);
  time(`state vector, ${n} qubits, ${c.ops.length} gates, no fusion`, () => c.gates().forEach((g) => plain.apply(g)));
  const s = new StateVector(n);
  time(`state vector, ${n} qubits, ${c.ops.length} gates, fusion`, () => fuseGates(c.gates()).forEach((g) => s.apply(g)));
}
time('stabilizer tableau, 1000 qubits, 10000 Clifford gates', () => {
  const t = new Tableau(1000);
  for (let k = 0; k < 10000; k++) {
    const a = rng.int(1000);
    if (k % 3 === 0) t.h(a);
    else if (k % 3 === 1) t.s(a);
    else t.cx(a, (a + 1 + rng.int(999)) % 1000);
  }
});
time('matrix product state, 60 qubits, 6 brick layers, bond 64', () => {
  const m = new Mps(60);
  for (const g of brick(60, 6).gates()) m.apply(g);
  return `largest bond ${m.peakBond}`;
});
time('tensor network, one amplitude, 30 qubits, 8 brick layers', () => `2^${tensorAmplitude(brick(30, 8), 5).plan.log2flops.toFixed(1)} multiplications`);
time('stabilizer rank, 20 qubits, 16 T gates, one amplitude', () => {
  const c = new Circuit(20);
  for (let q = 0; q < 20; q++) c.h(q);
  for (let k = 0; k < 16; k++) c.t(k).cx(k, (k + 7) % 20).h(k);
  const s = new StabilizerRank(c);
  s.amplitude(123);
  return `${s.terms.length} terms`;
});
for (const eps of [1e-5, 1e-10, 1e-20]) time(`Rz approximation to ${eps}, average of 10 angles`, () => {
  let t = 0;
  for (let k = 0; k < 10; k++) t += gridsynth(rng.next() * 6, eps).tCount;
  return `${(t / 10).toFixed(1)} T gates (total time of 10)`;
});
time('quantum Shannon decomposition, 6 qubits', () => {
  const u = randomUnitary(64, rng);
  return `${qsd(u, [0, 1, 2, 3, 4, 5]).filter((g) => g.controls.length).length} CNOTs`;
});
time('compile QFT on 8 qubits, level 2, every pass certified', () => {
  const r = compile(qftCircuit(8), { level: 2 });
  return `${r.reports[0].twoQubit} to ${r.circuit.twoQubitCount()} two-qubit gates, certified ${r.certified}`;
});
time('compile QFT on 8 qubits for a 3x3 grid', () => {
  const r = compile(qftCircuit(8), { level: 2, device: 'grid-3x3' });
  return `${r.routed!.swaps} swaps, certified ${r.certified}`;
});
time('ZX full simplification, 10 qubits, 2000 random Clifford+T gates', () => {
  const c = new Circuit(10);
  for (let k = 0; k < 2000; k++) {
    const a = rng.int(10);
    const b = (a + 1 + rng.int(9)) % 10;
    const z = rng.int(5);
    if (z === 0) c.h(a);
    else if (z === 1) c.t(a);
    else if (z === 2) c.s(a);
    else c.cx(a, b);
  }
  const g = circuitToZx(c);
  const before = c.tCount();
  simplify(g, 'full');
  return `T count ${before} to ${g.tCount()}`;
});
for (const d of [5, 9, 13]) {
  const dem = surfaceDem(d, 1, 0.08, 0);
  const draw = demSampler(dem);
  const shots = Array.from({ length: 300 }, () => draw(rng).syndrome);
  const m = new MwpmDecoder(dem);
  const u = new UnionFindDecoder(dem);
  time(`exact matching, surface code d=${d}, p=0.08, 300 syndromes`, () => shots.forEach((s) => m.decode(s)));
  time(`union-find, surface code d=${d}, p=0.08, 300 syndromes`, () => shots.forEach((s) => u.decode(s)));
}
console.log(`| Task (Node ${process.version}, one thread) | Time |\n| --- | ---: |`);
for (const [a, b] of rows) console.log(`| ${a} | ${b} |`);
