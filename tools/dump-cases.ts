// Write random circuits and this project's answers as JSON lines for the independent Python oracle.
import { Rng } from '../src/core/rng.ts';
import { parseQasm } from '../src/qasm/elaborate.ts';
import { printQasm2 } from '../src/qasm/printer.ts';
import { StateVector } from '../src/sim/statevector.ts';
import { compile } from '../src/compile/pipeline.ts';
import { tableauOf } from '../src/compile/clifford.ts';
import { MwpmDecoder } from '../src/qec/decode.ts';
import { demSampler, surfaceDem } from '../src/qec/dem.ts';
import { gridsynth } from '../src/compile/gridsynth.ts';
import { runDensity } from '../src/sim/density.ts';
import { randomCircuit, randomCliffordT } from '../test/util.ts';

const rng = new Rng(Number(process.argv[2] ?? 1));
const count = Number(process.argv[3] ?? 300);
const out = (o: unknown): void => console.log(JSON.stringify(o));
for (let i = 0; i < count; i++) {
  const n = 1 + rng.int(4);
  const c = randomCircuit(n, 10, rng);
  const text = printQasm2(c);
  const s = StateVector.run(parseQasm(text));
  out({ kind: 'state', qasm: text, re: [...s.re], im: [...s.im] });
  if (i % 4 === 0) {
    const r = compile(c, { level: rng.pick([1, 2, 3]) as 1 | 2 | 3, basis: rng.pick(['cx', 'zsx', 'cz'] as const), certify: false });
    out({ kind: 'equal', a: text, b: printQasm2(r.circuit) });
  }
  if (i % 4 === 1) {
    const k = randomCliffordT(n, 20, 0, rng);
    out({ kind: 'stabilizers', qasm: printQasm2(k), rows: tableauOf(k.gates(), n).stabilizers() });
  }
  if (i % 10 === 2) {
    const d = randomCircuit(2, 6, rng).like([]);
    d.h(0).cx(0, 1).ry(rng.next(), 0).t(1).cx(1, 0);
    const noise = { p1: rng.next() * 0.2, p2: rng.next() * 0.2, amp: rng.next() * 0.2, phase: rng.next() * 0.2 };
    out({ kind: 'density', qasm: printQasm2(d), noise, diag: [...runDensity(d, noise).rho.probabilities()] });
  }
  if (i % 10 === 3) {
    const a = rng.next() * 6;
    const r = gridsynth(a, 1e-8);
    out({ kind: 'rz', angle: a, eps: 1e-8, gates: r.gates.join(''), phase8: r.phase8 });
  }
}
const dem = surfaceDem(5, 1, 0.12, 0);
const dec = new MwpmDecoder(dem);
const draw = demSampler(dem);
out({ kind: 'dem', nodes: dec.g.nodes, edges: dec.g.edges.map((e) => [e.a, e.b, e.w]) });
for (let i = 0; i < 200; i++) {
  const s = draw(rng).syndrome;
  out({ kind: 'decode', syndrome: [...s], edges: dec.decode(s).edges });
}
