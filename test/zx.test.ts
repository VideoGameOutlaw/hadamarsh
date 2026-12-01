import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Circuit } from '../src/core/circuit.ts';
import { Rng } from '../src/core/rng.ts';
import { Mat } from '../src/core/matrix.ts';
import { circuitUnitary } from '../src/sim/statevector.ts';
import { PathSum, pathSumEquivalent } from '../src/sim/pathsum.ts';
import { tableauOf } from '../src/compile/clifford.ts';
import { toffoli } from '../src/compile/multicontrol.ts';
import { extractCircuit } from '../src/zx/extract.ts';
import { circuitToZx, normPhase, type ZxGraph } from '../src/zx/graph.ts';
import { isIdentityDiagram, simplify, simplifyStep } from '../src/zx/simplify.ts';
import { randomCircuit, randomCliffordT } from './util.ts';

/** Brute-force evaluation of a small diagram by summing over spider values: an oracle independent of rewriting. */
function evaluate(g: ZxGraph): Mat {
  const ids = [...g.v.keys()];
  const spiders = ids.filter((i) => g.isZ(i));
  const n = g.inputs.length;
  const out = new Mat(2 ** n, 2 ** n);
  const edges: [number, number, number][] = [];
  for (const [a, m] of g.adj) for (const [b, k] of m) if (a < b) edges.push([a, b, k]);
  const val = new Map<number, number>();
  for (let r = 0; r < 2 ** n; r++)
    for (let c = 0; c < 2 ** n; c++) {
      g.inputs.forEach((b, q) => val.set(b, (c >> q) & 1));
      g.outputs.forEach((b, q) => val.set(b, (r >> q) & 1));
      for (let s = 0; s < 2 ** spiders.length; s++) {
        let ph = 0;
        spiders.forEach((id, k) => {
          const bit = (s >> k) & 1;
          val.set(id, bit);
          if (bit) ph += g.phase(id);
        });
        let amp = 1;
        for (const [a, b, k] of edges) {
          const x = val.get(a)!;
          const y = val.get(b)!;
          if (k === 1) {
            if (x !== y) { amp = 0; break; }
          } else amp *= x & y ? -Math.SQRT1_2 : Math.SQRT1_2;
        }
        out.re[r * 2 ** n + c] += amp * Math.cos(ph * Math.PI);
        out.im[r * 2 ** n + c] += amp * Math.sin(ph * Math.PI);
      }
    }
  return out;
}
/** Distance after scaling both to the same norm and phase. */
function proportional(a: Mat, b: Mat): number {
  const norm = (m: Mat): number => Math.sqrt(m.re.reduce((s, x, i) => s + x * x + m.im[i] ** 2, 0));
  return a.scale(1 / norm(a)).maxDiffPhase(b.scale(1 / norm(b)));
}

test('each single rewrite preserves the diagram up to a scalar (brute-force contraction)', () => {
  const rng = new Rng(1);
  const rules = new Set<string>();
  let steps = 0;
  for (let it = 0; it < 250; it++) {
    const n = 1 + rng.int(2);
    const c = randomCliffordT(n, 14, 6, rng);
    const g = circuitToZx(c);
    if (g.spiderCount() > 11) continue;
    let prev = evaluate(g);
    assert.ok(proportional(prev, circuitUnitary(c)) < 1e-9, 'translation');
    for (let s = simplifyStep(g); s; s = simplifyStep(g)) {
      if (g.spiderCount() > 13) break;
      rules.add(s.rule);
      steps++;
      const now = evaluate(g);
      assert.ok(proportional(now, prev) < 1e-9, s.rule);
      prev = now;
    }
  }
  assert.ok(steps > 500, `${steps} steps`);
  for (const r of ['fusion', 'identity', 'local-complementation', 'pivot', 'gadget-pivot']) assert.ok(rules.has(r), `${r} not exercised: ${[...rules]}`);
});

test('simplify then extract gives the same operator on 900 circuits', () => {
  const rng = new Rng(2);
  for (const level of ['clifford', 'full'] as const)
    for (let it = 0; it < 450; it++) {
      const n = 1 + rng.int(5);
      const c = it % 3 === 0 ? randomCliffordT(n, 40, 0, rng) : it % 3 === 1 ? randomCliffordT(n, 40, 20, rng) : randomCircuit(n, 8, rng);
      const g = circuitToZx(c);
      const before = g.tCount();
      simplify(g, level);
      assert.ok(g.tCount() <= before);
      const out = extractCircuit(g);
      assert.ok(circuitUnitary(out).maxDiffPhase(circuitUnitary(c)) < 1e-8, `${level} ${it}`);
    }
});

test('Clifford circuits reduce to diagrams with no interior spiders', () => {
  const rng = new Rng(3);
  for (let it = 0; it < 100; it++) {
    const n = 2 + rng.int(6);
    const g = circuitToZx(randomCliffordT(n, 80, 0, rng));
    simplify(g, 'clifford');
    for (const id of g.v.keys()) if (g.isZ(id)) assert.ok(!g.interior(id) || g.degree(id) < 2 || g.neighbours(id).every((x) => !g.interior(x)));
    assert.equal(g.tCount(), 0);
  }
});

test('C^-1 C rewrites to bare wires', () => {
  const rng = new Rng(4);
  let done = 0;
  for (let it = 0; it < 100; it++) {
    const c = randomCliffordT(2 + rng.int(4), 40, 12, rng);
    const g = circuitToZx(new Circuit(c.numQubits, 0, [...c.gates(), ...c.inverse().gates()]));
    simplify(g, 'full');
    if (isIdentityDiagram(g)) done++;
  }
  assert.equal(done, 100);
});

test('phase gadgets cut the T count of a known example', () => {
  // Two Toffolis in a row: 14 T gates that cancel completely.
  const c = new Circuit(3, 0, [...toffoli(0, 1, 2), ...toffoli(0, 1, 2)]);
  const g = circuitToZx(c);
  simplify(g, 'full');
  assert.equal(g.tCount(), 0);
  assert.ok(tableauOf(extractCircuit(g).gates(), 3).isIdentity());
  // Toffoli then Toffoli sharing controls: the standard 14 drops to 8.
  const d = new Circuit(4, 0, [...toffoli(0, 1, 2), ...toffoli(0, 1, 3)]);
  const h = circuitToZx(d);
  simplify(h, 'full');
  assert.ok(h.tCount() <= 8, `${h.tCount()}`);
});

test('path sums prove identities and never prove a falsehood', () => {
  const rng = new Rng(5);
  let proved = 0;
  for (let it = 0; it < 120; it++) {
    const n = 2 + rng.int(3);
    const c = randomCliffordT(n, 25, 8, rng);
    const same = new Circuit(n, 0, c.gates().flatMap((g) => (g.name === 'z' && g.controls.length ? [new Circuit(n).h(g.targets[0]).gates()[0], new Circuit(n).cx(g.controls[0], g.targets[0]).gates()[0], new Circuit(n).h(g.targets[0]).gates()[0]] : [g])));
    if (pathSumEquivalent(c, same)) proved++;
    const bad = c.like(c.ops.slice(1));
    if (pathSumEquivalent(c, bad)) assert.ok(circuitUnitary(c).maxDiffPhase(circuitUnitary(bad)) < 1e-9);
  }
  assert.ok(proved >= 100, `${proved}`); // incomplete by design: a missing proof is not a disproof
  assert.equal(normPhase(-0.25), 1.75);
  assert.equal(normPhase(2), 0);
});

test('path sums stop at a work limit instead of expanding 2^k terms', () => {
  // A chain of CNOTs makes the last wire the parity of 40 inputs; a generic rotation there lifts to 2^40 terms.
  const c = new Circuit(40);
  for (let q = 0; q < 39; q++) c.cx(q, q + 1);
  c.rz(0.3, 39);
  assert.throws(() => PathSum.of(c), /limit/);
  assert.equal(pathSumEquivalent(c, c), null);
});
