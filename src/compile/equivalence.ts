import { Circuit, inverseOp, type GateOp } from '../core/circuit.ts';
import { cliffordPrims } from '../core/clifford.ts';
import { Rng } from '../core/rng.ts';
import { ddEquivalent } from '../sim/dd.ts';
import { pathSumEquivalent } from '../sim/pathsum.ts';
import { circuitUnitary, StateVector } from '../sim/statevector.ts';
import { circuitToZx } from '../zx/graph.ts';
import { extractCircuit } from '../zx/extract.ts';
import { isIdentityDiagram, simplify } from '../zx/simplify.ts';
import { lowerGate } from './lower.ts';
import { tableauOf } from './clifford.ts';

export interface Verdict {
  /** null means undecided. */
  equal: boolean | null;
  method: 'stabilizer' | 'zx' | 'path-sum' | 'decision-diagram' | 'dense' | 'random-stimuli';
  /** exact: symbolic or integer argument. numerical: floating-point comparison of complete operators.
   *  evidence: agreement on sampled inputs only. */
  strength: 'exact' | 'numerical' | 'evidence';
  detail: string;
}

/** Compare two circuits of gates up to a global phase. */
export function checkEquivalence(a: Circuit, b: Circuit, seed = 1): Verdict {
  if (a.numQubits !== b.numQubits) return { equal: false, method: 'dense', strength: 'exact', detail: `qubit counts differ: ${a.numQubits} and ${b.numQubits}` };
  if (!a.isUnitary() || !b.isUnitary()) throw new Error('equivalence checking needs circuits of gates; measurements are compared by certifySegments');
  const n = a.numQubits;
  const ga = a.gates();
  const gb = b.gates();
  if (ga.every((g) => cliffordPrims(g)) && gb.every((g) => cliffordPrims(g))) {
    const equal = tableauOf(ga, n).equals(tableauOf(gb, n));
    return { equal, method: 'stabilizer', strength: 'exact', detail: 'both circuits are Clifford; the images of every X and Z were compared' };
  }
  const joined = new Circuit(n, 0, [...ga, ...[...gb].reverse().map(inverseOp)]);
  // Quick refutation by running both on a few random product states.
  if (n <= 14) {
    const bad = stimuli(ga, gb, n, new Rng(seed), 2);
    if (bad !== null) return { equal: false, method: 'random-stimuli', strength: 'numerical', detail: `a random input gives overlap ${bad.toFixed(6)} instead of 1` };
  }
  if (joined.ops.length < 4000) {
    const g = circuitToZx(joined);
    const before = g.spiderCount();
    simplify(g, 'full');
    if (isIdentityDiagram(g)) return { equal: true, method: 'zx', strength: 'exact', detail: `B^-1 A rewrote from ${before} spiders to bare wires` };
    if (g.tCount() === 0) {
      // Only Clifford structure is left: extract it and compare tableaus.
      try {
        const equal = tableauOf(extractCircuit(g).gates(), n).isIdentity();
        return { equal, method: 'zx', strength: 'exact', detail: `B^-1 A rewrote to a Clifford diagram that is ${equal ? '' : 'not '}the identity` };
      } catch {
        // No circuit could be extracted; fall through to the other methods.
      }
    }
    if (pathSumEquivalent(a, b)) return { equal: true, method: 'path-sum', strength: 'exact', detail: 'the sum over paths of B^-1 A reduced to the identity' };
  }
  if (n <= 8) {
    const d = circuitUnitary(a).maxDiffPhase(circuitUnitary(b));
    return { equal: d < 1e-8, method: 'dense', strength: 'numerical', detail: `largest entry difference ${d.toExponential(2)}` };
  }
  const small = (gs: GateOp[]): Circuit => new Circuit(n, 0, gs.flatMap((g) => (g.targets.length > 2 ? lowerGate(g, n) : [g])));
  const r = n <= 24 && ga.length + gb.length < 3000 ? ddEquivalent(small(ga), small(gb), 20_000) : null;
  if (r) return { equal: r.equal, method: 'decision-diagram', strength: 'numerical', detail: `diagram of B^-1 A peaked at ${r.peak} nodes` };
  if (n <= 18) {
    const bad = stimuli(ga, gb, n, new Rng(seed + 1), 6);
    return bad === null
      ? { equal: true, method: 'random-stimuli', strength: 'evidence', detail: 'six random product states give equal outputs' }
      : { equal: false, method: 'random-stimuli', strength: 'numerical', detail: `a random input gives overlap ${bad.toFixed(6)}` };
  }
  return { equal: null, method: 'zx', strength: 'evidence', detail: 'rewriting did not finish and the circuit is too wide to simulate' };
}

function stimuli(a: GateOp[], b: GateOp[], n: number, rng: Rng, count: number): number | null {
  for (let k = 0; k < count; k++) {
    const s = new StateVector(n);
    for (let q = 0; q < n; q++) s.apply({ kind: 'gate', name: 'u', params: [Math.acos(2 * rng.next() - 1), 2 * Math.PI * rng.next(), 2 * Math.PI * rng.next()], targets: [q], controls: [] });
    const t = s.clone();
    for (const g of a) s.apply(g);
    for (const g of b) t.apply(g);
    const [x, y] = s.inner(t);
    const f = Math.hypot(x, y) / Math.sqrt(s.norm() * t.norm());
    if (Math.abs(f - 1) > 1e-8) return f;
  }
  return null;
}
