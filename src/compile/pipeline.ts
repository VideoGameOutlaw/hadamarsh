import { Circuit, opMatrix, type GateOp, type Op } from '../core/circuit.ts';
import { circuitUnitary } from '../sim/statevector.ts';
import { circuitToZx } from '../zx/graph.ts';
import { extractCircuit } from '../zx/extract.ts';
import { simplify } from '../zx/simplify.ts';
import { cliffordPrims } from '../core/clifford.ts';
import { resynthClifford } from './clifford.ts';
import { checkEquivalence, type Verdict } from './equivalence.ts';
import { gridsynth } from './gridsynth.ts';
import { lower } from './lower.ts';
import { fuseOneQubit, mapSegments, peephole, resynthBlocks, toZsx } from './peephole.ts';
import { mergePhase } from './kak.ts';
import { gate, phase, phaseGate, wrap, zyz } from './onequbit.ts';
import { parseDevice, respects, route, unroute, type Routed } from './route.ts';

export interface CompileOptions {
  level?: 0 | 1 | 2 | 3;
  basis?: 'cx' | 'zsx' | 'cz' | 'clifford+t';
  epsilon?: number;
  device?: string;
  seed?: number;
  certify?: boolean;
}
export interface PassReport {
  pass: string;
  gates: number;
  twoQubit: number;
  t: number;
  depth: number;
  verdicts: Verdict[];
  ms: number;
}
export interface Compiled {
  circuit: Circuit;
  reports: PassReport[];
  routed: Routed | null;
  /** Sum of the per-rotation error bounds when rotations were approximated. */
  errorBound: number;
  certified: boolean;
}

const stats = (c: Circuit): Pick<PassReport, 'gates' | 'twoQubit' | 't' | 'depth'> => ({
  gates: c.gates().filter((g) => g.name !== 'gphase').length, twoQubit: c.twoQubitCount(), t: c.tCount(), depth: c.depth(),
});

/** Maximal unitary runs, in order, for segment-by-segment certification. */
function segments(c: Circuit): GateOp[][] {
  const out: GateOp[][] = [];
  const walk = (ops: readonly Op[]): void => {
    let run: GateOp[] = [];
    const flush = (): void => void out.push(run.splice(0));
    for (const o of ops) {
      if (o.kind === 'gate') run.push(o);
      else {
        flush();
        if (o.kind === 'if') { walk(o.then); walk(o.else); }
        if (o.kind === 'while') walk(o.body);
      }
    }
    flush();
    run = [];
  };
  walk(c.ops);
  return out;
}

/** Compare two circuits with the same classical skeleton by comparing each unitary segment. */
export function certifySegments(a: Circuit, b: Circuit): Verdict[] {
  const x = segments(a);
  const y = segments(b);
  if (x.length !== y.length) return [{ equal: false, method: 'dense', strength: 'exact', detail: 'the classical skeletons differ' }];
  const out: Verdict[] = [];
  x.forEach((s, i) => {
    if (!s.length && !y[i].length) return;
    // Only the qubits a segment touches matter.
    const used = [...new Set([...s, ...y[i]].flatMap((g) => [...g.targets, ...g.controls]))].sort((p, q) => p - q);
    const pos = new Map(used.map((q, k) => [q, k]));
    const squeeze = (gs: GateOp[]): Circuit => new Circuit(used.length, 0, gs.map((g) => ({ ...g, targets: g.targets.map((q) => pos.get(q)!), controls: g.controls.map((q) => pos.get(q)!) })));
    // A controlled branch makes a segment's global phase irrelevant too: it is applied classically.
    out.push(checkEquivalence(squeeze(s), squeeze(y[i])));
  });
  return out;
}

/** ZX optimisation of a unitary run; falls back to the input when extraction fails or does not help. */
export function zxOptimise(gates: GateOp[], n: number): GateOp[] {
  const c = new Circuit(n, 0, gates);
  const cost = (g: GateOp[]): [number, number, number] => {
    const k = new Circuit(n, 0, g);
    return [k.tCount(), k.twoQubitCount(), g.length];
  };
  let best = gates;
  for (const level of ['clifford', 'full'] as const) {
    const g = circuitToZx(c);
    simplify(g, level);
    let out: GateOp[];
    try {
      out = peephole(lower(extractCircuit(g)).gates());
    } catch {
      continue;
    }
    const [t0, c0, g0] = cost(best);
    const [t1, c1, g1] = cost(out);
    if (t1 < t0 ? c1 <= 2 * c0 + 4 : t1 === t0 && (c1 < c0 || (c1 === c0 && g1 < g0))) best = out;
  }
  return best;
}

/** Replace every non-Clifford rotation by a Clifford+T word of the requested precision. */
export function toCliffordT(gates: readonly GateOp[], eps: number): { gates: GateOp[]; bound: number } {
  const out: GateOp[] = [];
  let bound = 0;
  const cache = new Map<string, ReturnType<typeof gridsynth>>();
  const rz = (a: number, q: number): void => {
    const k = Math.round(a / (Math.PI / 4));
    if (Math.abs(a - (k * Math.PI) / 4) < 1e-12) {
      out.push(...phaseGate(wrap((k * Math.PI) / 4), q), phase(-a / 2));
      return;
    }
    const key = wrap(a).toPrecision(15);
    let r = cache.get(key);
    if (!r) {
      r = gridsynth(wrap(a), eps);
      cache.set(key, r);
    }
    bound += r.error;
    for (const g of r.gates) out.push(gate(g, [q]));
    out.push(phase((r.phase8 * Math.PI) / 4 + (Math.abs(a - wrap(a)) > 1e-9 ? Math.PI : 0)));
  };
  for (const g of gates) {
    if (g.controls.length || g.targets.length !== 1 || ['t', 'tdg'].includes(g.name) || (cliffordPrims(g) && !['u', 'rx', 'ry', 'rz', 'p'].includes(g.name))) {
      out.push(g);
      continue;
    }
    const q = g.targets[0];
    const { alpha, beta, gamma, delta } = zyz(opMatrix(g));
    if (Math.abs(gamma) < 1e-12) rz(beta + delta, q);
    else {
      // Ry(c) = S H Rz(c) H S^dagger up to no phase.
      rz(delta - Math.PI / 2, q);
      out.push(gate('h', [q]));
      rz(gamma, q);
      out.push(gate('h', [q]));
      rz(beta + Math.PI / 2, q);
    }
    out.push(phase(alpha));
  }
  return { gates: peephole(mergePhase(out)), bound };
}

export function compile(input: Circuit, opt: CompileOptions = {}): Compiled {
  const level = opt.level ?? 2;
  const basis = opt.basis ?? 'cx';
  const certify = opt.certify ?? true;
  const reports: PassReport[] = [];
  let cur = input;
  let errorBound = 0;
  let routed: Routed | null = null;
  const pass = (name: string, f: (c: Circuit) => Circuit, check: (before: Circuit, after: Circuit) => Verdict[] = certifySegments): void => {
    const t0 = performance.now();
    const next = f(cur);
    const ms = performance.now() - t0;
    const verdicts = certify ? check(cur, next) : [];
    const bad = verdicts.find((v) => v.equal === false);
    if (bad) throw new Error(`pass ${name} changed the circuit (${bad.method}: ${bad.detail})`);
    reports.push({ pass: name, ...stats(next), verdicts, ms });
    cur = next;
  };
  pass('lower', lower);
  if (level >= 1) pass('peephole', (c) => mapSegments(c, (g) => peephole(g)));
  if (level >= 3) {
    pass('zx', (c) => mapSegments(c, (g) => zxOptimise(g, c.numQubits)));
    pass('clifford', (c) => mapSegments(c, (g) => (g.every((x) => cliffordPrims(x)) ? resynthClifford(new Circuit(c.numQubits, 0, g)).gates() : g)));
  }
  if (level >= 2 && basis !== 'clifford+t') pass('two-qubit blocks', (c) => mapSegments(c, (g) => peephole(resynthBlocks(g))));
  if (opt.device) {
    const dev = parseDevice(opt.device);
    pass('route', (c) => {
      routed = route(c, dev, opt.seed ?? 1);
      if (!respects(routed.circuit, dev)) throw new Error('router produced a gate off the device');
      return routed.circuit;
    }, (before) => {
      const r = routed!;
      if (!before.isUnitary()) {
        const only = (c: Circuit): Circuit => new Circuit(c.numQubits, 0, c.gates());
        // Terminal or not, measurements sit on the same logical qubit; compare the gate content when it is unitary-first.
        const k = before.ops.findIndex((o) => o.kind !== 'gate' && o.kind !== 'barrier');
        if (before.ops.slice(k).some((o) => o.kind === 'gate')) return [{ equal: null, method: 'zx', strength: 'evidence', detail: 'routing around mid-circuit measurement is not certified' }];
        return [checkRoute(only(before), { ...r, circuit: only(r.circuit) })];
      }
      return [checkRoute(before, r)];
    });
    pass('swap lowering', lower);
    if (level >= 1) pass('peephole', (c) => mapSegments(c, (g) => peephole(g)));
  }
  if (basis === 'clifford+t')
    pass('clifford+t', (c) => mapSegments(c, (g) => {
      const r = toCliffordT(g, opt.epsilon ?? 1e-6);
      errorBound += r.bound;
      return r.gates;
    }), (a, b) => {
      if (!a.isUnitary() || a.numQubits > 8) return [{ equal: null, method: 'dense', strength: 'evidence', detail: `approximate pass; summed error bound ${errorBound.toExponential(2)}` }];
      const d = circuitUnitary(a).maxDiffPhase(circuitUnitary(b));
      return [{ equal: d <= errorBound + 1e-7, method: 'dense', strength: 'numerical', detail: `largest entry difference ${d.toExponential(2)}, bound ${errorBound.toExponential(2)}` }];
    });
  else if (basis !== 'cx') pass(`basis ${basis}`, (c) => mapSegments(c, (g) => toZsx(fuseOneQubit(g), basis === 'cz' ? 'cz' : 'cx')));
  else if (level >= 2) pass('one-qubit fusion', (c) => mapSegments(c, (g) => fuseOneQubit(g)));
  return { circuit: cur, reports, routed, errorBound, certified: certify && reports.every((r) => r.verdicts.every((v) => v.equal === true)) };
}

function checkRoute(before: Circuit, r: Routed): Verdict {
  const wide = unroute(r, before);
  // Ancilla wires are permuted among themselves by swaps, so compare on the logical qubits with ancillas at |0>.
  const padded = new Circuit(wide.numQubits, 0, before.gates());
  const all = checkEquivalence(padded, wide);
  if (all.equal || wide.numQubits === before.numQubits) return all;
  return checkEquivalence(padded, fixAncillas(wide, before.numQubits));
}

/** Append swaps that return ancilla wires to their own labels, found by tracking the swaps alone. */
function fixAncillas(wide: Circuit, logical: number): Circuit {
  const n = wide.numQubits;
  const at = Array.from({ length: n }, (_, i) => i);
  for (const g of wide.gates()) if (g.name === 'swap') [at[g.targets[0]], at[g.targets[1]]] = [at[g.targets[1]], at[g.targets[0]]];
  const out = new Circuit(n, 0, wide.gates().slice());
  const cur = at.slice();
  for (let w = logical; w < n; w++)
    while (cur[w] !== w && cur[w] >= logical) {
      const t = cur[w];
      out.swap(w, t);
      [cur[w], cur[t]] = [cur[t], cur[w]];
    }
  return out;
}
