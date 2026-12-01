import { Circuit, inverseOp, opMatrix, type GateOp, type Op } from '../core/circuit.ts';
import { Mat } from '../core/matrix.ts';
import { blockUnitary } from '../sim/statevector.ts';
import { cnotCost, kak, mergePhase, synth2 } from './kak.ts';
import { gate, phase, phaseGate, synth1, wrap } from './onequbit.ts';

const Z_ANGLE: Record<string, number> = { z: Math.PI, s: Math.PI / 2, sdg: -Math.PI / 2, t: Math.PI / 4, tdg: -Math.PI / 4 };
const X_LIKE = new Set(['x', 'rx', 'sx', 'sxdg', 'rxx']);
const Z_LIKE = new Set(['z', 's', 'sdg', 't', 'tdg', 'p', 'rz', 'rzz', 'gphase', 'id']);

/** The Pauli axis along which a gate acts on one of its qubits, or null. */
function axis(g: GateOp, q: number): 'X' | 'Z' | null {
  if (g.controls.includes(q) || Z_LIKE.has(g.name)) return 'Z';
  return X_LIKE.has(g.name) ? 'X' : null;
}
const support = (g: GateOp): number[] => [...g.targets, ...g.controls];

function commute(a: GateOp, b: GateOp): boolean {
  for (const q of support(a)) {
    if (!support(b).includes(q)) continue;
    const x = axis(a, q);
    if (x === null || x !== axis(b, q)) return false;
  }
  return true;
}
const sameSet = (a: number[], b: number[]): boolean => a.length === b.length && a.every((x) => b.includes(x));
const SYMMETRIC = new Set(['swap', 'iswap', 'iswapdg', 'rxx', 'ryy', 'rzz']);
function sameSite(a: GateOp, b: GateOp): boolean {
  const diagonal = a.name === b.name && ['z', 'p', 's', 't', 'sdg', 'tdg', 'gphase'].includes(a.name);
  if (diagonal && a.controls.length + a.targets.length > 1) return sameSet(support(a), support(b));
  if (!sameSet(a.controls, b.controls)) return false;
  return SYMMETRIC.has(a.name) ? sameSet(a.targets, b.targets) : a.targets.length === b.targets.length && a.targets.every((t, i) => t === b.targets[i]);
}

/** Merge two gates into fewer, or return null. */
function merge(a: GateOp, b: GateOp): GateOp[] | null {
  if (a.name === 'unitary' || b.name === 'unitary') return null;
  if (a.controls.length === 0 && b.controls.length === 0 && a.targets.length === 1 && b.targets.length === 1 && a.targets[0] === b.targets[0]) {
    const za = a.name in Z_ANGLE ? Z_ANGLE[a.name] : a.name === 'p' || a.name === 'rz' ? a.params[0] : null;
    const zb = b.name in Z_ANGLE ? Z_ANGLE[b.name] : b.name === 'p' || b.name === 'rz' ? b.params[0] : null;
    if (za !== null && zb !== null) {
      const ph = (a.name === 'rz' ? -a.params[0] / 2 : 0) + (b.name === 'rz' ? -b.params[0] / 2 : 0);
      const both = phaseGate(za + zb, a.targets[0]);
      if (both.length >= 2) return null;
      return ph ? [...both, phase(ph)] : both;
    }
  }
  if (!sameSite(a, b)) return null;
  const inv = inverseOp(a);
  if (inv.name === b.name && inv.params.every((p, i) => Math.abs(p - b.params[i]) < 1e-13)) return [];
  if (a.name === b.name && ['rx', 'ry', 'rz', 'rxx', 'ryy', 'rzz', 'p', 'gphase'].includes(a.name)) {
    const s = a.params[0] + b.params[0];
    const period = a.name === 'p' || a.name === 'gphase' ? 2 * Math.PI : 4 * Math.PI;
    const r = s % period;
    return Math.abs(r) < 1e-13 || Math.abs(Math.abs(r) - period) < 1e-13 ? [] : [{ ...a, params: [s] }];
  }
  return null;
}

/** Cancel and merge gates, looking back past gates that commute. */
export function peephole(gates: readonly GateOp[], window = 60): GateOp[] {
  let list = mergePhase([...gates]);
  for (let pass = 0; pass < 20; pass++) {
    const out: GateOp[] = [];
    let changed = false;
    for (const g of list) {
      if (g.name === 'id') {
        changed = true;
        continue;
      }
      let done = false;
      if (!(g.name === 'gphase' && g.controls.length === 0))
        for (let k = out.length - 1; k >= 0 && k >= out.length - window; k--) {
          const m = merge(out[k], g);
          if (m) {
            out.splice(k, 1, ...m);
            changed = done = true;
            break;
          }
          if (!commute(out[k], g)) break;
        }
      if (!done) out.push(g);
    }
    list = mergePhase(out);
    if (!changed) break;
  }
  return list;
}

/** Multiply runs of one-qubit gates into a single gate. */
export function fuseOneQubit(gates: readonly GateOp[]): GateOp[] {
  const out: GateOp[] = [];
  const pending = new Map<number, GateOp[]>();
  const flush = (q: number): void => {
    const run = pending.get(q);
    if (!run) return;
    pending.delete(q);
    if (run.length === 1) return void out.push(run[0]);
    let m = Mat.id(2);
    for (const g of run) m = opMatrix(g).mul(m);
    const s = synth1(m, q);
    out.push(...(s.filter((g) => g.name !== 'gphase').length < run.length ? s : run));
  };
  for (const g of gates) {
    if (g.controls.length === 0 && g.targets.length === 1) {
      const q = g.targets[0];
      pending.set(q, [...(pending.get(q) ?? []), g]);
      continue;
    }
    for (const q of support(g)) flush(q);
    out.push(g);
  }
  for (const q of [...pending.keys()]) flush(q);
  return mergePhase(out);
}

/** Collect maximal blocks on pairs of qubits and replace each by its KAK form when that saves CNOTs. */
export function resynthBlocks(gates: readonly GateOp[]): GateOp[] {
  interface Block { qs: [number, number]; gates: GateOp[] }
  const out: GateOp[] = [];
  const active = new Map<number, Block>();
  const loose = new Map<number, GateOp[]>();
  const close = (b: Block): void => {
    for (const q of b.qs) active.delete(q);
    const cost = b.gates.filter((g) => support(g).length === 2).reduce((s, g) => s + (g.name === 'swap' ? 3 : g.name === 'x' || g.name === 'z' ? 1 : 2), 0);
    if (cost > 1) {
      const u = blockUnitary(b.gates, b.qs).matrix!;
      if (cnotCost(kak(u)) < cost) return void out.push(...synth2(u, b.qs));
    }
    out.push(...b.gates);
  };
  const flushLoose = (q: number): GateOp[] => {
    const l = loose.get(q) ?? [];
    loose.delete(q);
    return l;
  };
  for (const g of gates) {
    const qs = support(g);
    if (qs.length === 0) out.push(g);
    else if (qs.length === 1) {
      const b = active.get(qs[0]);
      if (b) b.gates.push(g);
      else loose.set(qs[0], [...(loose.get(qs[0]) ?? []), g]);
    } else if (qs.length === 2) {
      const a = active.get(qs[0]);
      const b = active.get(qs[1]);
      if (a && a === b) a.gates.push(g);
      else {
        if (a) close(a);
        if (b) close(b);
        const block: Block = { qs: [qs[0], qs[1]], gates: [...flushLoose(qs[0]), ...flushLoose(qs[1]), g] };
        active.set(qs[0], block);
        active.set(qs[1], block);
      }
    } else {
      for (const q of qs) {
        const b = active.get(q);
        if (b) close(b);
      }
      for (const q of qs) out.push(...flushLoose(q));
      out.push(g);
    }
  }
  for (const b of new Set(active.values())) close(b);
  for (const q of [...loose.keys()]) out.push(...flushLoose(q));
  return mergePhase(out);
}

/** Apply a gate-list pass to every maximal unitary run of a circuit, including inside classical control. */
export function mapSegments(c: Circuit, f: (gates: GateOp[]) => GateOp[]): Circuit {
  const walk = (ops: readonly Op[]): Op[] => {
    const out: Op[] = [];
    let run: GateOp[] = [];
    const flush = (): void => {
      if (run.length) out.push(...f(run));
      run = [];
    };
    for (const o of ops) {
      if (o.kind === 'gate') {
        run.push(o);
        continue;
      }
      flush();
      if (o.kind === 'if') out.push({ ...o, then: walk(o.then), else: walk(o.else) });
      else if (o.kind === 'while') out.push({ ...o, body: walk(o.body) });
      else out.push(o);
    }
    flush();
    return out;
  };
  return c.like(walk(c.ops));
}

/** One-qubit matrix over rz and sx: rz(f + pi) sx rz(t + pi) sx rz(l), with the phase fixed from the matrices. */
function zsxOne(m: Mat, q: number): GateOp[] {
  const seq: GateOp[] = [];
  for (const g of synth1(m, q)) {
    if (g.name === 'p') seq.push(gate('rz', [q], g.params));
    if (g.name !== 'u') continue;
    const [t, f, l] = g.params;
    const rz = (a: number): GateOp[] => (Math.abs(wrap(a)) < 1e-12 ? [] : [gate('rz', [q], [wrap(a)])]);
    if (Math.abs(wrap(t - Math.PI / 2)) < 1e-12) seq.push(...rz(l - Math.PI / 2), gate('sx', [q]), ...rz(f + Math.PI / 2));
    else seq.push(...rz(l), gate('sx', [q]), ...rz(t + Math.PI), gate('sx', [q]), ...rz(f + Math.PI));
  }
  let got = Mat.id(2);
  for (const x of seq) got = opMatrix(x).mul(got);
  const t = got.dagger().mul(m).trace();
  return [...seq, phase(Math.atan2(t[1], t[0]))];
}

/** Rewrite every one-qubit gate over rz and sx, and every CNOT over cz when asked. */
export function toZsx(gates: readonly GateOp[], native: 'cx' | 'cz' = 'cx'): GateOp[] {
  const out: GateOp[] = [];
  for (const g of gates) {
    if (g.controls.length === 0 && g.targets.length === 1) out.push(...zsxOne(opMatrix(g), g.targets[0]));
    else if (native === 'cz' && g.name === 'x' && g.controls.length === 1) {
      const h = zsxOne(opMatrix(gate('h', [0])), g.targets[0]);
      out.push(...h, gate('z', g.targets, [], g.controls), ...h);
    } else out.push(g);
  }
  return mergePhase(out);
}
