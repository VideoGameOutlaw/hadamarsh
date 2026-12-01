import { opMatrix, type GateOp } from '../core/circuit.ts';
import { eigUnitary } from '../core/linalg.ts';
import { cx, gate, phaseGate, synth1, wrap } from './onequbit.ts';

/** Toffoli with six CNOTs. */
export function toffoli(a: number, b: number, t: number): GateOp[] {
  const T = (q: number): GateOp => gate('t', [q]);
  const D = (q: number): GateOp => gate('tdg', [q]);
  return [gate('h', [t]), cx(b, t), D(t), cx(a, t), T(t), cx(b, t), D(t), cx(a, t), T(b), T(t), gate('h', [t]), cx(a, b), T(a), D(b), cx(a, b)];
}

/** Multi-controlled X. `dirty` qubits may hold any state and are returned unchanged. */
export function mcx(cs: readonly number[], t: number, dirty: readonly number[]): GateOp[] {
  const k = cs.length;
  if (k === 0) return [gate('x', [t])];
  if (k === 1) return [cx(cs[0], t)];
  if (k === 2) return toffoli(cs[0], cs[1], t);
  const free = dirty.filter((q) => q !== t && !cs.includes(q));
  if (free.length >= k - 2) {
    // Barenco et al. lemma 7.2: a V of Toffolis over borrowed qubits, done twice so the borrowed state cancels.
    const a = free.slice(0, k - 2);
    const rung = (i: number): GateOp[] => toffoli(cs[i], i === 1 ? cs[0] : a[i - 2], a[i - 1]);
    // rung(i) for i = 1..k-2 writes a[i-1]; the top rung writes t.
    const top = (): GateOp[] => toffoli(cs[k - 1], a[k - 3], t);
    const down: GateOp[] = [];
    for (let i = k - 2; i >= 1; i--) down.push(...rung(i));
    const up: GateOp[] = [];
    for (let i = 2; i <= k - 2; i++) up.push(...rung(i));
    const v = [...down, ...up];
    return [...top(), ...v, ...top(), ...v];
  }
  if (free.length >= 1) {
    // Lemma 7.3: split across one borrowed qubit.
    const m = Math.ceil((k + 1) / 2);
    const d = free[0];
    const lo = cs.slice(0, m);
    const hi = [...cs.slice(m), d];
    const p = mcx(lo, d, [...cs.slice(m), t]);
    const q = mcx(hi, t, lo);
    return [...p, ...q, ...p, ...q];
  }
  return [gate('h', [t]), ...mcPhase(Math.PI, cs, t), gate('h', [t])];
}

/** Multi-controlled phase without clean ancillas (quadratic CNOT count). */
export function mcPhase(a: number, cs: readonly number[], t: number): GateOp[] {
  if (Math.abs(wrap(a)) < 1e-12) return [];
  if (cs.length === 0) return phaseGate(a, t);
  const c = cs[cs.length - 1];
  const rest = cs.slice(0, -1);
  const half = a / 2;
  if (rest.length === 0) return [...phaseGate(half, c), cx(c, t), ...phaseGate(-half, t), cx(c, t), ...phaseGate(half, t)];
  if (rest.length === 1 && Math.abs(Math.abs(wrap(a)) - Math.PI) < 1e-12) return [gate('h', [t]), ...toffoli(rest[0], c, t), gate('h', [t])];
  const flip = mcx(rest, c, [t]);
  return [...mcPhase(half, [c], t), ...flip, ...mcPhase(-half, [c], t), ...flip, ...mcPhase(half, rest, t)];
}

/** Expand a gate with controls into one-qubit gates and CNOTs (or smaller controlled gates that expand again). */
export function expandControls(g: GateOp, dirty: readonly number[] = []): GateOp[] | null {
  const cs = g.controls;
  const [q, r] = g.targets;
  if (cs.length === 0) return null;
  switch (g.name) {
    case 'id': return [];
    case 'gphase': return mcPhase(g.params[0], cs.slice(0, -1), cs[cs.length - 1]);
    case 'x': return cs.length === 1 ? null : mcx(cs, q, dirty);
    case 'z': return cs.length === 1 ? [gate('h', [q]), cx(cs[0], q), gate('h', [q])] : cs.length === 2 ? [gate('h', [q]), ...toffoli(cs[0], cs[1], q), gate('h', [q])] : mcPhase(Math.PI, cs, q);
    case 's': case 'sdg': case 't': case 'tdg': case 'p': {
      const a = { s: Math.PI / 2, sdg: -Math.PI / 2, t: Math.PI / 4, tdg: -Math.PI / 4, p: g.params[0] }[g.name];
      return mcPhase(a!, cs, q);
    }
    case 'rz': case 'ry':
      if (cs.length === 1) return [gate(g.name, [q], [g.params[0] / 2]), cx(cs[0], q), gate(g.name, [q], [-g.params[0] / 2]), cx(cs[0], q)];
      break;
    case 'swap': return [cx(r, q), gate('x', [r], [], [...cs, q]), cx(r, q)];
    case 'iswap': case 'iswapdg': {
      const s = g.name === 'iswap' ? 's' : 'sdg';
      const parts = [gate(s, [q], [], cs), gate(s, [r], [], cs), gate('z', [r], [], [...cs, q]), gate('swap', [q, r], [], cs)];
      return g.name === 'iswap' ? parts : parts.reverse();
    }
    case 'rzz': return [cx(q, r), gate('rz', [r], g.params, cs), cx(q, r)];
    case 'rxx': return [gate('h', [q]), gate('h', [r]), gate('rzz', [q, r], g.params, cs), gate('h', [q]), gate('h', [r])];
    case 'ryy': {
      const pre = [q, r].flatMap((w) => [gate('sdg', [w]), gate('h', [w])]);
      const post = [q, r].flatMap((w) => [gate('h', [w]), gate('s', [w])]);
      return [...pre, gate('rzz', [q, r], g.params, cs), ...post];
    }
    default: break;
  }
  if (g.name === 'unitary' && g.targets.length !== 1) return null;
  // U = V diag(e^{ia}, e^{ib}) V^dagger
  const { d, v } = eigUnitary(opMatrix(g));
  const a = Math.atan2(d[0][1], d[0][0]);
  const b = Math.atan2(d[1][1], d[1][0]);
  return [
    ...synth1(v.dagger(), q),
    ...mcPhase(b - a, cs, q),
    ...(Math.abs(wrap(a)) > 1e-12 ? mcPhase(a, cs.slice(0, -1), cs[cs.length - 1]) : []),
    ...synth1(v, q),
  ];
}

/** Expand an uncontrolled two-qubit base gate. */
export function expandTwo(g: GateOp): GateOp[] | null {
  const [q, r] = g.targets;
  if (g.controls.length) return null;
  switch (g.name) {
    case 'swap': return [cx(q, r), cx(r, q), cx(q, r)];
    case 'iswap': return [gate('s', [q]), gate('s', [r]), gate('h', [q]), cx(q, r), cx(r, q), gate('h', [r])];
    case 'iswapdg': return [gate('h', [r]), cx(r, q), cx(q, r), gate('h', [q]), gate('sdg', [q]), gate('sdg', [r])];
    case 'rzz': return [cx(q, r), gate('rz', [r], g.params), cx(q, r)];
    case 'rxx': case 'ryy': return expandRot(g);
    default: return null;
  }
}
function expandRot(g: GateOp): GateOp[] {
  const [q, r] = g.targets;
  const pre = g.name === 'rxx' ? [gate('h', [q]), gate('h', [r])] : [q, r].flatMap((w) => [gate('sdg', [w]), gate('h', [w])]);
  const post = g.name === 'rxx' ? [gate('h', [q]), gate('h', [r])] : [q, r].flatMap((w) => [gate('h', [w]), gate('s', [w])]);
  return [...pre, cx(q, r), gate('rz', [r], g.params), cx(q, r), ...post];
}
