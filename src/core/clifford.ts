import type { GateOp } from './circuit.ts';

/** Primitive Clifford generators. */
export type Prim = readonly ['h', number] | readonly ['s', number] | readonly ['x', number] | readonly ['z', number] | readonly ['cx', number, number] | readonly ['cz', number, number];

const quarter = (a: number): number | null => {
  const k = Math.round(a / (Math.PI / 2));
  return Math.abs(a - k * (Math.PI / 2)) < 1e-9 ? ((k % 4) + 4) % 4 : null;
};
const rzQ = (k: number, q: number): Prim[] => (k === 0 ? [] : k === 1 ? [['s', q]] : k === 2 ? [['z', q]] : [['z', q], ['s', q]]);
const ryQ = (k: number, q: number): Prim[] =>
  k === 0 ? [] : k === 1 ? [['z', q], ['h', q]] : k === 2 ? [['z', q], ['x', q]] : [['h', q], ['z', q]];

/** Write a gate as Clifford generators, correct up to global phase, or return null if it is not Clifford. */
export function cliffordPrims(g: GateOp): Prim[] | null {
  const [q, r] = g.targets;
  if (g.controls.length === 0)
    switch (g.name) {
      case 'id': case 'gphase': return [];
      case 'x': return [['x', q]];
      case 'y': return [['z', q], ['x', q]];
      case 'z': return [['z', q]];
      case 'h': return [['h', q]];
      case 's': return [['s', q]];
      case 'sdg': return [['z', q], ['s', q]];
      case 'sx': return [['h', q], ['s', q], ['h', q]];
      case 'sxdg': return [['h', q], ['z', q], ['s', q], ['h', q]];
      case 'p': case 'rz': {
        const k = quarter(g.params[0]);
        return k === null ? null : rzQ(k, q);
      }
      case 'rx': {
        const k = quarter(g.params[0]);
        return k === null ? null : [['h', q], ...rzQ(k, q), ['h', q]];
      }
      case 'ry': {
        const k = quarter(g.params[0]);
        return k === null ? null : ryQ(k, q);
      }
      case 'u': {
        const [t, f, l] = g.params.map(quarter);
        if (t === null || t === undefined) return null;
        if (t === 0 || t === 2) {
          // Diagonal or anti-diagonal: only a combined angle matters.
          const k = quarter(t === 0 ? g.params[1] + g.params[2] : g.params[1] - g.params[2]);
          if (k === null) return null;
          return t === 0 ? rzQ(k, q) : [...ryQ(2, q), ...rzQ(k, q)];
        }
        return f === null || l === null ? null : [...rzQ(l, q), ...ryQ(t, q), ...rzQ(f, q)];
      }
      case 'swap': return [['cx', q, r], ['cx', r, q], ['cx', q, r]];
      case 'iswap': return [['s', q], ['s', r], ['cz', q, r], ['cx', q, r], ['cx', r, q], ['cx', q, r]];
      case 'iswapdg': return [['cx', q, r], ['cx', r, q], ['cx', q, r], ['cz', q, r], ['z', q], ['s', q], ['z', r], ['s', r]];
      case 'rzz': case 'rxx': case 'ryy': {
        const k = quarter(g.params[0]);
        if (k === null) return null;
        const core: Prim[] = [['cx', q, r], ...rzQ(k, r), ['cx', q, r]];
        if (g.name === 'rzz') return core;
        const had: Prim[] = [['h', q], ['h', r]];
        if (g.name === 'rxx') return [...had, ...core, ...had];
        // Map Y to Z with S^dagger then H, and undo it afterwards.
        return [['z', q], ['s', q], ['z', r], ['s', r], ...had, ...core, ...had, ['s', q], ['s', r]];
      }
      default: return null;
    }
  if (g.controls.length === 1) {
    const c = g.controls[0];
    switch (g.name) {
      case 'id': return [];
      case 'x': return [['cx', c, q]];
      case 'z': return [['cz', c, q]];
      case 'y': return [['z', q], ['s', q], ['cx', c, q], ['s', q]];
      case 'gphase': {
        const k = quarter(g.params[0]);
        return k === null ? null : rzQ(k, c);
      }
      case 'p': {
        const k = quarter(g.params[0]);
        return k === 0 ? [] : k === 2 ? [['cz', c, q]] : null;
      }
      default: return null;
    }
  }
  return null;
}
