import { fullMatrix, type Circuit, type GateOp, type Op } from '../core/circuit.ts';
import { expandControls, expandTwo } from './multicontrol.ts';
import { synth2 } from './kak.ts';
import { synth1 } from './onequbit.ts';
import { qsd } from './qsd.ts';

/** Lower one gate to one-qubit gates, CNOTs and global phases. */
export function lowerGate(g: GateOp, numQubits: number): GateOp[] {
  if (g.controls.length === 0 && g.targets.length <= 1 && g.name !== 'unitary') return g.name === 'id' ? [] : [g];
  if (g.name === 'x' && g.controls.length === 1) return [g];
  if (g.name === 'unitary') {
    if (g.controls.length === 0 && g.targets.length === 1) return synth1(g.matrix!, g.targets[0]);
    if (g.controls.length === 0 || g.targets.length > 1) {
      const qs = [...g.targets, ...g.controls];
      const m = fullMatrix(g);
      return qs.length === 2 ? synth2(m, [qs[0], qs[1]]) : qsd(m, qs);
    }
  }
  const used = new Set([...g.targets, ...g.controls]);
  const dirty: number[] = [];
  for (let q = 0; q < numQubits; q++) if (!used.has(q)) dirty.push(q);
  const parts = expandTwo(g) ?? expandControls(g, dirty);
  if (!parts) throw new Error(`no lowering for ${g.name} with ${g.controls.length} controls`);
  return parts.flatMap((p) => lowerGate(p, numQubits));
}

/** Lower a whole circuit, including the bodies of classical control. */
export function lower(c: Circuit): Circuit {
  const walk = (ops: readonly Op[]): Op[] =>
    ops.flatMap((o): Op[] => {
      if (o.kind === 'gate') return lowerGate(o, c.numQubits);
      if (o.kind === 'if') return [{ ...o, then: walk(o.then), else: walk(o.else) }];
      if (o.kind === 'while') return [{ ...o, body: walk(o.body) }];
      return [o];
    });
  return c.like(walk(c.ops));
}
