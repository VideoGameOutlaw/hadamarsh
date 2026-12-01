import { Circuit } from '../src/core/circuit.ts';
import { GATE_INFO, type GateName } from '../src/core/gates.ts';
import type { Rng } from '../src/core/rng.ts';

export const NAMES = Object.keys(GATE_INFO) as Exclude<GateName, 'unitary'>[];

/** Random circuit over every base gate with up to two controls. */
export function randomCircuit(n: number, size: number, rng: Rng): Circuit {
  const c = new Circuit(n);
  while (c.ops.length < size) {
    const g = rng.pick(NAMES);
    const i = GATE_INFO[g];
    const nc = rng.pick([0, 0, 0, 1, 1, 2]);
    if (i.qubits + nc > n || i.qubits + nc === 0) continue;
    const qs = rng.shuffle([...Array(n).keys()]);
    c.add(g, qs.slice(0, i.qubits), Array.from({ length: i.params }, () => rng.next() * 8 - 4), qs.slice(i.qubits, i.qubits + nc));
  }
  return c;
}
export function randomCliffordT(n: number, size: number, maxT: number, rng: Rng): Circuit {
  const c = new Circuit(n);
  let t = 0;
  while (c.ops.length < size) {
    const a = rng.int(n);
    const b = n > 1 ? (a + 1 + rng.int(n - 1)) % n : a;
    const k = rng.int(9);
    if (k === 0) c.h(a);
    else if (k === 1) c.s(a);
    else if (k === 2 && t < maxT) {
      c.add(rng.next() < 0.5 ? 't' : 'tdg', [a]);
      t++;
    } else if (k === 3 && n > 1) c.cz(a, b);
    else if (k === 4) c.x(a);
    else if (k === 5) c.y(a);
    else if (k === 6) c.add('sx', [a]);
    else if (n > 1) c.cx(a, b);
  }
  return c;
}
