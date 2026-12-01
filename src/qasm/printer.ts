import type { CExpr, Circuit, GateOp, Op, Register } from '../core/circuit.ts';
import { lowerGate } from '../compile/lower.ts';
import { DEFS3 } from './stdgates.ts';

/** Print an angle as a multiple of pi when it is one exactly enough to parse back to the same double. */
export function formatAngle(a: number): string {
  if (a === 0) return '0';
  for (const d of [1, 2, 3, 4, 6, 8, 16, 32, 64]) {
    const k = Math.round((a * d) / Math.PI);
    if (k === 0 || Math.abs(k) > 64 || (d > 1 && k % d === 0)) continue;
    const text = `${k === 1 ? '' : k === -1 ? '-' : `${k}*`}pi${d === 1 ? '' : `/${d}`}`;
    const v = (k === 1 || k === -1 ? Math.sign(k) * Math.PI : k * Math.PI) / d;
    if (v === a || Math.abs(v - a) < 1e-15 * Math.abs(a)) return text;
  }
  return String(a);
}

const regs = (rs: readonly Register[], total: number, fallback: string, taken: readonly Register[]): Register[] => {
  const covered = rs.reduce((s, r) => s + r.size, 0);
  if (covered === total) return [...rs];
  const name = taken.some((r) => r.name === fallback) ? `${fallback}_` : fallback;
  return [{ name, size: total, start: 0 }];
};
const namer = (rs: Register[]) => (i: number): string => {
  const r = rs.find((x) => i >= x.start && i < x.start + x.size)!;
  return `${r.name}[${i - r.start}]`;
};

const V3: Record<string, string> = { '1x': 'cx', '1y': 'cy', '1z': 'cz', '1h': 'ch', '1p': 'cp', '1rx': 'crx', '1ry': 'cry', '1rz': 'crz', '1swap': 'cswap', '2x': 'ccx' };
const V2: Record<string, string> = { ...V3, '1p': 'cu1', '1u': 'cu3' };
const NATIVE = new Set(['id', 'x', 'y', 'z', 'h', 's', 'sdg', 't', 'tdg', 'sx', 'rx', 'ry', 'rz', 'p', 'swap']);

export function printQasm3(c: Circuit): string {
  const qr = regs(c.qregs, c.numQubits, 'q', c.cregs);
  const cr = regs(c.cregs, c.numBits, 'c', c.qregs);
  const q = namer(qr);
  const b = namer(cr);
  const used = new Set<string>();
  const gateText = (g: GateOp): string[] => {
    if (g.name === 'unitary') return lowerGate(g, c.numQubits).flatMap(gateText);
    const ps = g.params.length ? `(${g.params.map(formatAngle).join(', ')})` : '';
    const args = [...g.controls, ...g.targets].map(q).join(', ');
    const key = V3[g.controls.length + g.name];
    if (key) return [`${key}${ps} ${args};`];
    const mod = g.controls.length === 0 ? '' : g.controls.length === 1 ? 'ctrl @ ' : `ctrl(${g.controls.length}) @ `;
    if (g.name === 'gphase') return [`${mod}gphase${ps}${args ? ' ' + args : ''};`];
    if (g.name === 'u') {
      // Built-in U is e^{i theta/2} u.
      const fix = `${mod}gphase(${formatAngle(-g.params[0] / 2)})${g.controls.length ? ' ' + g.controls.map(q).join(', ') : ''};`;
      return [`${mod}U${ps} ${args};`, ...(g.params[0] === 0 ? [] : [fix])];
    }
    if (g.name === 'sxdg') return [`${mod}inv @ sx ${args};`];
    if (g.name === 'iswapdg') {
      used.add('iswap');
      return [`${mod}inv @ iswap ${args};`];
    }
    if (!NATIVE.has(g.name)) used.add(g.name);
    return [`${mod}${g.name}${ps} ${args};`];
  };
  const expr = (e: CExpr): string => {
    switch (e.t) {
      case 'lit': return String(e.v);
      case 'bit': return b(e.i);
      case 'reg': {
        const r = cr.find((x) => x.start === e.start && x.size === e.width);
        if (r) return r.name;
        const base = cr.find((x) => e.start >= x.start && e.start + e.width <= x.start + x.size);
        if (!base) throw new Error('a classical expression spans two registers');
        return `${base.name}[${e.start - base.start}:${e.start - base.start + e.width - 1}]`;
      }
      case 'var': return `__v${e.i}`;
      case 'un': return `${e.op}(${expr(e.a)})`;
      case 'bin': return `(${expr(e.a)} ${e.op} ${expr(e.b)})`;
    }
  };
  const body: string[] = [];
  const walk = (ops: readonly Op[], pad: string): void => {
    for (const o of ops)
      switch (o.kind) {
        case 'gate': for (const l of gateText(o)) body.push(pad + l); break;
        case 'measure': body.push(`${pad}${b(o.bit)} = measure ${q(o.qubit)};`); break;
        case 'reset': body.push(`${pad}reset ${q(o.qubit)};`); break;
        case 'barrier': body.push(`${pad}barrier ${o.qubits.map(q).join(', ')};`); break;
        case 'if':
          body.push(`${pad}if (${expr(o.cond)}) {`);
          walk(o.then, pad + '  ');
          if (o.else.length) {
            body.push(`${pad}} else {`);
            walk(o.else, pad + '  ');
          }
          body.push(`${pad}}`);
          break;
        case 'while':
          body.push(`${pad}while (${expr(o.cond)}) {`);
          walk(o.body, pad + '  ');
          body.push(`${pad}}`);
          break;
        case 'setbit': {
          const r = cr.find((x) => o.start >= x.start && o.start + o.width <= x.start + x.size)!;
          const off = o.start - r.start;
          body.push(`${pad}${r.size === o.width ? r.name : o.width === 1 ? `${r.name}[${off}]` : `${r.name}[${off}:${off + o.width - 1}]`} = ${expr(o.value)};`);
          break;
        }
        case 'setvar': body.push(`${pad}__v${o.i} = ${expr(o.value)};`); break;
      }
  };
  walk(c.ops, '');
  return [
    'OPENQASM 3.0;', 'include "stdgates.inc";',
    ...[...used].sort().map((u) => DEFS3[u]),
    ...qr.map((r) => `qubit[${r.size}] ${r.name};`),
    ...cr.map((r) => `bit[${r.size}] ${r.name};`),
    ...c.vars.map((_, i) => `float __v${i} = 0;`),
    ...body, '',
  ].join('\n');
}

export function printQasm2(c: Circuit): string {
  const qr = regs(c.qregs, c.numQubits, 'q', c.cregs);
  const cr = regs(c.cregs, c.numBits, 'c', c.qregs);
  const q = namer(qr);
  const b = namer(cr);
  let phase = false;
  const gateText = (g: GateOp): string[] => {
    const ps = g.params.length ? `(${g.params.map(formatAngle).join(',')})` : '';
    const args = [...g.controls, ...g.targets].map(q).join(',');
    if (g.name === 'gphase' && g.controls.length === 0) {
      phase = true;
      return [];
    }
    if (g.controls.length === 0 && g.name !== 'unitary' && g.name !== 'sxdg' && !/^(i?swap|iswapdg|r..|gphase)$/.test(g.name)) return [`${g.name === 'p' ? 'u1' : g.name === 'u' ? 'u3' : g.name}${ps} ${args};`];
    if (g.controls.length === 0 && g.name === 'swap') return [`swap ${args};`];
    if (g.controls.length === 0 && g.name === 'sxdg') return [`s ${args};`, `h ${args};`, `s ${args};`];
    const key = V2[g.controls.length + g.name];
    if (key) return [`${key}${ps} ${args};`];
    return lowerGate(g, c.numQubits).flatMap(gateText);
  };
  const body: string[] = [];
  const emit = (o: Op, prefix = ''): void => {
    switch (o.kind) {
      case 'gate': for (const l of gateText(o)) body.push(prefix + l); break;
      case 'measure': body.push(`${prefix}measure ${q(o.qubit)} -> ${b(o.bit)};`); break;
      case 'reset': body.push(`${prefix}reset ${q(o.qubit)};`); break;
      case 'barrier': body.push(`barrier ${o.qubits.map(q).join(',')};`); break;
      case 'if': {
        const k = o.cond;
        const reg = k.t === 'bin' && k.op === '==' && k.b.t === 'lit' ? k.a : null;
        const r = reg && (reg.t === 'reg' ? cr.find((x) => x.start === reg.start && x.size === reg.width) : reg.t === 'bit' ? cr.find((x) => x.start === reg.i && x.size === 1) : undefined);
        if (!r || o.else.length || prefix) throw new Error('OpenQASM 2 only allows if(register==number) without else; print version 3 instead');
        for (const i of o.then) emit(i, `if(${r.name}==${(k as { b: { v: number } }).b.v}) `);
        break;
      }
      default: throw new Error(`${o.kind} has no OpenQASM 2 form; print version 3 instead`);
    }
  };
  for (const o of c.ops) emit(o);
  return [
    'OPENQASM 2.0;', 'include "qelib1.inc";', ...(phase ? ['// a global phase was dropped: OpenQASM 2 cannot express it'] : []),
    ...qr.map((r) => `qreg ${r.name}[${r.size}];`), ...cr.map((r) => `creg ${r.name}[${r.size}];`), ...body, '',
  ].join('\n');
}
