import type { CExpr, Circuit, GateOp, Op } from '../core/circuit.ts';
import { formatAngle } from '../qasm/printer.ts';

const esc = (s: string): string => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

export function gateLabel(g: GateOp): string {
  const names: Record<string, string> = { sdg: 'S\u2020', tdg: 'T\u2020', sx: '\u221aX', sxdg: '\u221aX\u2020', rx: 'Rx', ry: 'Ry', rz: 'Rz', p: 'P', u: 'U', iswap: 'iSW', iswapdg: 'iSW\u2020', rxx: 'XX', ryy: 'YY', rzz: 'ZZ', unitary: 'U', gphase: '\u03c6' };
  return names[g.name] ?? g.name.toUpperCase();
}
const exprText = (e: CExpr): string =>
  e.t === 'lit' ? String(e.v) : e.t === 'bit' ? `c${e.i}` : e.t === 'reg' ? `c${e.start}..${e.start + e.width - 1}` : e.t === 'var' ? `v${e.i}` : e.t === 'un' ? (e.op === 'int' ? `int(${exprText(e.a)})` : e.op + exprText(e.a)) : `${exprText(e.a)} ${e.op} ${exprText(e.b)}`;

export interface Placed { op: Op; col: number; lo: number; hi: number; label?: string }
/** Pack operations into columns. Classical control becomes a labelled box over the qubits it touches. */
export function layout(c: Circuit): { placed: Placed[]; cols: number } {
  const next = new Array<number>(c.numQubits).fill(0);
  const placed: Placed[] = [];
  const touch = (ops: readonly Op[]): number[] => ops.flatMap((o) => (o.kind === 'gate' ? [...o.targets, ...o.controls] : o.kind === 'measure' || o.kind === 'reset' ? [o.qubit] : o.kind === 'barrier' ? o.qubits : o.kind === 'if' ? [...touch(o.then), ...touch(o.else)] : o.kind === 'while' ? touch(o.body) : []));
  for (const o of c.ops) {
    let qs = touch([o]);
    if (o.kind === 'gate' && qs.length === 0) continue;
    if (!qs.length) qs = Array.from({ length: c.numQubits }, (_, i) => i);
    let label: string | undefined;
    if (o.kind === 'if') label = `if ${exprText(o.cond)}`;
    if (o.kind === 'while') label = `while ${exprText(o.cond)}`;
    if (o.kind === 'setbit') label = `c${o.start} = ${exprText(o.value)}`;
    if (o.kind === 'setvar') label = `v${o.i} = ${exprText(o.value)}`;
    // Control flow may read any earlier bit, so it starts after everything before it.
    const lo = Math.min(...qs);
    const hi = Math.max(...qs);
    let col = 0;
    if (label !== undefined) col = Math.max(...next);
    else for (let q = lo; q <= hi; q++) col = Math.max(col, next[q]);
    for (let q = label !== undefined ? 0 : lo; q <= (label !== undefined ? c.numQubits - 1 : hi); q++) next[q] = col + 1;
    placed.push({ op: o, col, lo, hi, ...(label !== undefined ? { label } : {}) });
  }
  return { placed, cols: Math.max(0, ...next) };
}

/** Draw a circuit as a self-contained SVG. */
export function drawSvg(c: Circuit): string {
  const { placed, cols } = layout(c);
  const CW = 58;
  const RH = 46;
  const left = 64;
  const W = left + Math.max(1, cols) * CW + 24;
  const H = 24 + c.numQubits * RH;
  const y = (q: number): number => 24 + q * RH;
  const x = (k: number): number => left + k * CW + CW / 2;
  const out: string[] = [];
  const names = c.qregs.length ? c.qregs.flatMap((r) => Array.from({ length: r.size }, (_, i) => (r.size === 1 ? r.name : `${r.name}${i}`))) : Array.from({ length: c.numQubits }, (_, i) => `q${i}`);
  for (let q = 0; q < c.numQubits; q++) {
    out.push(`<line x1="${left - 8}" y1="${y(q)}" x2="${W - 12}" y2="${y(q)}" stroke="#6d7a63"/>`);
    out.push(`<text x="${left - 14}" y="${y(q) + 4}" text-anchor="end" fill="#3a4234">${esc(names[q] ?? `q${q}`)}</text>`);
  }
  const box = (cx: number, cy: number, w: number, h: number, text: string, sub = '', fill = '#f4efdc'): void => {
    out.push(`<rect x="${cx - w / 2}" y="${cy - h / 2}" width="${w}" height="${h}" rx="3" fill="${fill}" stroke="#2c3a2e"/>`);
    out.push(`<text x="${cx}" y="${cy + (sub ? 0 : 5)}" text-anchor="middle" fill="#1d2a20">${esc(text)}</text>`);
    if (sub) out.push(`<text x="${cx}" y="${cy + 13}" text-anchor="middle" font-size="9" fill="#5a4a22">${esc(sub)}</text>`);
  };
  for (const p of placed) {
    const X = x(p.col);
    const o = p.op;
    if (p.label !== undefined) {
      box(X, (y(p.lo) + y(p.hi)) / 2, CW - 8, y(p.hi) - y(p.lo) + 34, o.kind === 'if' ? 'if' : o.kind === 'while' ? 'while' : 'set', p.label.length > 12 ? p.label.slice(0, 11) + '\u2026' : p.label, '#e3ecd2');
      continue;
    }
    if (o.kind === 'measure') {
      box(X, y(o.qubit), 36, 30, 'M', `c${o.bit}`, '#f3d9a6');
    } else if (o.kind === 'reset') box(X, y(o.qubit), 36, 30, '|0\u27e9', '', '#e6e0cf');
    else if (o.kind === 'barrier') out.push(`<line x1="${X}" y1="${y(p.lo) - 18}" x2="${X}" y2="${y(p.hi) + 18}" stroke="#8b8f7a" stroke-dasharray="4 3"/>`);
    else if (o.kind === 'gate') {
      if (p.hi > p.lo) out.push(`<line x1="${X}" y1="${y(p.lo)}" x2="${X}" y2="${y(p.hi)}" stroke="#2c3a2e" stroke-width="1.5"/>`);
      for (const q of o.controls) out.push(`<circle cx="${X}" cy="${y(q)}" r="5" fill="#2c3a2e"/>`);
      if (o.name === 'x' && o.controls.length) {
        const Y = y(o.targets[0]);
        out.push(`<circle cx="${X}" cy="${Y}" r="11" fill="#fbf8ec" stroke="#2c3a2e" stroke-width="1.5"/><path d="M${X - 11} ${Y}h22M${X} ${Y - 11}v22" stroke="#2c3a2e" stroke-width="1.5"/>`);
      } else if (o.name === 'z' && o.controls.length) out.push(`<circle cx="${X}" cy="${y(o.targets[0])}" r="5" fill="#2c3a2e"/>`);
      else if (o.name === 'swap')
        for (const q of o.targets) out.push(`<path d="M${X - 7} ${y(q) - 7}l14 14M${X + 7} ${y(q) - 7}l-14 14" stroke="#2c3a2e" stroke-width="2"/>`);
      else {
        const sub = o.params.length ? (o.params.length === 1 ? formatAngle(o.params[0]) : `${o.params.length} angles`) : '';
        for (const q of o.targets) box(X, y(q), 42, 32, gateLabel(o), sub.length > 8 ? Number(o.params[0]).toFixed(3) : sub);
      }
    }
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" font-family="Georgia, serif" font-size="14"><rect width="100%" height="100%" fill="#fbf8ec"/>${out.join('')}</svg>\n`;
}
