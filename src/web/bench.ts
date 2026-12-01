import type { Circuit, GateOp, Op } from '../core/circuit.ts';
import { formatAngle } from '../qasm/printer.ts';
import { gateLabel } from '../view/draw.ts';
import { CHIPS, chipArity, fromText, insertOp, layout, makeOp, moveOp, removeOp, replaceOp, resize, runTo, toText, type Chip } from './model.ts';
import { dials, entanglement, ket, pond, reeds } from './pictures.ts';
import { $, el, say } from './dom.ts';
import { SAMPLES } from './samples.ts';

const CELL = 52;
const ROW = 56;
const LEFT = 46;

export class Bench {
  circuit: Circuit;
  private armed: Chip | null = null;
  private picked: number[] = [];
  private pickCol = 0;
  private selected: Op | null = null;
  private steps: number;
  private seed = 1;
  private focus = { q: 0, col: 0 };
  private cols = 1;
  private drag: { chip?: Chip; op?: Op } | null = null;
  private timer = 0;
  private readonly changed: (c: Circuit) => void;

  constructor(changed: (c: Circuit) => void) {
    this.changed = changed;
    this.circuit = fromText(SAMPLES[0].text);
    this.steps = this.circuit.ops.length;
    const pal = $('palette');
    for (const c of CHIPS) {
      const b = el('button', { type: 'button', class: 'chip', draggable: 'true', title: c.title, 'aria-pressed': 'false', 'data-chip': c.id }, c.label);
      b.addEventListener('click', () => this.arm(this.armed === c ? null : c));
      b.addEventListener('dragstart', (e) => {
        this.drag = { chip: c };
        e.dataTransfer?.setData('text/plain', c.id);
      });
      pal.append(b);
    }
    const pick = $<HTMLSelectElement>('sample');
    SAMPLES.forEach((s, i) => pick.append(el('option', { value: String(i) }, s.name)));
    pick.addEventListener('change', () => this.load(SAMPLES[Number(pick.value)].text));
    const text = $<HTMLTextAreaElement>('source');
    text.addEventListener('input', () => {
      clearTimeout(this.timer);
      this.timer = setTimeout(() => this.readText(), 200) as unknown as number;
    });
    $('more').addEventListener('click', () => this.attempt(() => resize(this.circuit, this.circuit.numQubits + 1)));
    $('fewer').addEventListener('click', () => this.attempt(() => resize(this.circuit, this.circuit.numQubits - 1)));
    $('clear').addEventListener('click', () => this.attempt(() => this.circuit.like([])));
    $('resample').addEventListener('click', () => {
      this.seed++;
      this.live();
    });
    const scrub = $<HTMLInputElement>('scrub');
    scrub.addEventListener('input', () => {
      this.steps = Number(scrub.value);
      this.live();
      this.draw();
    });
    this.setText();
    this.all();
    new ResizeObserver(() => this.live()).observe($('reeds'));
  }
  load(src: string): void {
    this.circuit = fromText(src);
    this.selected = null;
    this.steps = this.circuit.ops.length;
    this.setText();
    this.all();
  }
  private setText(): void {
    $<HTMLTextAreaElement>('source').value = toText(this.circuit);
    this.error('');
  }
  private error(msg: string): void {
    const e = $('source-error');
    e.textContent = msg;
    e.hidden = !msg;
    $('source').setAttribute('aria-invalid', String(!!msg));
  }
  private readText(): void {
    try {
      this.circuit = fromText($<HTMLTextAreaElement>('source').value);
      this.error('');
      this.selected = null;
      this.steps = this.circuit.ops.length;
      this.all();
    } catch (e) {
      const err = e as Error;
      this.error(err.message);
    }
  }
  private attempt(f: () => Circuit): void {
    try {
      const before = this.circuit.ops.length;
      const atEnd = this.steps >= before;
      this.circuit = f();
      if (atEnd || this.steps > this.circuit.ops.length) this.steps = this.circuit.ops.length;
      this.setText();
      this.all();
    } catch (e) {
      say((e as Error).message);
    }
  }
  private arm(c: Chip | null): void {
    this.armed = c;
    this.picked = [];
    for (const b of document.querySelectorAll<HTMLElement>('.chip')) b.setAttribute('aria-pressed', String(b.dataset['chip'] === c?.id));
    if (c) say(chipArity(c) === 1 ? `${c.title}. Choose a place on a wire.` : `${c.title}. Choose ${chipArity(c)} wires in order.`);
    this.draw();
  }
  private place(chip: Chip, q: number, col: number): void {
    const need = chipArity(chip);
    if (need === 1) return this.attempt(() => insertOp(this.circuit, makeOp(chip, [q]), col));
    if (this.picked.includes(q)) {
      this.picked = [];
      say('Choice cancelled.');
      return this.draw();
    }
    if (!this.picked.length) this.pickCol = col;
    this.picked.push(q);
    if (this.picked.length < need) {
      say(`Qubit ${q} chosen. ${need - this.picked.length} more to choose.`);
      return this.draw();
    }
    const qs = this.picked;
    this.picked = [];
    this.attempt(() => insertOp(this.circuit, makeOp(chip, qs), this.pickCol));
  }
  private opAt(q: number, col: number): Op | null {
    return layout(this.circuit).placed.find((p) => p.col === col && q >= p.lo && q <= p.hi)?.op ?? null;
  }
  private activate(q: number, col: number): void {
    this.focus = { q, col };
    if (this.armed) return this.place(this.armed, q, col);
    const op = this.opAt(q, col);
    this.selected = op === this.selected ? null : op;
    this.draw();
    if (!op) say('Empty. Choose a gate from the tray first.');
  }
  private all(): void {
    this.draw();
    this.live();
    this.changed(this.circuit);
  }
  private inspector(): void {
    const box = $('inspector');
    box.replaceChildren();
    const op = this.selected;
    if (!op || !this.circuit.ops.includes(op)) {
      this.selected = null;
      box.append(el('p', { class: 'quiet' }, 'Pick a gate from the tray and place it on a wire, or select a placed gate to edit it.'));
      return;
    }
    const name = op.kind === 'gate' ? `${'C'.repeat(op.controls.length)}${gateLabel(op)} on ${[...op.controls, ...op.targets].map((q) => 'q' + q).join(', ')}` : `${op.kind}`;
    box.append(el('strong', {}, name));
    if (op.kind === 'gate')
      op.params.forEach((p, i) => {
        const inp = el('input', { type: 'text', value: formatAngle(p), id: `param${i}`, size: '9', 'aria-label': `angle ${i + 1}` }) as HTMLInputElement;
        inp.addEventListener('change', () => {
          try {
            const c = fromText(`OPENQASM 3.0; include "stdgates.inc"; qubit q; rz(${inp.value}) q;`);
            const params = (op as GateOp).params.slice();
            params[i] = (c.ops[0] as GateOp).params[0];
            const by: Op = { ...(op as GateOp), params };
            this.selected = by;
            this.attempt(() => replaceOp(this.circuit, op, by));
          } catch {
            say('That is not an angle. Try pi/3 or 0.5.');
          }
        });
        box.append(el('label', { for: `param${i}` }, 'angle'), inp);
      });
    const del = el('button', { type: 'button' }, 'Remove');
    del.addEventListener('click', () => this.attempt(() => removeOp(this.circuit, op)));
    box.append(del);
  }
  private draw(): void {
    const c = this.circuit;
    const { placed, cols } = layout(c);
    this.cols = cols + 2;
    this.focus.q = Math.min(this.focus.q, c.numQubits - 1);
    this.focus.col = Math.min(this.focus.col, this.cols - 1);
    const W = LEFT + this.cols * CELL + 8;
    const H = c.numQubits * ROW + 8;
    const x = (k: number): number => LEFT + k * CELL + CELL / 2;
    const y = (q: number): number => q * ROW + ROW / 2 + 4;
    const s: string[] = [];
    for (let q = 0; q < c.numQubits; q++) s.push(`<line x1="${LEFT - 6}" x2="${W}" y1="${y(q)}" y2="${y(q)}" class="channel"/><text x="8" y="${y(q) + 5}" class="qname">q${q}</text>`);
    const done = new Set(c.ops.slice(0, this.steps));
    for (const p of placed) {
      const X = x(p.col);
      const o = p.op;
      const cls = `${o === this.selected ? ' sel' : ''}${done.has(o) ? '' : ' ahead'}`;
      s.push(`<g class="gate${cls}">`);
      const stone = (q: number, t: string, kind = ''): void => void s.push(`<rect x="${X - 20}" y="${y(q) - 19}" width="40" height="38" rx="9" class="stone ${kind}"/><text x="${X}" y="${y(q) + 5}" text-anchor="middle" class="glabel">${t}</text>`);
      if (p.label !== undefined) {
        s.push(`<rect x="${X - 22}" y="${y(p.lo) - 20}" width="44" height="${y(p.hi) - y(p.lo) + 40}" rx="9" class="stone ctl"/><text x="${X}" y="${(y(p.lo) + y(p.hi)) / 2 + 5}" text-anchor="middle" class="glabel">${o.kind === 'if' ? 'if' : o.kind === 'while' ? 'loop' : 'set'}</text><title>${p.label.replace(/</g, '&lt;')}</title>`);
      } else if (o.kind === 'measure') stone(o.qubit, 'M', 'meter');
      else if (o.kind === 'reset') stone(o.qubit, '|0⟩');
      else if (o.kind === 'barrier') s.push(`<line x1="${X}" x2="${X}" y1="${y(p.lo) - 22}" y2="${y(p.hi) + 22}" class="fence"/>`);
      else if (o.kind === 'gate') {
        if (p.hi > p.lo) s.push(`<line x1="${X}" x2="${X}" y1="${y(p.lo)}" y2="${y(p.hi)}" class="link"/>`);
        for (const q of o.controls) s.push(`<circle cx="${X}" cy="${y(q)}" r="6.5" class="dot"/>`);
        if (o.name === 'x' && o.controls.length) s.push(`<circle cx="${X}" cy="${y(o.targets[0])}" r="14" class="ring"/><path d="M${X - 14} ${y(o.targets[0])}h28M${X} ${y(o.targets[0]) - 14}v28" class="link"/>`);
        else if (o.name === 'z' && o.controls.length) s.push(`<circle cx="${X}" cy="${y(o.targets[0])}" r="6.5" class="dot"/>`);
        else if (o.name === 'swap') for (const q of o.targets) s.push(`<path d="M${X - 8} ${y(q) - 8}l16 16M${X + 8} ${y(q) - 8}l-16 16" class="link thick"/>`);
        else for (const q of o.targets) stone(q, gateLabel(o), o.params.length ? 'turn' : '');
      }
      s.push('</g>');
    }
    if (this.armed) for (const q of this.picked) s.push(`<circle cx="${x(this.pickCol)}" cy="${y(q)}" r="20" class="picked"/>`);
    const at = new Map<string, Op>();
    for (const p of placed) for (let q = p.lo; q <= p.hi; q++) at.set(`${q},${p.col}`, p.op);
    const board = $('board');
    const had = board.contains(document.activeElement);
    board.style.width = `${W}px`;
    board.style.height = `${H}px`;
    board.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true">${s.join('')}</svg>`;
    for (let q = 0; q < c.numQubits; q++) {
      const row = el('div', { role: 'row' });
      for (let k = 0; k < this.cols; k++) {
        const op = at.get(`${q},${k}`) ?? null;
        const here = this.focus.q === q && this.focus.col === k;
        const label = `qubit ${q}, column ${k + 1}: ${op ? (op.kind === 'gate' ? 'c'.repeat(op.controls.length) + op.name : op.kind) : 'empty'}`;
        const b = el('div', { class: 'cell', role: 'gridcell', tabindex: here ? '0' : '-1', 'aria-label': label, 'aria-selected': String(!!op && op === this.selected), style: `left:${LEFT + k * CELL}px;top:${q * ROW + 4}px` });
        b.addEventListener('click', () => this.activate(q, k));
        b.addEventListener('keydown', (e) => this.key(e, q, k));
        b.addEventListener('dragover', (e) => e.preventDefault());
        b.addEventListener('drop', (e) => {
          e.preventDefault();
          const d = this.drag;
          this.drag = null;
          if (d?.op) this.attempt(() => moveOp(this.circuit, d.op!, q, k));
          else if (d?.chip) {
            if (chipArity(d.chip) > 1 && this.armed !== d.chip) this.arm(d.chip);
            this.place(d.chip, q, k);
          }
        });
        if (op && op.kind !== 'barrier' && op.kind !== 'if' && op.kind !== 'while') {
          b.setAttribute('draggable', 'true');
          b.addEventListener('dragstart', (e) => {
            this.drag = { op };
            e.dataTransfer?.setData('text/plain', 'gate');
          });
        }
        row.append(b);
        if (here && had) queueMicrotask(() => b.focus());
      }
      board.append(row);
    }
    const scrub = $<HTMLInputElement>('scrub');
    scrub.max = String(c.ops.length);
    scrub.value = String(this.steps);
    $('scrub-text').textContent = `${this.steps} of ${c.ops.length} operations`;
    $('qubit-count').textContent = `${c.numQubits} qubit${c.numQubits === 1 ? '' : 's'}`;
    this.inspector();
  }
  private key(e: KeyboardEvent, q: number, k: number): void {
    const move = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[e.key];
    if (move) {
      e.preventDefault();
      this.focus = { q: Math.max(0, Math.min(this.circuit.numQubits - 1, q + move[0])), col: Math.max(0, Math.min(this.cols - 1, k + move[1])) };
      this.draw();
    } else if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      this.activate(q, k);
    } else if (e.key === 'Delete' || e.key === 'Backspace') {
      const op = this.opAt(q, k);
      e.preventDefault();
      if (op) this.attempt(() => removeOp(this.circuit, op));
    } else if (e.key === 'Escape') this.arm(null);
    else {
      const chip = CHIPS.find((c) => c.id === e.key.toLowerCase() && chipArity(c) === 1);
      if (chip && !e.metaKey && !e.ctrlKey && !e.altKey) this.place(chip, q, k);
    }
  }
  private live(): void {
    try {
      const r = runTo(this.circuit, this.steps, this.seed);
      $('reeds').innerHTML = reeds(r.state, $('reeds').clientWidth || 600);
      $('dials').innerHTML = dials(r.state);
      $('pond').innerHTML = pond(entanglement(r.state));
      const pr = r.state.probabilities();
      const rows = [...pr.keys()].filter((i) => pr[i] > 1e-6).sort((a, b) => pr[b] - pr[a]).slice(0, 16);
      $('amps').innerHTML = rows.map((i) => `<tr><td>${ket(i, r.state.n)}</td><td>${r.state.re[i].toFixed(4)}</td><td>${r.state.im[i].toFixed(4)}</td><td>${pr[i].toFixed(4)}</td></tr>`).join('');
      const regs = this.circuit.cregs.filter((x) => !x.name.startsWith('__'));
      $('bits').textContent = !r.sampled ? 'No measurement so far: this is the exact state.' : `One sampled run (draw ${this.seed}). ${regs.length ? regs.map((g) => `${g.name} = ${Array.from({ length: g.size }, (_, i) => r.bits[g.start + g.size - 1 - i]).join('')}`).join(', ') : `c = ${Array.from(r.bits).reverse().join('')}`}`;
      $<HTMLButtonElement>('resample').disabled = !r.sampled;
    } catch (e) {
      $('bits').textContent = (e as Error).message;
    }
  }
}
