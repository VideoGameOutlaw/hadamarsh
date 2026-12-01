import { checkEquivalence } from '../compile/equivalence.ts';
import type { Circuit } from '../core/circuit.ts';
import { circuitToZx, type ZxGraph } from '../zx/graph.ts';
import { extractCircuit } from '../zx/extract.ts';
import { simplifyStep } from '../zx/simplify.ts';
import { toText } from './model.ts';
import { zxSvg } from './pictures.ts';
import { $, el, say } from './dom.ts';

/** Step-by-step ZX rewriting of whatever is on the bench. */
export class Marsh {
  private source: Circuit | null = null;
  private history: ZxGraph[] = [];
  private notes: string[] = [];
  private stale = true;
  private readonly send: (qasm: string) => void;
  constructor(send: (qasm: string) => void) {
    this.send = send;
    $('zx-step').addEventListener('click', () => {
      if (!this.step()) say('No rule applies: the diagram is fully simplified.');
      this.draw();
    });
    $('zx-run').addEventListener('click', () => {
      let k = 0;
      while (k < 2000 && this.step()) k++;
      say(`${k} rewrites applied.`);
      this.draw();
    });
    $('zx-back').addEventListener('click', () => {
      if (this.history.length > 1) {
        this.history.pop();
        this.notes.pop();
      }
      this.draw();
    });
    $('zx-reset').addEventListener('click', () => {
      this.history.length = Math.min(1, this.history.length);
      this.notes = [];
      this.draw();
    });
    $('zx-extract').addEventListener('click', () => this.extract());
  }
  /** The bench changed; rebuild when next shown. */
  set(c: Circuit): void {
    this.source = c;
    this.stale = true;
  }
  show(): void {
    if (!this.stale || !this.source) return;
    this.stale = false;
    this.history = [];
    this.notes = [];
    const unitary = this.source.isUnitary();
    $('zx-unavailable').hidden = unitary;
    if (unitary) this.history.push(circuitToZx(this.source));
    this.draw();
  }
  private step(): boolean {
    const top = this.history.at(-1);
    if (!top) return false;
    const g = top.clone();
    const s = simplifyStep(g);
    if (!s) return false;
    this.history.push(g);
    this.notes.push(`${s.rule}: ${s.note}.`);
    return true;
  }
  private extract(): void {
    const g = this.history.at(-1);
    if (!g || !this.source) return;
    try {
      const c = extractCircuit(g);
      const v = checkEquivalence(this.source.like(this.source.gates()), c);
      $('zx-verdict').textContent = `Extracted ${c.gates().length} gates (${c.twoQubitCount()} on two qubits, ${c.tCount()} T). ${v.equal ? 'Equal' : v.equal === false ? 'DIFFERENT' : 'Undecided'} to the bench circuit by ${v.method} (${v.strength}).`;
      const b = el('button', { type: 'button' }, 'Put it on the bench');
      b.addEventListener('click', () => this.send(toText(c)));
      $('zx-verdict').append(' ', b);
    } catch (e) {
      $('zx-verdict').textContent = `Extraction failed: ${(e as Error).message}`;
    }
  }
  private draw(): void {
    const g = this.history.at(-1);
    $('zx-verdict').textContent = '';
    for (const id of ['zx-step', 'zx-run', 'zx-reset', 'zx-extract', 'zx-back']) $<HTMLButtonElement>(id).disabled = !g;
    if (!g) {
      $('zx-picture').replaceChildren();
      return;
    }
    $<HTMLButtonElement>('zx-back').disabled = this.history.length < 2;
    // Outline what the next step will touch.
    const probe = g.clone();
    const next = simplifyStep(probe);
    $('zx-picture').innerHTML = zxSvg(g, new Set(next?.vertices ?? []));
    $('zx-next').textContent = next ? `Next: ${next.rule} on the outlined spiders.` : 'Nothing left to rewrite.';
    const first = this.history[0];
    $('zx-count').textContent = `${g.spiderCount()} spiders (from ${first.spiderCount()}), ${g.edgeCount()} edges, ${g.tCount()} non-Clifford phases (from ${first.tCount()})`;
    const log = $('zx-log');
    log.replaceChildren(...this.notes.slice(-12).map((n, i) => el('li', { value: String(Math.max(0, this.notes.length - 12) + i + 1) }, n)));
  }
}
