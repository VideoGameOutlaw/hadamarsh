import { Rng } from '../core/rng.ts';
import { logicalErrorRate } from '../qec/threshold.ts';
import { SurfaceLab, type SideResult } from './surface-model.ts';
import { $, el, say } from './dom.ts';

const S = 64;
const PAD = 56;

/** Surface-code sandbox. */
export class Flats {
  private lab = new SurfaceLab(5);
  private rng = new Rng(7);
  private focus = 0;
  constructor() {
    $('d').addEventListener('change', () => {
      this.lab = new SurfaceLab(Number($<HTMLSelectElement>('d').value));
      this.focus = 0;
      this.draw();
    });
    $('decoder').addEventListener('change', () => this.draw());
    $('storm').addEventListener('click', () => {
      this.lab.scatter(Number($<HTMLInputElement>('rate').value) / 100, this.rng);
      this.draw();
    });
    $('calm').addEventListener('click', () => {
      this.lab.clear();
      this.draw();
    });
    $('rate').addEventListener('input', () => this.rateText());
    $('survey').addEventListener('click', () => {
      const d = this.lab.code.d;
      const p = (Number($<HTMLInputElement>('rate').value) / 100) * (2 / 3);
      const r = logicalErrorRate({ code: 'surface', d, rounds: 1, p, noise: 'capacity' }, 2000, $<HTMLSelectElement>('decoder').value as 'mwpm' | 'uf', this.rng.u32());
      $('survey-result').textContent = `Distance ${d}, bit-flip rate ${p.toFixed(4)}: ${r.failures} logical flips in ${r.shots} runs, rate ${r.rate.toFixed(4)} (95% interval ${r.low.toFixed(4)} to ${r.high.toFixed(4)}).`;
    });
    this.lab.errors[6] = 'X';
    this.lab.errors[11] = 'X';
    this.lab.errors[18] = 'Z';
    this.rateText();
    this.draw();
  }
  private rateText(): void { $('rate-text').textContent = `${$<HTMLInputElement>('rate').value}%`; }
  private draw(): void {
    const { code, errors } = this.lab;
    const d = code.d;
    const size = 2 * PAD + (d - 1) * S;
    const X = (q: number): number => PAD + (q % d) * S;
    const Y = (q: number): number => PAD + Math.floor(q / d) * S;
    const decoder = $<HTMLSelectElement>('decoder').value as 'mwpm' | 'uf';
    const res: Record<'X' | 'Z', SideResult> = { X: this.lab.decode('X', decoder), Z: this.lab.decode('Z', decoder) };
    const lit = new Set([...res.X.lit, ...res.Z.lit]);
    const centre = (i: number): [number, number] => [PAD + (code.plaquettes[i].c + 0.5) * S, PAD + (code.plaquettes[i].r + 0.5) * S];
    const s: string[] = [];
    code.plaquettes.forEach((p, i) => {
      const pts = p.corners.map((q) => (q < 0 ? null : [X(q), Y(q)] as const));
      const [cx, cy] = centre(i);
      const cls = `pl ${p.type === 'X' ? 'px' : 'pz'}${lit.has(i) ? ' lit' : ''}`;
      const real = pts.filter((t) => t !== null);
      if (real.length === 4) s.push(`<rect x="${cx - S / 2}" y="${cy - S / 2}" width="${S}" height="${S}" class="${cls}"/>`);
      else {
        const [a, b] = real;
        const out = [cx + (cx - (a[0] + b[0]) / 2) * 0.35, cy + (cy - (a[1] + b[1]) / 2) * 0.35];
        s.push(`<path d="M${a[0]} ${a[1]}Q${out[0]} ${out[1]} ${b[0]} ${b[1]}Z" class="${cls}"/>`);
      }
      if (lit.has(i)) {
        const ox = real.length === 4 ? cx : (cx + (real[0][0] + real[1][0]) / 2) / 2;
        const oy = real.length === 4 ? cy : (cy + (real[0][1] + real[1][1]) / 2) / 2;
        s.push(`<text x="${ox}" y="${oy + 6}" text-anchor="middle" class="flag">⚑</text>`);
      }
    });
    for (const sp of ['X', 'Z'] as const)
      for (const l of res[sp].links) {
        const [ax, ay] = centre(l.a);
        const end = l.b === null ? [2 * X(l.data) - ax, 2 * Y(l.data) - ay] : centre(l.b);
        s.push(`<path d="M${ax} ${ay}L${X(l.data)} ${Y(l.data)}L${end[0]} ${end[1]}" class="mend ${sp === 'X' ? 'mx' : 'mz'}"/>`);
      }
    for (let q = 0; q < code.n; q++) s.push(`<circle cx="${X(q)}" cy="${Y(q)}" r="13" class="data ${errors[q]}"/>${errors[q] === 'I' ? '' : `<text x="${X(q)}" y="${Y(q) + 5}" text-anchor="middle" class="err">${errors[q]}</text>`}`);
    const map = $('map');
    const had = map.contains(document.activeElement);
    map.innerHTML = `<svg viewBox="0 0 ${size} ${size}" aria-hidden="true">${s.join('')}</svg>`;
    for (let r = 0; r < d; r++) {
      const row = el('div', { role: 'row' });
      for (let c = 0; c < d; c++) {
        const q = r * d + c;
        const b = el('div', { role: 'gridcell', class: 'stake', tabindex: q === this.focus ? '0' : '-1', 'aria-label': `data qubit row ${r + 1}, column ${c + 1}, error ${errors[q] === 'I' ? 'none' : errors[q]}`, style: `left:${(X(q) / size) * 100}%;top:${(Y(q) / size) * 100}%;width:${(40 / size) * 100}%` });
        b.addEventListener('click', () => {
          this.focus = q;
          this.lab.cycle(q);
          this.draw();
        });
        b.addEventListener('keydown', (e) => {
          const m = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[e.key];
          if (m) {
            e.preventDefault();
            this.focus = Math.max(0, Math.min(d - 1, r + m[0])) * d + Math.max(0, Math.min(d - 1, c + m[1]));
            this.draw();
          } else if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            this.lab.cycle(q);
            this.draw();
          } else if (['x', 'y', 'z', 'i'].includes(e.key.toLowerCase())) {
            this.lab.errors[q] = e.key.toUpperCase() as 'X';
            this.draw();
          }
        });
        row.append(b);
        if (q === this.focus && had) queueMicrotask(() => b.focus());
      }
      map.append(row);
    }
    const planted = errors.filter((e) => e !== 'I').length;
    const word = (sp: 'X' | 'Z'): string => `${sp} errors: ${res[sp].lit.length} flags, ${res[sp].correction.length} qubits corrected, logical ${sp === 'X' ? 'Z' : 'X'} reading ${res[sp].logicalFlip ? 'FLIPPED' : 'safe'}`;
    const safe = !res.X.logicalFlip && !res.Z.logicalFlip;
    $('verdict').className = `verdict ${safe ? 'safe' : 'lost'}`;
    $('verdict').textContent = planted === 0 ? 'Calm water: no errors planted.' : safe ? 'Recovered. The encoded qubit survived.' : 'Lost. The correction closed a chain across the patch.';
    $('verdict-x').textContent = word('X');
    $('verdict-z').textContent = word('Z');
    if (planted) say($('verdict').textContent ?? '');
  }
}
