import { eigHermitian } from '../core/linalg.ts';
import type { StateVector } from '../sim/statevector.ts';
import type { ZxGraph } from '../zx/graph.ts';
import { isCliffordPhase } from '../zx/graph.ts';
import { entropy } from './model.ts';

const f = (x: number): string => x.toFixed(2).replace(/\.?0+$/, '');
export const ket = (i: number, n: number): string => i.toString(2).padStart(n, '0');

/** Colour for a phase: a walk round the marsh's own palette (reed, water, dusk, rust) rather than a rainbow. */
export function phaseColour(a: number): string {
  const stops: [number, number, number][] = [[74, 122, 62], [38, 110, 128], [122, 70, 96], [178, 92, 36]];
  const t = (((a / (2 * Math.PI)) % 1) + 1) % 1;
  const k = Math.floor(t * 4);
  const u = t * 4 - k;
  const p = stops[k % 4];
  const q = stops[(k + 1) % 4];
  return `rgb(${p.map((v, i) => Math.round(v + (q[i] - v) * u)).join(',')})`;
}

/** Reed bed: one reed per basis state. Height is probability, lean and head colour are phase. */
export function reeds(s: StateVector, width: number): string {
  const N = s.re.length;
  const pr = s.probabilities();
  let idx = [...Array(N).keys()];
  if (N > 64) idx = idx.sort((a, b) => pr[b] - pr[a]).slice(0, 64).sort((a, b) => a - b);
  const W = Math.max(300, width);
  const H = 250;
  const ground = H - 56;
  const step = (W - 46) / idx.length;
  const top = Math.max(...pr, 1e-9);
  const tall = ground - 34;
  const unit = top <= 0.125 ? 0.125 : top <= 0.25 ? 0.25 : top <= 0.5 ? 0.5 : 1;
  const out: string[] = [`<rect width="${W}" height="${H}" fill="var(--sky)"/>`, `<rect y="${ground}" width="${W}" height="${H - ground}" fill="var(--water)"/>`];
  for (let k = 0; k <= 4; k++) {
    const y = ground - (tall * k) / 4;
    out.push(`<line x1="38" x2="${W}" y1="${f(y)}" y2="${f(y)}" stroke="var(--rule)" stroke-width="1"/><text x="33" y="${f(y + 4)}" text-anchor="end" class="tick">${f((unit * k) / 4)}</text>`);
  }
  const every = Math.max(1, Math.ceil((7.5 * s.n + 6) / step));
  idx.forEach((i, k) => {
    const x = 42 + (k + 0.5) * step;
    const p = pr[i];
    const h = (p / unit) * tall;
    if (p > 1e-9) {
      const a = Math.atan2(s.im[i], s.re[i]);
      const lean = Math.sin(a) * Math.min(h * 0.28, step * 0.42, 22);
      const c = phaseColour(a);
      const w = Math.min(7, Math.max(2.2, step * 0.24));
      out.push(`<g><title>|${ket(i, s.n)}⟩ probability ${p.toFixed(5)}, phase ${f(a / Math.PI)}π</title>`,
        `<path d="M${f(x)} ${ground}Q${f(x)} ${f(ground - h * 0.55)} ${f(x + lean)} ${f(ground - h)}" fill="none" stroke="var(--reed)" stroke-width="${f(Math.max(1.4, w * 0.45))}"/>`,
        `<ellipse cx="${f(x + lean)}" cy="${f(ground - h)}" rx="${f(w)}" ry="${f(Math.min(13, Math.max(3, h * 0.5)))}" fill="${c}"/></g>`);
    } else out.push(`<line x1="${f(x)}" x2="${f(x)}" y1="${ground - 3}" y2="${ground}" stroke="var(--reed)" opacity=".5"/>`);
    if (k % every === 0) out.push(`<text x="${f(x)}" y="${ground + 17}" text-anchor="middle" class="tick wet">${ket(i, s.n)}</text>`);
  });
  out.push(`<text x="${W - 8}" y="${H - 14}" text-anchor="end" class="tick wet">${N > 64 ? `64 likeliest of ${N} states` : `${N} states, qubit ${s.n - 1} on the left`}</text>`);
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Probability and phase of each basis state">${out.join('')}</svg>`;
}

export function bloch(s: StateVector, q: number): { x: number; y: number; z: number; r: number } {
  const m = s.reduced([q]);
  const x = 2 * m.get(0, 1)[0];
  const y = -2 * m.get(0, 1)[1];
  const z = m.get(0, 0)[0] - m.get(1, 1)[0];
  return { x, y, z, r: Math.hypot(x, y, z) };
}

/** One dial per qubit: needle in the x-z plane, y as a tilt bead, rim shading by purity. */
export function dials(s: StateVector): string {
  return Array.from({ length: s.n }, (_, q) => {
    const b = bloch(s, q);
    const R = 34;
    const cx = 46;
    const cy = 46;
    const bx = cx + b.x * R;
    const by = cy - b.z * R;
    const label = `q${q}: x ${b.x.toFixed(3)}, y ${b.y.toFixed(3)}, z ${b.z.toFixed(3)}`;
    return `<figure class="dial"><svg viewBox="0 0 92 92" role="img" aria-label="${label}"><circle cx="${cx}" cy="${cy}" r="${R + 6}" fill="var(--brass)" stroke="var(--ink)"/><circle cx="${cx}" cy="${cy}" r="${R}" fill="var(--paper)" stroke="var(--ink)" stroke-width=".8"/>
<path d="M${cx} ${cy - R}v${2 * R}M${cx - R} ${cy}h${2 * R}" stroke="var(--rule)"/><text x="${cx}" y="${cy - R + 9}" text-anchor="middle" class="tick">0</text><text x="${cx}" y="${cy + R - 3}" text-anchor="middle" class="tick">1</text>
<line x1="${cx}" y1="${cy}" x2="${f(bx)}" y2="${f(by)}" stroke="var(--rust)" stroke-width="2.6" stroke-linecap="round"/><circle cx="${f(bx)}" cy="${f(by)}" r="${f(3.4 + 2 * b.y)}" fill="var(--rust)"/></svg><figcaption>q${q}<span>${b.r > 0.999 ? 'pure' : `r ${b.r.toFixed(2)}`}</span></figcaption></figure>`;
  }).join('');
}

const eig = (m: ReturnType<StateVector['reduced']>): Float64Array => eigHermitian(m).w;
export interface Links { single: number[]; mutual: number[][] }
export function entanglement(s: StateVector): Links {
  const single = Array.from({ length: s.n }, (_, q) => entropy(s, [q], eig));
  const mutual = Array.from({ length: s.n }, () => new Array<number>(s.n).fill(0));
  for (let a = 0; a < s.n; a++)
    for (let b = a + 1; b < s.n; b++) mutual[a][b] = mutual[b][a] = Math.max(0, single[a] + single[b] - entropy(s, [a, b], eig));
  return { single, mutual };
}
/** Stepping stones round a pond; channels between them are as wide as their mutual information. */
export function pond(l: Links): string {
  const n = l.single.length;
  const R = 78;
  const at = (q: number): [number, number] => [120 + R * Math.sin((2 * Math.PI * q) / n), 112 - R * Math.cos((2 * Math.PI * q) / n)];
  const out: string[] = ['<ellipse cx="120" cy="112" rx="112" ry="106" fill="var(--water)"/>'];
  for (let a = 0; a < n; a++)
    for (let b = a + 1; b < n; b++) {
      if (l.mutual[a][b] < 0.005) continue;
      const [x1, y1] = at(a);
      const [x2, y2] = at(b);
      out.push(`<line x1="${f(x1)}" y1="${f(y1)}" x2="${f(x2)}" y2="${f(y2)}" stroke="var(--foam)" stroke-width="${f(1 + 6 * l.mutual[a][b])}" stroke-linecap="round"><title>q${a} and q${b}: ${l.mutual[a][b].toFixed(3)} bits of mutual information</title></line>`);
    }
  for (let q = 0; q < n; q++) {
    const [x, y] = at(q);
    out.push(`<circle cx="${f(x)}" cy="${f(y)}" r="15" fill="var(--paper)" stroke="var(--ink)"/><circle cx="${f(x)}" cy="${f(y)}" r="${f(12 * l.single[q])}" fill="var(--rust)" opacity=".45"/><text x="${f(x)}" y="${f(y + 4)}" text-anchor="middle" class="tick">q${q}</text>`);
  }
  return `<svg viewBox="0 0 240 224" role="img" aria-label="Entanglement between qubits">${out.join('')}</svg>`;
}

export function phaseText(p: number): string {
  if (p === 0) return '';
  const k = Math.round(p * 4);
  if (Math.abs(p * 4 - k) < 1e-9) {
    const names: Record<number, string> = { 1: 'π/4', 2: 'π/2', 3: '3π/4', 4: 'π', 5: '5π/4', 6: '3π/2', 7: '7π/4' };
    return names[k];
  }
  return `${p.toFixed(2)}π`;
}

/** Draw a ZX diagram from its layout hints. */
export function zxSvg(g: ZxGraph, mark: ReadonlySet<number> = new Set()): string {
  const vs = [...g.v];
  const maxX = Math.max(1, ...vs.map(([, v]) => v.x));
  const maxQ = Math.max(0, ...vs.map(([, v]) => v.q));
  const minQ = Math.min(0, ...vs.map(([, v]) => v.q));
  const SX = Math.min(56, Math.max(26, 900 / maxX));
  const SY = 62;
  const W = maxX * SX + 80;
  const H = (maxQ - minQ) * SY + 80;
  // Spiders that share a spot are nudged apart.
  const taken = new Map<string, number>();
  const pos = new Map<number, [number, number]>();
  for (const [id, v] of vs) {
    const key = `${Math.round(v.x * 4)},${Math.round(v.q * 4)}`;
    const k = taken.get(key) ?? 0;
    taken.set(key, k + 1);
    pos.set(id, [40 + v.x * SX + k * 9, 40 + (v.q - minQ) * SY + k * 12]);
  }
  const out: string[] = [];
  for (const [a, m] of g.adj)
    for (const [b, k] of m) {
      if (b < a) continue;
      const [x1, y1] = pos.get(a)!;
      const [x2, y2] = pos.get(b)!;
      // Long edges along one wire bow so they do not hide the spiders between.
      const bow = Math.abs(y1 - y2) < 1 && Math.abs(x1 - x2) > SX * 1.5 ? 18 + Math.abs(x1 - x2) * 0.07 : 0;
      out.push(`<path d="M${f(x1)} ${f(y1)}Q${f((x1 + x2) / 2)} ${f((y1 + y2) / 2 - bow)} ${f(x2)} ${f(y2)}" fill="none" class="${k === 2 ? 'had' : 'wire'}"/>`);
    }
  for (const [id, v] of vs) {
    const [x, y] = pos.get(id)!;
    if (v.kind === 'B') out.push(`<rect x="${f(x - 4)}" y="${f(y - 4)}" width="8" height="8" fill="var(--ink)"/>`);
    else {
      const t = phaseText(v.phase);
      out.push(`<circle cx="${f(x)}" cy="${f(y)}" r="${t ? 13 : 8}" class="spider${isCliffordPhase(v.phase) ? '' : ' wild'}${mark.has(id) ? ' marked' : ''}"/>`);
      if (t) out.push(`<text x="${f(x)}" y="${f(y + 4)}" text-anchor="middle" class="ph">${t}</text>`);
    }
  }
  return `<svg viewBox="0 0 ${f(W)} ${f(H)}" width="${f(W)}" height="${f(H)}" role="img" aria-label="ZX diagram with ${g.spiderCount()} spiders and ${g.edgeCount()} edges">${out.join('')}</svg>`;
}
