import type { Point } from '../qec/threshold.ts';

/** Log-log plot of logical error rate with 95 percent intervals, as SVG. */
export function thresholdSvg(points: readonly Point[], title: string): string {
  const W = 640;
  const H = 440;
  const L = 70;
  const T = 44;
  const B = 56;
  const ps = points.map((p) => p.p);
  const ys = points.flatMap((p) => [p.low, p.high]).filter((v) => v > 0);
  const lo = Math.floor(Math.log10(Math.min(...ys)));
  const px = (p: number): number => L + ((Math.log(p) - Math.log(Math.min(...ps))) / Math.max(1e-9, Math.log(Math.max(...ps)) - Math.log(Math.min(...ps)))) * (W - L - 110);
  const py = (v: number): number => T + ((0 - Math.log10(Math.max(v, 10 ** lo))) / -lo) * (H - T - B);
  const colours = ['#2f6b4f', '#b5651d', '#31618c', '#8a2f3c', '#6b6a1f'];
  const marks = [(x: number, y: number) => `<circle cx="${x}" cy="${y}" r="4"/>`, (x: number, y: number) => `<rect x="${x - 4}" y="${y - 4}" width="8" height="8"/>`, (x: number, y: number) => `<path d="M${x} ${y - 5}l5 9h-10z"/>`];
  const out: string[] = [`<text x="${L}" y="26" font-size="16">${title}</text>`];
  for (let k = lo; k <= 0; k++) out.push(`<line x1="${L}" x2="${W - 110}" y1="${py(10 ** k)}" y2="${py(10 ** k)}" stroke="#d9d3bd"/><text x="${L - 8}" y="${py(10 ** k) + 4}" text-anchor="end">1e${k}</text>`);
  for (const p of [...new Set(ps)]) out.push(`<text x="${px(p)}" y="${H - B + 20}" text-anchor="middle">${p}</text>`);
  out.push(`<text x="${(L + W - 110) / 2}" y="${H - 12}" text-anchor="middle">physical error rate</text>`);
  [...new Set(points.map((p) => p.d))].sort((a, b) => a - b).forEach((d, i) => {
    const s = points.filter((p) => p.d === d).sort((a, b) => a.p - b.p);
    const c = colours[i % colours.length];
    out.push(`<g fill="${c}" stroke="${c}"><polyline fill="none" stroke-width="2" points="${s.map((p) => `${px(p.p)},${py(p.rate)}`).join(' ')}"/>`);
    for (const p of s) out.push(`<line x1="${px(p.p)}" x2="${px(p.p)}" y1="${py(p.low)}" y2="${py(p.high)}"/>${marks[i % marks.length](px(p.p), py(p.rate))}`);
    out.push(`<text stroke="none" x="${W - 100}" y="${T + 20 + i * 22}">distance ${d}</text></g>`);
  });
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" font-family="Georgia, serif" font-size="12" fill="#2b2f24"><rect width="100%" height="100%" fill="#fbf8ec"/>${out.join('')}</svg>\n`;
}
