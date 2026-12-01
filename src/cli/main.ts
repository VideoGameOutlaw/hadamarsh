#!/usr/bin/env node
import { readFileSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { checkEquivalence } from '../compile/equivalence.ts';
import { compile, type CompileOptions } from '../compile/pipeline.ts';
import { lower } from '../compile/lower.ts';
import type { Circuit } from '../core/circuit.ts';
import { Rng } from '../core/rng.ts';
import { parseQasm } from '../qasm/elaborate.ts';
import { printQasm2, printQasm3 } from '../qasm/printer.ts';
import { DdPackage } from '../sim/dd.ts';
import { runDensity } from '../sim/density.ts';
import { Mps, runMps } from '../sim/mps.ts';
import type { NoiseModel } from '../sim/noise.ts';
import { PathSum } from '../sim/pathsum.ts';
import { measurementsTerminal, runShots, type Counts } from '../sim/runner.ts';
import { StabilizerRank } from '../sim/stabrank.ts';
import { fuseGates, StateVector } from '../sim/statevector.ts';
import { isClifford, runStabilizer, Tableau } from '../sim/tableau.ts';
import { tensorAmplitude } from '../sim/tensor.ts';
import { runTrajectories } from '../sim/trajectory.ts';
import { parseDem, printDem } from '../qec/dem.ts';
import { MwpmDecoder, UnionFindDecoder } from '../qec/decode.ts';
import { buildDem, crossing, logicalErrorRate, type Experiment, type NoiseKind, type Point } from '../qec/threshold.ts';
import { drawSvg } from '../view/draw.ts';
import { thresholdSvg } from '../view/plot.ts';

const HELP = `hadamarsh: a quantum computing laboratory

  hadamarsh run FILE [--shots 1024] [--seed 1] [--sim auto|statevector|stabilizer|mps|density|trajectory]
                     [--noise p1=0.001,p2=0.01,amp=0,phase=0,readout=0] [--bond 64] [--json]
      Sample the measurements of an OpenQASM 2 or 3 program.
  hadamarsh simulate FILE [--sim statevector|dd|mps|tensor|paths|stabrank|stabilizer|density]
                     [--amplitude BITS] [--noise ...] [--json]
      Print final amplitudes (measurements at the end are ignored), or one amplitude, or stabilizers.
  hadamarsh compile FILE [--level 0..3] [--basis cx|zsx|cz|clifford+t] [--epsilon 1e-6] [--device grid-3x3]
                     [--format 2|3] [--no-certify] [-o OUT]
      Compile, certify every pass and print OpenQASM. The report goes to standard error.
  hadamarsh check A B [--json]
      Decide whether two circuits are equal up to global phase. Exit 0 equal, 1 different, 2 undecided.
  hadamarsh decode --code surface|repetition --d 3,5,7 --p 0.08,0.1,0.12 [--noise-kind capacity|phenomenological|circuit]
                     [--rounds N] [--shots 2000] [--decoder mwpm|uf] [--plot OUT.svg] [--json]
      Monte-Carlo logical error rates with 95% Wilson intervals.
  hadamarsh decode --dem FILE --syndromes FILE [--decoder mwpm|uf]
      Decode syndromes (one 0/1 string per line) against a detector error model.
  hadamarsh dem --code surface --d 3 --p 0.01 [--noise-kind circuit] [--rounds 3]
      Print a detector error model.
  hadamarsh draw FILE [-o OUT.svg]
      Draw a circuit as SVG.
  hadamarsh print FILE [--format 2|3]
      Parse and print the circuit again.

FILE may be - for standard input.
`;

class UsageError extends Error {}
const read = (f: string | undefined): string => {
  if (!f) throw new UsageError('a file name is needed');
  return readFileSync(f === '-' ? 0 : f, 'utf8');
};
const load = (f: string | undefined): Circuit => parseQasm(read(f));
const say = (s: string): void => void process.stdout.write(s + '\n');

const { values: opt, positionals } = (() => {
  try {
    return parseArgs({
      allowPositionals: true,
      options: {
        shots: { type: 'string' }, seed: { type: 'string' }, sim: { type: 'string' }, noise: { type: 'string' }, bond: { type: 'string' }, json: { type: 'boolean' },
        amplitude: { type: 'string' }, level: { type: 'string' }, basis: { type: 'string' }, epsilon: { type: 'string' }, device: { type: 'string' }, format: { type: 'string' },
        'no-certify': { type: 'boolean' }, out: { type: 'string', short: 'o' }, code: { type: 'string' }, d: { type: 'string' }, p: { type: 'string' }, 'noise-kind': { type: 'string' },
        rounds: { type: 'string' }, decoder: { type: 'string' }, plot: { type: 'string' }, dem: { type: 'string' }, syndromes: { type: 'string' }, help: { type: 'boolean', short: 'h' },
      },
    });
  } catch (e) {
    process.stderr.write(`error: ${(e as Error).message}\n`);
    process.exit(64);
  }
})();

function number(name: string, v: string | undefined, def: number, lo: number, hi: number, integer = true): number {
  if (v === undefined) return def;
  const n = Number(v);
  if (v.trim() === '' || !Number.isFinite(n) || n < lo || n > hi || (integer && !Number.isInteger(n))) throw new UsageError(`--${name} must be ${integer ? 'an integer' : 'a number'} from ${lo} to ${hi}, got ${v}`);
  return n;
}
function choice<T extends string>(name: string, v: string | undefined, def: T, all: readonly T[]): T {
  if (v === undefined) return def;
  if (!all.includes(v as T)) throw new UsageError(`--${name} must be one of ${all.join(', ')}, got ${v}`);
  return v as T;
}
function noiseModel(): NoiseModel {
  const out: Record<string, number> = {};
  for (const part of (opt.noise ?? '').split(',').filter(Boolean)) {
    const [k, v] = part.split('=');
    if (!['p1', 'p2', 'amp', 'phase', 'readout'].includes(k)) throw new UsageError(`unknown noise parameter ${k}`);
    out[k] = number(`noise ${k}`, v ?? '', 0, 0, 1, false);
  }
  return out;
}

/** Split a flat bit string into registers, last declared first, and hide compiler temporaries. */
function pretty(c: Circuit, key: string): string {
  const regs = c.cregs.filter((r) => !r.name.startsWith('__'));
  if (!regs.length) return key;
  const at = (i: number): string => key[key.length - 1 - i];
  return [...regs].reverse().map((r) => Array.from({ length: r.size }, (_, i) => at(r.start + r.size - 1 - i)).join('')).join(' ');
}
function showCounts(c: Circuit, r: Counts, extra: Record<string, unknown> = {}): void {
  const merged: Record<string, number> = {};
  for (const [k, v] of Object.entries(r.counts)) {
    const p = pretty(c, k);
    merged[p] = (merged[p] ?? 0) + v;
  }
  if (opt.json) return say(JSON.stringify({ method: r.method, shots: r.shots, registers: c.cregs.filter((x) => !x.name.startsWith('__')).map((x) => x.name).reverse(), counts: merged, ...extra }));
  say(`# ${r.method}, ${r.shots} shots`);
  for (const [k, v] of Object.entries(extra)) say(`# ${k}: ${String(v)}`);
  for (const [k, v] of Object.entries(merged).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1))) say(`${k || '(no classical bits)'}  ${v}  ${(v / r.shots).toFixed(4)}`);
}

function cmdRun(): number {
  const c = load(positionals[1]);
  const shots = number('shots', opt.shots, 1024, 1, 10_000_000);
  const seed = number('seed', opt.seed, 1, 0, 2 ** 31);
  const noise = noiseModel();
  const noisy = Object.values(noise).some((v) => v > 0);
  let sim = choice('sim', opt.sim, 'auto', ['auto', 'statevector', 'stabilizer', 'mps', 'density', 'trajectory'] as const);
  if (sim === 'auto') sim = noisy ? (c.numQubits <= 7 ? 'density' : 'trajectory') : c.numQubits > 4 && isClifford(c) ? 'stabilizer' : c.numQubits <= 22 ? 'statevector' : 'mps';
  if (noisy && sim !== 'density' && sim !== 'trajectory') throw new UsageError(`--sim ${sim} has no noise; use density or trajectory`);
  switch (sim) {
    case 'stabilizer': showCounts(c, runStabilizer(c, shots, seed)); break;
    case 'mps': {
      const r = runMps(c, shots, seed, { maxBond: number('bond', opt.bond, 64, 1, 1024) });
      showCounts(c, r, { 'estimated fidelity': r.fidelity, 'discarded weight': r.truncation, 'largest bond': r.peakBond });
      break;
    }
    case 'density': {
      const r = runDensity(c, noise);
      const keys = Object.keys(r.probs);
      const rng = new Rng(seed);
      const counts: Record<string, number> = {};
      for (let k = 0; k < shots; k++) {
        let x = rng.next();
        let i = 0;
        while (i < keys.length - 1 && (x -= r.probs[keys[i]]) >= 0) i++;
        counts[keys[i]] = (counts[keys[i]] ?? 0) + 1;
      }
      showCounts(c, { shots, counts, method: 'density matrix' }, { 'final purity': r.rho.purity() });
      break;
    }
    case 'trajectory': showCounts(c, runTrajectories(c, noise, shots, seed)); break;
    default: showCounts(c, runShots(c, shots, seed));
  }
  return 0;
}

function cmdSimulate(): number {
  const full = load(positionals[1]);
  const sim = choice('sim', opt.sim, 'statevector', ['statevector', 'dd', 'mps', 'tensor', 'paths', 'stabrank', 'stabilizer', 'density'] as const);
  if (sim === 'density') {
    const r = runDensity(full, noiseModel());
    const rows = Object.entries(r.probs).sort((a, b) => b[1] - a[1]);
    if (opt.json) say(JSON.stringify({ probabilities: r.probs, purity: r.rho.purity(), branches: r.branches }));
    else {
      say(`# density matrix, purity ${r.rho.purity()}, trace ${r.rho.trace()}, largest number of branches ${r.branches}`);
      if (full.numBits) for (const [k, v] of rows) say(`${pretty(full, k)}  ${v}`);
      else r.rho.probabilities().forEach((v, i) => v > 1e-12 && say(`${i.toString(2).padStart(full.numQubits, '0')}  ${v}`));
    }
    return 0;
  }
  if (!measurementsTerminal(full)) throw new UsageError('simulate needs a circuit without mid-circuit measurement, reset or control flow; use run');
  const c = full.like(full.gates());
  const n = c.numQubits;
  if (opt.amplitude !== undefined && (opt.amplitude.length !== n || /[^01]/.test(opt.amplitude))) throw new UsageError(`--amplitude needs ${n} binary digits, qubit ${n - 1} first`);
  const x = opt.amplitude === undefined ? null : BigInt('0b' + opt.amplitude);
  const bit = (q: number): number => Number((x! >> BigInt(q)) & 1n);
  const one = (re: number, im: number, extra: Record<string, unknown> = {}): number => {
    if (opt.json) say(JSON.stringify({ state: opt.amplitude, re, im, probability: re * re + im * im, ...extra }));
    else {
      say(`<${opt.amplitude}|psi> = ${re} ${im < 0 ? '-' : '+'} ${Math.abs(im)}i`);
      say(`probability ${re * re + im * im}`);
      for (const [k, v] of Object.entries(extra)) say(`# ${k}: ${String(v)}`);
    }
    return 0;
  };
  if (sim === 'stabilizer') {
    const t = new Tableau(n);
    for (const g of c.gates()) t.apply(g);
    if (opt.json) say(JSON.stringify({ stabilizers: t.stabilizers() }));
    else for (const s of t.stabilizers()) say(s);
    return 0;
  }
  if (sim === 'tensor' || sim === 'paths') {
    if (x === null) throw new UsageError(`--sim ${sim} computes one amplitude; give --amplitude`);
    if (sim === 'tensor') {
      const r = tensorAmplitude(c, x);
      return one(r.re, r.im, { 'log2 multiplications': r.plan.log2flops.toFixed(2), 'largest tensor rank': r.plan.width });
    }
    const p = PathSum.of(c, Array(n).fill(0)).reduce();
    const r = p.amplitude(Array.from({ length: n }, (_, q) => bit(q)));
    return one(r.re, r.im, { 'paths summed': r.paths });
  }
  let amp: (i: bigint) => [number, number];
  if (sim === 'dd') {
    const dd = new DdPackage(n);
    const low = c.like(c.gates().flatMap((g) => (g.targets.length > 2 ? lower(c.like([g])).gates() : [g])));
    const e = dd.run(low);
    if (!opt.json) say(`# ${dd.size(e)} diagram nodes`);
    amp = (i) => dd.amplitude(e, i);
  } else if (sim === 'mps') {
    const r = runMpsState(c);
    if (!opt.json) say(`# estimated fidelity ${r.fidelity}, largest bond ${r.peakBond}`);
    amp = (i) => r.amplitude((q) => Number((i >> BigInt(q)) & 1n));
  } else if (sim === 'stabrank') {
    const s = new StabilizerRank(c);
    if (!opt.json) say(`# ${s.t} T gates, ${s.terms.length} stabilizer terms`);
    amp = (i) => s.amplitude(i);
  } else {
    const s = new StateVector(n);
    for (const g of fuseGates(c.gates())) s.apply(g);
    amp = (i) => [s.re[Number(i)], s.im[Number(i)]];
  }
  if (x !== null) return one(...amp(x));
  if (n > 16) throw new UsageError(`listing 2^${n} amplitudes is too much; give --amplitude`);
  const rows: { state: string; re: number; im: number }[] = [];
  for (let i = 0; i < 2 ** n; i++) {
    const [re, im] = amp(BigInt(i));
    if (Math.hypot(re, im) > 1e-10) rows.push({ state: i.toString(2).padStart(n, '0'), re, im });
  }
  if (opt.json) say(JSON.stringify({ amplitudes: rows }));
  else for (const r of rows) say(`${r.state}  ${r.re.toFixed(10)} ${r.im < 0 ? '-' : '+'} ${Math.abs(r.im).toFixed(10)}i  p=${(r.re ** 2 + r.im ** 2).toFixed(8)}`);
  return 0;
}
function runMpsState(c: Circuit): Mps {
  const s = new Mps(c.numQubits, { maxBond: number('bond', opt.bond, 64, 1, 1024) });
  for (const g of c.gates()) s.apply(g);
  return s;
}

function cmdCompile(): number {
  const c = load(positionals[1]);
  const o: CompileOptions = {
    level: number('level', opt.level, 2, 0, 3) as 0 | 1 | 2 | 3,
    basis: choice('basis', opt.basis, 'cx', ['cx', 'zsx', 'cz', 'clifford+t'] as const),
    epsilon: number('epsilon', opt.epsilon, 1e-6, 1e-25, 0.5, false),
    seed: number('seed', opt.seed, 1, 0, 2 ** 31),
    certify: !opt['no-certify'],
  };
  if (opt.device) o.device = opt.device;
  const r = compile(c, o);
  const err = (s: string): void => void process.stderr.write(s + '\n');
  err('pass               gates   2q    T  depth  certificate');
  for (const p of r.reports) {
    const methods = [...new Set(p.verdicts.map((v) => `${v.equal === true ? 'equal' : 'undecided'} (${v.method}, ${v.strength})`))].join('; ') || (o.certify ? 'nothing to check' : 'skipped');
    err(`${p.pass.padEnd(18)} ${String(p.gates).padStart(5)} ${String(p.twoQubit).padStart(4)} ${String(p.t).padStart(4)} ${String(p.depth).padStart(6)}  ${methods}`);
  }
  if (r.routed) err(`layout: logical -> physical ${r.routed.initial.join(' ')} ; final ${r.routed.final.join(' ')} ; swaps ${r.routed.swaps}`);
  if (r.errorBound) err(`approximation error bound ${r.errorBound.toExponential(3)}`);
  err(o.certify ? (r.certified ? 'every pass certified' : 'NOT every pass was certified') : 'certification skipped');
  const text = choice('format', opt.format, '3', ['2', '3'] as const) === '2' ? printQasm2(r.circuit) : printQasm3(r.circuit);
  if (opt.out) writeFileSync(opt.out, text);
  else process.stdout.write(text);
  return 0;
}

function cmdCheck(): number {
  const strip = (c: Circuit): Circuit => {
    if (!measurementsTerminal(c)) throw new UsageError('check needs circuits without mid-circuit measurement or control flow');
    return c.like(c.gates());
  };
  const a = load(positionals[1]);
  const b = load(positionals[2]);
  const v = checkEquivalence(strip(a), strip(b));
  const ma = a.ops.flatMap((o) => (o.kind === 'measure' ? [`${o.qubit}>${o.bit}`] : [])).sort().join();
  const mb = b.ops.flatMap((o) => (o.kind === 'measure' ? [`${o.qubit}>${o.bit}`] : [])).sort().join();
  const equal = v.equal && ma !== mb ? false : v.equal;
  const detail = v.equal && ma !== mb ? 'the gates agree but the measurements differ' : v.detail;
  if (opt.json) say(JSON.stringify({ ...v, equal, detail }));
  else say(`${equal === true ? 'equal up to global phase' : equal === false ? 'different' : 'undecided'}\nmethod: ${v.method} (${v.strength})\n${detail}`);
  return equal === true ? 0 : equal === false ? 1 : 2;
}

const list = (name: string, v: string | undefined, def: string, lo: number, hi: number, int: boolean): number[] => (v ?? def).split(',').map((x) => number(name, x, 0, lo, hi, int));

function cmdDecode(): number {
  const decoder = choice('decoder', opt.decoder, 'mwpm', ['mwpm', 'uf'] as const);
  if (opt.dem) {
    const dem = parseDem(read(opt.dem));
    const dec = decoder === 'mwpm' ? new MwpmDecoder(dem) : new UnionFindDecoder(dem);
    const lines = read(opt.syndromes).split('\n').map((s) => s.trim()).filter(Boolean);
    lines.forEach((l, i) => {
      if (l.length !== dem.detectors || /[^01]/.test(l)) throw new Error(`syndrome ${i + 1} needs ${dem.detectors} binary digits, got ${l.length}`);
      const r = dec.decode(Array.from(l, Number));
      const obs = Array.from({ length: Math.max(1, dem.observables) }, (_, k) => (r.observables >> k) & 1).join('');
      if (opt.json) say(JSON.stringify({ syndrome: l, observables: obs, weight: r.weight, edges: r.edges.map((e) => [dec.g.edges[e].a, dec.g.edges[e].b === dec.g.boundary ? 'boundary' : dec.g.edges[e].b]) }));
      else say(`${l}  observables ${obs}  weight ${r.weight.toFixed(3)}`);
    });
    return 0;
  }
  const ds = list('d', opt.d, '3,5,7', 2, 25, true);
  const ps = list('p', opt.p, '0.08,0.1,0.12', 1e-9, 0.4999, false);
  const shots = number('shots', opt.shots, 2000, 1, 10_000_000);
  const noise = choice('noise-kind', opt['noise-kind'], 'capacity', ['capacity', 'phenomenological', 'circuit'] as const) as NoiseKind;
  const code = choice('code', opt.code, 'surface', ['surface', 'repetition'] as const);
  const points: Point[] = [];
  if (!opt.json) say(`# ${code} code, ${noise} noise, ${decoder} decoder, ${shots} shots per point\nd   p         failures  rate        95% interval`);
  for (const d of ds)
    for (const p of ps) {
      const e: Experiment = { code, d, p, noise, rounds: number('rounds', opt.rounds, d, 1, 100) };
      const r = logicalErrorRate(e, shots, decoder, number('seed', opt.seed, 1, 0, 2 ** 31));
      points.push(r);
      if (!opt.json) say(`${String(d).padEnd(3)} ${String(p).padEnd(9)} ${String(r.failures).padEnd(9)} ${r.rate.toExponential(3).padEnd(11)} ${r.low.toExponential(2)} .. ${r.high.toExponential(2)}`);
    }
  const x = crossing(points);
  if (opt.json) say(JSON.stringify({ code, noise, decoder, points, crossing: x }));
  else say(x === null ? '# the two largest distances do not cross inside this range' : `# the two largest distances cross near p = ${x.toFixed(4)} (interpolated, not extrapolated to large distance)`);
  if (opt.plot) writeFileSync(opt.plot, thresholdSvg(points, `${code} code, ${noise} noise, ${decoder}`));
  return 0;
}

function cmdDem(): number {
  const d = number('d', opt.d, 3, 2, 25);
  process.stdout.write(printDem(buildDem({
    code: choice('code', opt.code, 'surface', ['surface', 'repetition'] as const), d, p: number('p', opt.p, 0.01, 1e-9, 0.4999, false), rounds: number('rounds', opt.rounds, d, 1, 100),
    noise: choice('noise-kind', opt['noise-kind'], 'capacity', ['capacity', 'phenomenological', 'circuit'] as const) as NoiseKind,
  })));
  return 0;
}

function main(): number {
  const cmd = positionals[0];
  if (opt.help || !cmd || cmd === 'help') {
    process.stdout.write(HELP);
    return cmd || opt.help ? 0 : 64;
  }
  switch (cmd) {
    case 'run': return cmdRun();
    case 'simulate': return cmdSimulate();
    case 'compile': return cmdCompile();
    case 'check': return cmdCheck();
    case 'decode': return cmdDecode();
    case 'dem': return cmdDem();
    case 'draw': {
      const svg = drawSvg(load(positionals[1]));
      if (opt.out) writeFileSync(opt.out, svg);
      else process.stdout.write(svg);
      return 0;
    }
    case 'print': {
      const c = load(positionals[1]);
      process.stdout.write(choice('format', opt.format, '3', ['2', '3'] as const) === '2' ? printQasm2(c) : printQasm3(c));
      return 0;
    }
    default: throw new UsageError(`unknown command ${cmd}; try hadamarsh --help`);
  }
}

try {
  process.exitCode = main();
} catch (e) {
  const err = e as Error;
  process.stderr.write(`error: ${err.message}\n`);
  process.exitCode = err instanceof UsageError ? 64 : 65;
}
