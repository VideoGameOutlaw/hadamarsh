import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, test } from 'node:test';
import { fileURLToPath } from 'node:url';

const main = fileURLToPath(new URL('../src/cli/main.ts', import.meta.url));
const ex = (f: string): string => fileURLToPath(new URL(`../examples/${f}`, import.meta.url));
const dir = mkdtempSync(join(tmpdir(), 'hadamarsh-'));
after(() => rmSync(dir, { recursive: true, force: true }));
const run = (args: string[], input = ''): { out: string; err: string; code: number | null } => {
  const r = spawnSync(process.execPath, ['--disable-warning=ExperimentalWarning', main, ...args], { input, encoding: 'utf8' });
  return { out: r.stdout, err: r.stderr, code: r.status };
};

test('run, every simulator on the Bell pair', () => {
  for (const sim of ['statevector', 'stabilizer', 'mps', 'density', 'trajectory']) {
    const r = run(['run', ex('bell.qasm'), '--sim', sim, '--shots', '400', '--json']);
    assert.equal(r.code, 0, r.err);
    const j = JSON.parse(r.out);
    assert.deepEqual(Object.keys(j.counts).sort(), ['00', '11'], sim);
  }
  assert.equal(run(['run', ex('adder.qasm'), '--shots', '5', '--json']).out.includes('"01001":5'), true);
  const tele = JSON.parse(run(['run', ex('teleport.qasm'), '--shots', '300', '--json']).out);
  assert.ok(Object.keys(tele.counts).every((k) => k.startsWith('0 ')));
});

test('simulate: one amplitude by six methods', () => {
  const want = 0.97227182413;
  for (const sim of ['statevector', 'dd', 'mps', 'tensor', 'paths']) {
    const r = run(['simulate', ex('grover3.qasm'), '--sim', sim, '--amplitude', '101', '--json']);
    const j = JSON.parse(r.out);
    assert.ok(Math.abs(j.re - want) < 1e-9 && Math.abs(j.im) < 1e-9, `${sim} ${r.out}`);
  }
  const t = run(['simulate', '-', '--sim', 'stabrank', '--json'], 'OPENQASM 3.0; include "stdgates.inc"; qubit q; h q; t q; h q;');
  const amps = JSON.parse(t.out).amplitudes;
  assert.ok(Math.abs(amps[0].re ** 2 + amps[0].im ** 2 - Math.cos(Math.PI / 8) ** 2) < 1e-12);
  assert.deepEqual(run(['simulate', ex('bell.qasm'), '--sim', 'stabilizer']).out.trim().split('\n').sort(), ['+XX', '+ZZ']);
});

test('compile then check; check finds a difference', () => {
  const out = join(dir, 'o.qasm');
  for (const extra of [['--level', '3'], ['--basis', 'zsx'], ['--basis', 'cz', '--level', '1'], ['--format', '2']]) {
    const r = run(['compile', ex('grover3.qasm'), '-o', out, ...extra]);
    assert.equal(r.code, 0, r.err);
    assert.match(r.err, /every pass certified/);
    const c = run(['check', ex('grover3.qasm'), out]);
    assert.equal(c.code, 0, c.out);
    assert.match(c.out, /equal up to global phase/);
  }
  writeFileSync(out, readFileSync(ex('grover3.qasm'), 'utf8').replace('[1:2]', '[1:3]'));
  assert.equal(run(['check', ex('grover3.qasm'), out]).code, 1);
  const r = run(['compile', ex('qft4.qasm'), '--device', 'line-5', '--basis', 'cz']);
  assert.match(r.err, /every pass certified/);
  assert.match(r.err, /swaps \d+/);
});

test('decode, dem and plot', () => {
  const dem = join(dir, 'm.dem');
  const syn = join(dir, 's.txt');
  const svg = join(dir, 'p.svg');
  writeFileSync(dem, run(['dem', '--code', 'repetition', '--d', '5', '--p', '0.1']).out);
  writeFileSync(syn, '0000\n1000\n0110\n1111\n');
  for (const d of ['mwpm', 'uf']) {
    const r = run(['decode', '--dem', dem, '--syndromes', syn, '--decoder', d, '--json']);
    const rows = r.out.trim().split('\n').map((l) => JSON.parse(l));
    // Syndrome 1000 is a flip of bit 0, the logical bit; 0110 is bit 2; 1111 is bits 1 and 3.
    assert.deepEqual(rows.map((x) => x.observables), ['0', '1', '0', '0'], d);
  }
  const j = JSON.parse(run(['decode', '--d', '3,5', '--p', '0.02,0.2', '--shots', '500', '--plot', svg, '--json']).out);
  assert.equal(j.points.length, 4);
  assert.ok(j.crossing > 0.02 && j.crossing < 0.2);
  assert.match(readFileSync(svg, 'utf8'), /distance 5/);
});

test('draw and print', () => {
  assert.match(run(['draw', ex('repeat_until_success.qasm')]).out, /^<svg[^]*while[^]*<\/svg>/);
  assert.match(run(['print', ex('bell.qasm'), '--format', '2']).out, /measure q\[1\] -> c\[1\];/);
  assert.match(run(['print', '-'], 'qubit q; U(1,2,3) q;').out, /U\(1, 2, 3\) q\[0\];/);
});

test('mistakes give short errors and distinct exit codes', () => {
  const e = (args: string[], msg: RegExp, code: number, input = ''): void => {
    const r = run(args, input);
    assert.equal(r.code, code, r.err);
    assert.match(r.err, msg);
    assert.ok(!r.err.includes('    at '), 'no stack trace');
  };
  e(['run'], /file name is needed/, 64);
  e(['frobnicate'], /unknown command/, 64);
  e(['run', join(dir, 'none.qasm')], /ENOENT/, 65);
  e(['run', '-'], /line 1, column 13/, 65, 'qubit[2] q; h q;');
  e(['run', ex('bell.qasm'), '--shots=-5'], /--shots must be/, 64);
  e(['run', ex('bell.qasm'), '--sim', 'magic'], /--sim must be one of/, 64);
  e(['run', ex('bell.qasm'), '--noise', 'p1=2'], /noise p1/, 64);
  e(['run', ex('bell.qasm'), '--bogus'], /bogus/, 64);
  e(['simulate', ex('bell.qasm'), '--amplitude', '0'], /2 binary digits/, 64);
  e(['simulate', ex('teleport.qasm')], /mid-circuit/, 64);
  e(['compile', ex('bell.qasm'), '--device', 'moon-3'], /unknown device/, 65);
  e(['decode', '--p', '0.9'], /--p must be/, 64);
  assert.equal(run(['--help']).code, 0);
});
