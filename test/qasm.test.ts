import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Mat } from '../src/core/matrix.ts';
import { Rng } from '../src/core/rng.ts';
import { parseQasm } from '../src/qasm/elaborate.ts';
import { QasmError } from '../src/qasm/lexer.ts';
import { formatAngle, printQasm2, printQasm3 } from '../src/qasm/printer.ts';
import { runDensity } from '../src/sim/density.ts';
import { runShots } from '../src/sim/runner.ts';
import { circuitUnitary, naiveUnitary } from '../src/sim/statevector.ts';
import { randomCircuit } from './util.ts';

const H3 = 'OPENQASM 3.0; include "stdgates.inc"; ';
const u = (s: string): Mat => circuitUnitary(parseQasm(H3 + s));
const same = (a: string, b: string, tol = 1e-12): void => assert.ok(u(a).maxDiff(u(b)) < tol, `${a} vs ${b}: ${u(a).maxDiff(u(b))}`);

test('gate definitions follow the OpenQASM 3 standard, global phase included', () => {
  // Reference matrices written out from the specification's definitions.
  same('qubit q; x q;', 'qubit q; U(pi, 0, pi) q; gphase(-pi/2);');
  same('qubit q; h q;', 'qubit q; U(pi/2, 0, pi) q; gphase(-pi/4);');
  same('qubit q; rx(0.7) q;', 'qubit q; U(0.7, -pi/2, pi/2) q; gphase(-0.7/2);');
  same('qubit q; ry(0.7) q;', 'qubit q; U(0.7, 0, 0) q; gphase(-0.35);');
  same('qubit q; rz(0.7) q;', 'qubit q; gphase(-0.35); U(0, 0, 0.7) q;');
  same('qubit q; u2(0.3, 0.4) q;', 'qubit q; gphase(-(0.3 + 0.4 + pi/2)/2); U(pi/2, 0.3, 0.4) q;');
  same('qubit q; u3(0.2, 0.3, 0.4) q;', 'qubit q; gphase(-(0.9)/2); U(0.2, 0.3, 0.4) q;');
  same('qubit[2] q; cu(0.2, 0.3, 0.4, 0.5) q[0], q[1];', 'qubit[2] q; p(0.5 - 0.1) q[0]; ctrl @ U(0.2, 0.3, 0.4) q[0], q[1];');
  same('qubit[2] q; cp(0.6) q[0], q[1];', 'qubit[2] q; ctrl @ p(0.6) q[0], q[1];');
  same('qubit q; p(0.6) q;', 'qubit q; ctrl @ gphase(0.6) q;');
  same('qubit q; sx q; sx q;', 'qubit q; x q;');
  same('qubit[2] q; crx(0.6) q[0], q[1];', 'qubit[2] q; ctrl @ rx(0.6) q[0], q[1];');
});

test('modifiers', () => {
  same('qubit q; inv @ s q;', 'qubit q; sdg q;');
  same('qubit q; pow(1/2) @ x q; pow(1/2) @ x q;', 'qubit q; x q;');
  same('qubit q; pow(1/2) @ x q;', 'qubit q; sx q;');
  same('qubit q; pow(-2) @ t q;', 'qubit q; sdg q;');
  same('qubit[2] q; ctrl @ pow(1/3) @ y q[0], q[1]; ctrl @ pow(2/3) @ y q[0], q[1];', 'qubit[2] q; cy q[0], q[1];', 1e-10);
  same('qubit[2] q; negctrl @ x q[0], q[1];', 'qubit[2] q; x q[0]; cx q[0], q[1]; x q[0];');
  same('qubit[3] q; ctrl(2) @ x q[0], q[1], q[2];', 'qubit[3] q; ccx q[0], q[1], q[2];');
  same('qubit[2] q; ctrl @ inv @ u3(0.1, 0.2, 0.3) q[1], q[0];', 'qubit[2] q; ctrl @ u3(-0.1, -0.3, -0.2) q[1], q[0];');
  same('gate g(a) x1, y1 { h x1; crz(a) x1, y1; } qubit[2] q; inv @ g(0.4) q[0], q[1];', 'qubit[2] q; crz(-0.4) q[0], q[1]; h q[0];');
  same('gate g x1 { h x1; t x1; } qubit q; pow(0.5) @ g q; pow(0.5) @ g q;', 'qubit q; h q; t q;', 1e-10);
});

test('loops, constants, aliases, slices and broadcasting', () => {
  same('const int n = 3; qubit[n] q; for uint i in [0:n-1] { rx(pi/(i+1)) q[i]; }', 'qubit[3] q; rx(pi) q[0]; rx(pi/2) q[1]; rx(pi/3) q[2];');
  same('qubit[4] q; h q[0:2:3];', 'qubit[4] q; h q[0]; h q[2];');
  same('qubit[4] q; let a = q[3] ++ q[0:1]; x a[0]; y a[2];', 'qubit[4] q; x q[3]; y q[1];');
  same('qubit[4] q; cx q[0:1], q[2:3];', 'qubit[4] q; cx q[0], q[2]; cx q[1], q[3];');
  same('qubit[3] q; for int i in {2, 0} x q[i];', 'qubit[3] q; x q[0]; x q[2];');
  same('qubit[3] q; x q[-1];', 'qubit[3] q; x q[2];');
  same('qubit[3] q; int k = 0; while (k < 3) { ry(0.1 * k) q[k]; k += 1; }', 'qubit[3] q; ry(0.1) q[1]; ry(0.2) q[2];');
  same('qubit q; if (2 ** 3 == 8 && !(1 > 2)) { x q; } else { z q; }', 'qubit q; x q;');
  same('def rot(qubit a, angle t) { rz(t) a; h a; } qubit[2] q; rot(q[1], pi/8);', 'qubit[2] q; rz(pi/8) q[1]; h q[1];');
  same('qubit q; rx(-2**2) q;', 'qubit q; rx(-4) q;');
  same('qubit q; rx(5 - 2 - 1) q; ry(8 / 4 / 2) q; rz(2 ** 3 ** 2 / 100) q;', 'qubit q; rx(2) q; ry(1) q; rz(5.12) q;');
  same('qubit q; int a = 7 / 2; rx(a) q;', 'qubit q; rx(3) q;');
});

test('dynamic circuits have the right distribution', () => {
  const probs = (s: string): Record<string, number> => runDensity(parseQasm(H3 + s)).probs;
  const tele = probs('qubit[3] q; bit[2] m; bit r; ry(1.1) q[0]; h q[1]; cx q[1], q[2]; cx q[0], q[1]; h q[0]; m[0] = measure q[0]; m[1] = measure q[1]; if (m[1]) x q[2]; if (m[0] == 1) z q[2]; ry(-1.1) q[2]; r = measure q[2];');
  for (const [k, p] of Object.entries(tele)) if (k[0] === '1') assert.ok(p < 1e-12);
  // Repeat until the coin reads 1: always ends in 1, with a run-time counter.
  const rus = runShots(parseQasm(H3 + 'qubit q; bit c; int n = 0; while (!c && n < 50) { reset q; h q; c = measure q; n += 1; } if (n > 1) { x q; }'), 400, 3);
  assert.deepEqual(Object.keys(rus.counts), ['1']);
  const par = probs('def parity(qubit[2] a, qubit b) -> bit { bit r; cx a[0], b; cx a[1], b; r = measure b; return r; } qubit[3] q; bit[2] o; h q[0]; x q[1]; o[0] = parity(q[0:1], q[2]); o[1] = measure q[0];');
  const byO: Record<string, number> = {};
  for (const [k, p] of Object.entries(par)) byO[k.slice(-2)] = (byO[k.slice(-2)] ?? 0) + p;
  assert.ok(Math.abs(byO['01'] - 0.5) < 1e-12 && Math.abs(byO['10'] - 0.5) < 1e-12);
  const set = probs('qubit q; bit[3] c = "101"; c[1] = measure q; c = c ^ 1;');
  assert.deepEqual(Object.keys(set), ['100']);
});

test('OpenQASM 2 programs', () => {
  const c = parseQasm('OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; creg c[2]; u2(0,pi) q[0]; cx q[0],q[1]; measure q -> c; if(c==3) x q[0];');
  assert.deepEqual(Object.keys(runDensity(c).probs).sort(), ['00', '11']);
  const d = parseQasm('OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; rx(2^3) q[0]; cu3(0.1,0.2,0.3) q[0],q[1]; U(0.1,0.2,0.3) q[1]; CX q[0],q[1];');
  const text = printQasm2(d);
  assert.match(text, /^OPENQASM 2\.0;/);
  assert.ok(circuitUnitary(parseQasm(text)).maxDiffPhase(circuitUnitary(d)) < 1e-12);
  assert.throws(() => parseQasm('OPENQASM 2.0; include "qelib1.inc"; qreg q[1]; opaque foo a;'), /opaque/);
});

test('printing and parsing again gives the same operator on 500 random circuits', () => {
  const rng = new Rng(1);
  for (let it = 0; it < 500; it++) {
    const c = randomCircuit(1 + rng.int(3), 10, rng);
    const want = naiveUnitary(c);
    assert.ok(circuitUnitary(parseQasm(printQasm3(c))).maxDiff(want) < 1e-12);
    assert.ok(circuitUnitary(parseQasm(printQasm2(c))).maxDiffPhase(want) < 1e-9);
  }
  for (const s of [
    'qubit[2] q; bit[2] c; bit[3] d; int k = 0; d[1:2] = measure q; if (d[1:2] == 3) { k = 4; } else { reset q[0]; k = -1; } while (k > 1) { k -= 1; x q[1]; } if (k > 0) x q[0]; c = measure q;',
    'def f(qubit a) -> bit { return measure a; } qubit q; bit[2] c; h q; c[0] = f(q); h q; c[1] = f(q);',
  ]) {
    const a = parseQasm(H3 + s);
    const b = parseQasm(printQasm3(a));
    const pa = runDensity(a).probs;
    const pb = runDensity(b).probs;
    assert.deepEqual(Object.keys(pa).sort(), Object.keys(pb).sort());
    for (const k of Object.keys(pa)) assert.ok(Math.abs(pa[k] - pb[k]) < 1e-12);
  }
});

test('angles print readably and exactly', () => {
  assert.equal(formatAngle(Math.PI / 4), 'pi/4');
  assert.equal(formatAngle((-3 * Math.PI) / 8), '-3*pi/8');
  assert.equal(formatAngle(0.3), '0.3');
  const rng = new Rng(2);
  for (let i = 0; i < 2000; i++) {
    const a = rng.next() < 0.5 ? (rng.int(200) - 100) * (Math.PI / rng.pick([1, 2, 3, 8, 64])) : rng.normal() * 10 ** (rng.int(20) - 10);
    const c = parseQasm(`${H3}qubit q; rz(${formatAngle(a)}) q;`).gates()[0];
    assert.ok(Math.abs(c.params[0] - a) <= 4e-16 * Math.abs(a));
  }
});

test('errors say what and where', () => {
  const bad = (src: string, msg: RegExp, line: number, col?: number, hint?: RegExp): void => {
    try {
      parseQasm(src);
    } catch (e) {
      assert.ok(e instanceof QasmError, String(e));
      assert.match(e.plain, msg);
      assert.equal(e.line, line);
      if (col !== undefined) assert.equal(e.col, col);
      if (hint) assert.match(e.hint ?? '', hint);
      return;
    }
    assert.fail(`no error for ${src}`);
  };
  const h = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n';
  bad('OPENQASM 3.0;\nqubit q;\nh q;', /gate h is not defined/, 3, 1, /stdgates/);
  bad(h + 'qubit[2] q;\nccnot q[0], q[1];', /ccnot is not defined/, 4, 1);
  bad(h + 'qubit[2] qr;\nh qq[0];', /qq is not declared/, 4, 3, /qr/);
  bad(h + 'qubit[2] q;\ncx q[0], q[2];', /outside a register of size 2/, 4, 12, /0 to 1/);
  bad(h + 'qubit[2] q;\ncx q[0], q[0];', /same qubit twice/, 4);
  bad(h + 'qubit[2] q;\nrx q[0];', /takes 1 parameter, got 0/, 4);
  bad(h + 'qubit[2] q;\nh q[0], q[1];', /acts on 1 qubit, got 2/, 4);
  bad(h + 'qubit q;\nh q\nx q;', /expected ;/, 4, 4, /semicolon/);
  bad(h + 'qubit q;\nbit b = measure q;\nrx(b) q;', /compile time/, 5);
  bad(h + 'qubit q;\nif (true) { x q;', /never closed/, 4);
  bad('OPENQASM 4.0;', /not supported/, 1);
  bad(h + 'const int n = 3;\nn = 4;', /constant/, 4);
  bad(h + 'qubit q; int x1 = 1 / 0;', /division by zero/, 3);
  bad(h + 'qubit q;\ngate g a { h a; g a; }\ng q;', /too deeply/, 4);
  bad(h + 'qubit q; while (true) { x q; }', /never becomes false|more than/, 3);
  bad(h + 'input angle a;', /supported OpenQASM subset/, 3);
  bad(h + 'qubit[2] a; qubit[3] b; cx a, b;', /sizes 2 and 3/, 3);
  bad(h + 'qubit[99999999] a;', /limit/, 3);
  bad('qubit q; "abc', /never closed/, 1);
  bad('@', /expected a statement/, 1);
  bad(h + 'qubit q; rx(constructor) q;', /constructor is not declared/, 3);
  bad('OPENQASM 3.0; qubit q; toString q;', /toString is not defined/, 1);
  bad(h + 'qubit q; rx(1e400) q;', /not finite/, 3);
  bad(h + 'qubit q; for int i in [9007199254740992:9007199254740994] { x q; }', /out of range/, 3);
  bad(h + 'qubit q; gate g a { for int i in [1e400:1e400] { x a; } } g q;', /out of range/, 3);
});

test('fuzzing: 20000 damaged programs either parse or raise a located error', () => {
  const rng = new Rng(9);
  const seeds = [
    H3 + 'qubit[3] q; bit[3] c; gate g(a) x1, y1 { ctrl @ rx(a/2) x1, y1; } def f(qubit z) -> bit { return measure z; } for int i in [0:1] { g(pi) q[i], q[i+1]; } c[0] = f(q[0]); if (c[0]) { x q[1]; } else { reset q[2]; } while (c != 0) { c = measure q; }',
    'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; creg c[2]; u3(pi/2,0,-pi) q[0]; cx q[0],q[1]; if(c==1) x q[0]; measure q -> c; barrier q;',
  ];
  const bits = ['{', '}', '(', ')', '[', ']', ';', ',', '@', 'ctrl', 'inv', 'pow', 'measure', '->', '=', 'q', '0', '9e9', '"', 'if', 'for', 'in', ':', '**', '-', '/', '\n', 'int', 'bit', 'qubit', 'π', '//', '/*', '~', '<<'];
  let ok = 0;
  let located = 0;
  for (let it = 0; it < 20000; it++) {
    let s = rng.pick(seeds);
    for (let k = 1 + rng.int(4); k > 0; k--) {
      const i = rng.int(s.length);
      const r = rng.int(4);
      if (r === 0) s = s.slice(0, i) + s.slice(i + 1 + rng.int(6));
      else if (r === 1) s = s.slice(0, i) + rng.pick(bits) + s.slice(i);
      else if (r === 2) s = s.slice(0, i) + String.fromCharCode(32 + rng.int(95)) + s.slice(i + 1);
      else {
        const j = rng.int(s.length);
        s = s.slice(0, i) + s.slice(j, j + rng.int(20)) + s.slice(i);
      }
    }
    try {
      parseQasm(s);
      ok++;
    } catch (e) {
      assert.ok(e instanceof QasmError, `${(e as Error).stack}\n${s}`);
      assert.ok(e.line >= 1 && e.col >= 1);
      located++;
    }
  }
  assert.ok(ok > 100 && located > 5000, `${ok} parsed, ${located} rejected`);
  for (const deep of ['('.repeat(5000), 'qubit q; ' + 'if (true) {'.repeat(3000), H3 + 'qubit q; rx(' + '-'.repeat(4000) + '1) q;']) assert.throws(() => parseQasm(deep), QasmError);
});

test('run-time integers truncate, and wide registers keep every bit', () => {
  const bits = (src: string): string => Object.keys(runShots(parseQasm(`OPENQASM 3.0; include "stdgates.inc"; qubit[3] q; bit[3] m; bit[4] r; ${src}`), 1).counts)[0].slice(0, 4);
  // m reads 101, so int(m) is 5 at run time only.
  const set = 'x q[0]; x q[2]; m = measure q; ';
  assert.equal(bits(`${set}int a = int(m) - 12; a = a / 2; r = a + 8;`), '0101'); // -7/2 is -3
  assert.equal(bits(`${set}int a = int(m); int b = a / 2; r = b;`), '0010');
  assert.equal(bits(`${set}float f = int(m); int b = f / 2.0; r = b;`), '0010');
  const w = '1'.padStart(60, '10');
  const c = parseQasm(`OPENQASM 3.0; qubit q; bit[60] c = "${w}"; bit[40] d; d = ~d;`);
  const key = Object.keys(runShots(c, 1).counts)[0];
  assert.equal(key, '1'.repeat(40) + w);
  assert.equal(Object.keys(runShots(parseQasm(printQasm3(c)), 1).counts)[0], key);
});
