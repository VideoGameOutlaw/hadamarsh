// Plant one bug at a time in a throw-away copy and make sure the named test file notices.
import { spawnSync } from 'node:child_process';
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const only = process.argv[2] ?? '';
const BUGS = [
  ['src/core/gates.ts', "case 'sdg': return Mat.of([[1, 0], [0, [0, -1]]]);", "case 'sdg': return Mat.of([[1, 0], [0, [0, 1]]]);", 'sim', 'S dagger without the dagger'],
  ['src/sim/statevector.ts', 'for (let j = cmask | bit; j < N; j = (j + 1) | cmask | bit)', 'for (let j = bit; j < N; j = (j + 1) | bit)', 'sim', 'controls ignored'],
  ['src/sim/tableau.ts', 'r[i] ^= xa & zb & (xb ^ za ^ 1);', 'r[i] ^= xa & zb & (xb ^ za);', 'sim', 'wrong CNOT sign rule'],
  ['src/sim/tableau.ts', '(x1 & z1 & z2 & ~x2) |', '', 'sim', 'missing term in the row-sum phase'],
  ['src/sim/stabrank.ts', 'this.gamma[p] = (this.gamma[p] + 3) & 3;', 'this.gamma[p] = (this.gamma[p] + 1) & 3;', 'sim', 'CH-form S in the wrong direction'],
  ['src/sim/mps.ts', 'm = SWAP.mul(m).mul(SWAP);', '', 'sim', 'matrix product state ignores qubit order'],
  ['src/sim/pathsum.ts', "this.addTerm('', lin === 2 ? 1 : -1);", '', 'sim', 'omega rule drops its phase'],
  ['src/sim/density.ts', 'sup = sup.add(k.conj().kron(k))', 'sup = sup.add(k.kron(k))', 'sim', 'channel without conjugation'],
  ['src/sim/dd.ts', 'return this.identity(l);', 'return this.zero();', 'sim', 'decision diagram drops the inactive branch'],
  ['src/compile/peephole.ts', 'if (x === null || x !== axis(b, q)) return false;', 'if (x === null) return false;', 'compile', 'peephole commutes X past Z'],
  ['src/compile/ring.ts', 'x[0] * y[0] - x[1] * y[3] - x[2] * y[2] - x[3] * y[1],', 'x[0] * y[0] - x[1] * y[3] + x[2] * y[2] - x[3] * y[1],', 'compile', 'omega multiplication sign'],
  ['src/compile/gridsynth.ts', 'const limit = fmul(ONE - e2 / 2n, rootK);', 'const limit = fmul(ONE - e2 * 2n, rootK);', 'compile', 'epsilon region twice as wide'],
  ['src/compile/route.ts', 'if (la >= 0) l2p[la] = b;', 'if (la >= 0) l2p[la] = a;', 'compile', 'router loses a qubit'],
  ['src/zx/simplify.ts', 'for (const x of both) g.addPhase(x, pu + pv + 1);', 'for (const x of both) g.addPhase(x, pu + pv);', 'zx', 'pivot forgets pi'],
  ['src/zx/simplify.ts', 'for (const n of ns) g.addPhase(n, -p);', 'for (const n of ns) g.addPhase(n, p);', 'zx', 'local complementation sign'],
  ['src/zx/extract.ts', 'rev.push(cx(wireOf.get(vt)!, wireOf.get(vs)!));', 'rev.push(cx(wireOf.get(vs)!, wireOf.get(vt)!));', 'zx', 'extraction CNOT reversed'],
  ['src/qec/blossom.ts', 'if (this.label[b] === 0) this.lab[b] += 2 * d;', 'if (this.label[b] === 0) this.lab[b] += d;', 'qec', 'blossom dual updated by half'],
  ['src/qec/blossom.ts', 'if (p % 2 === 0) return p;', 'return p;', 'qec', 'blossom parity ignored'],
  ['src/qec/decode.ts', 'Math.min(direct(i, j), out(i) + out(j))', 'direct(i, j)', 'qec', 'pairs may not both end on the boundary'],
  ['src/qec/decode.ts', 'touches[a] |= touches[b];', '', 'qec', 'union-find forgets the boundary'],
  ['src/qec/dem.ts', 'z[o.c] ^= z[o.t];', '', 'qec', 'Z does not spread through CNOT'],
  ['src/qasm/parser.ts', "const b = this.expr(op === '**' ? prec : prec + 1);", 'const b = this.expr(prec);', 'qasm', 'right-associative subtraction'],
  ['src/qasm/elaborate.ts', 'case \'inv\': return this.applyMods(rest, name, params, qs, at, level).reverse().map(inverseOp);', 'case \'inv\': return this.applyMods(rest, name, params, qs, at, level).map(inverseOp);', 'qasm', 'inv does not reverse'],
  ['src/algo/variational.ts', 'grad[index] += scale * lam.inner(t)[1];', 'grad[index] = scale * lam.inner(t)[1];', 'algo', 'shared parameters overwrite'],
  ['src/web/model.ts', '|| (order.get(o) ?? Infinity) < col', '', 'web', 'insertion breaks column order'],
].filter((b) => b[4].includes(only));

let missed = 0;
for (const [file, from, to, suite, what] of BUGS) {
  const dir = mkdtempSync(join(tmpdir(), 'hadamarsh-planted-'));
  try {
    for (const d of ['src', 'test', 'web', 'examples', 'package.json']) cpSync(join(root, d), join(dir, d), { recursive: true });
    const path = join(dir, file);
    const text = readFileSync(path, 'utf8');
    if (!text.includes(from)) throw new Error(`${file} no longer contains the text to damage: ${from}`);
    writeFileSync(path, text.replace(from, to));
    const r = spawnSync(process.execPath, ['--test', '--test-timeout=120000', join(dir, 'test', `${suite}.test.ts`)], { encoding: 'utf8', cwd: dir, timeout: 180000 });
    const caught = r.status !== 0;
    if (!caught) missed++;
    console.log(`${caught ? 'caught' : 'MISSED'}  ${what} (${file})`);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}
console.log(`${BUGS.length - missed} of ${BUGS.length} planted bugs caught`);
process.exit(missed ? 1 : 0);
