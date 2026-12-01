import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { Circuit, type GateOp } from '../src/core/circuit.ts';
import { Rng } from '../src/core/rng.ts';
import { circuitUnitary } from '../src/sim/statevector.ts';
import { CHIPS, chipArity, fromText, insertOp, makeOp, moveOp, removeOp, replaceOp, resize, runTo, toText, usedQubits } from '../src/web/model.ts';
import { bloch, dials, entanglement, phaseColour, pond, reeds, zxSvg } from '../src/web/pictures.ts';
import { SAMPLES } from '../src/web/samples.ts';
import { SurfaceLab } from '../src/web/surface-model.ts';
import { circuitToZx } from '../src/zx/graph.ts';
import { layout } from '../src/view/draw.ts';
import { FakeElement, install } from './fake-dom.ts';

const chip = (id: string) => CHIPS.find((c) => c.id === id)!;

test('editing a circuit keeps text and picture in step through 2000 random edits', () => {
  const rng = new Rng(1);
  let c = new Circuit(3);
  for (let it = 0; it < 2000; it++) {
    const k = rng.int(6);
    const gates = c.ops;
    try {
      if (k < 3 && c.ops.length < 25) {
        const ch = rng.pick(CHIPS);
        c = insertOp(c, makeOp(ch, rng.shuffle([...Array(c.numQubits).keys()]).slice(0, chipArity(ch))), rng.int(8));
      } else if (k === 3 && gates.length) c = removeOp(c, rng.pick(gates));
      else if (k === 4 && gates.length) c = moveOp(c, rng.pick(gates), rng.int(c.numQubits), rng.int(8));
      else if (k === 5) c = resize(c, c.numQubits + (rng.next() < 0.5 ? 1 : -1));
    } catch (e) {
      assert.match((e as Error).message, /needs|fit|holds|remove|different/);
      continue;
    }
    const back = fromText(toText(c));
    assert.equal(back.numQubits, c.numQubits);
    assert.equal(layout(back).placed.length, layout(c).placed.length);
    assert.ok(usedQubits(c.ops) <= c.numQubits);
    if (it % 20 === 0 && c.numQubits <= 5) {
      const g = (x: Circuit): Circuit => new Circuit(x.numQubits, 0, x.gates());
      assert.ok(circuitUnitary(g(back)).maxDiff(circuitUnitary(g(c))) < 1e-10);
    }
  }
});

test('insertion respects columns', () => {
  let c = new Circuit(2).h(0).x(0).x(1);
  c = insertOp(c, makeOp(chip('z'), [0]), 1);
  assert.deepEqual(c.gates().filter((g) => g.targets[0] === 0).map((g) => g.name), ['h', 'z', 'x']);
  c = insertOp(c, makeOp(chip('cx'), [1, 0]), 99);
  assert.deepEqual((c.ops.at(-1) as GateOp).controls, [1]);
  const late = insertOp(new Circuit(2).x(0).x(0).y(1), makeOp(chip('h'), [1]), 1);
  assert.deepEqual(late.gates().filter((g) => g.targets[0] === 1).map((g) => g.name), ['y', 'h']);
  const op = c.ops[0];
  assert.equal(replaceOp(c, op, makeOp(chip('y'), [0])).gates()[0].name, 'y');
  assert.throws(() => makeOp(chip('cx'), [1, 1]), /different/);
  assert.throws(() => fromText('qubit[20] q;'), /up to 10/);
});

test('every sample runs, steps and draws', () => {
  for (const s of SAMPLES) {
    const c = fromText(s.text);
    for (let k = 0; k <= c.ops.length; k++) {
      const r = runTo(c, k, 3);
      assert.ok(Math.abs(r.state.norm() - 1) < 1e-10);
      for (const svg of [reeds(r.state, 320), dials(r.state), pond(entanglement(r.state))]) assert.ok(!/NaN|undefined/.test(svg));
    }
    if (c.isUnitary()) assert.match(zxSvg(circuitToZx(c)), /^<svg/);
  }
});

test('Bloch vectors and entanglement of known states', () => {
  const near = (b: { x: number; y: number; z: number }, v: number[]): void => [b.x, b.y, b.z].forEach((t, i) => assert.ok(Math.abs(t - v[i]) < 1e-12));
  const st = (c: Circuit) => runTo(c, 99, 1).state;
  near(bloch(st(new Circuit(1)), 0), [0, 0, 1]);
  near(bloch(st(new Circuit(1).h(0)), 0), [1, 0, 0]);
  near(bloch(st(new Circuit(1).h(0).s(0)), 0), [0, 1, 0]);
  const e = entanglement(st(new Circuit(3).h(0).cx(0, 1)));
  assert.ok(Math.abs(e.single[0] - 1) < 1e-9 && e.single[2] < 1e-9 && Math.abs(e.mutual[0][1] - 2) < 1e-9 && e.mutual[0][2] < 1e-9);
  assert.match(phaseColour(-1), /^rgb\(\d+,\d+,\d+\)$/);
});

test('surface sandbox: single errors always recover, logical chains never do', () => {
  for (const d of [3, 5, 7])
    for (const dec of ['mwpm', 'uf'] as const) {
      const lab = new SurfaceLab(d);
      for (let q = 0; q < lab.code.n; q++)
        for (const p of ['X', 'Y', 'Z'] as const) {
          lab.clear();
          lab.errors[q] = p;
          for (const sp of ['X', 'Z'] as const) assert.equal(lab.decode(sp, dec).logicalFlip, false);
          assert.equal(lab.decode('X', dec).lit.length > 0, p !== 'Z');
        }
      lab.clear();
      for (const q of lab.code.logicalX) lab.errors[q] = 'X';
      const r = lab.decode('X', dec);
      assert.deepEqual([r.lit.length, r.logicalFlip], [0, true]);
    }
  // The correction, applied as errors, clears every flag.
  const rng = new Rng(2);
  const lab = new SurfaceLab(5);
  for (let it = 0; it < 300; it++) {
    lab.scatter(0.15, rng);
    const r = lab.decode('X', 'mwpm');
    for (const l of r.links) assert.ok(lab.code.plaquettes[l.a].corners.includes(l.data) && (l.b === null || lab.code.plaquettes[l.b].corners.includes(l.data)));
    const flips = new Set<number>();
    for (const q of r.correction) if (!flips.delete(q)) flips.add(q);
    for (const q of flips) lab.errors[q] = ({ I: 'X', X: 'I', Y: 'Z', Z: 'Y' } as const)[lab.errors[q]];
    const after = lab.decode('X', 'mwpm');
    assert.equal(after.lit.length, 0);
    assert.equal(after.logicalFlip, r.logicalFlip);
  }
});

test('every id the scripts ask for exists in the page', () => {
  const html = readFileSync(new URL('../web/index.html', import.meta.url), 'utf8');
  const have = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]));
  for (const f of ['bench', 'marsh', 'flats', 'app', 'dom']) {
    const src = readFileSync(new URL(`../src/web/${f}.ts`, import.meta.url), 'utf8');
    for (const m of src.matchAll(/\$(?:<\w+>)?\('([\w-]+)'\)/g)) assert.ok(have.has(m[1]), `${f}.ts asks for #${m[1]}`);
  }
});

test('the studio starts and its controls work against a stand-in DOM', async () => {
  install(new URL('../web/index.html', import.meta.url));
  await import('../src/web/app.ts');
  const id = (s: string): FakeElement => FakeElement.ids.get(s)!;
  assert.match(id('source').value, /qubit\[3\] q;/);
  assert.match(id('reeds').innerHTML, /<ellipse/);
  const chipEl = (c: string): FakeElement => id('palette').children.find((e) => e.dataset['chip'] === c)!;
  const cell = (q: number, k: number): FakeElement => id('board').children[q].children[k];
  id('clear').fire('click');
  assert.ok(!/h q/.test(id('source').value));
  chipEl('h').fire('click');
  cell(0, 0).fire('click');
  chipEl('cx').fire('click');
  cell(0, 1).fire('click');
  cell(2, 1).fire('click');
  assert.match(id('source').value, /h q\[0\];\ncx q\[0\], q\[2\];/);
  cell(1, 0).fire('keydown', { key: 'x' });
  assert.match(id('source').value, /x q\[1\];/);
  cell(1, 0).fire('keydown', { key: 'Delete' });
  assert.ok(!/\nx q\[1\];/.test(id('source').value));
  cell(0, 0).fire('keydown', { key: 'Escape' });
  cell(0, 0).fire('keydown', { key: 'ArrowRight' });
  chipEl('rx').fire('dragstart');
  cell(1, 0).fire('drop');
  assert.match(id('source').value, /rx\(pi\/4\) q\[1\];/);
  cell(1, 0).fire('click');
  const inp = id('inspector').children.find((e) => e.tag === 'input')!;
  inp.value = 'pi/3';
  inp.fire('change');
  assert.match(id('source').value, /rx\(pi\/3\) q\[1\];/);
  id('source').value = 'qubit q; nope q;';
  id('source').fire('input');
  await new Promise((r) => setTimeout(r, 260));
  assert.equal(id('source-error').hidden, false);
  assert.match(id('source-error').textContent, /not defined/);
  id('source').value = SAMPLES[5].text;
  id('source').fire('input');
  await new Promise((r) => setTimeout(r, 260));
  assert.equal(id('source-error').hidden, true);
  id('tab-marsh').fire('click');
  assert.match(id('zx-picture').innerHTML, /spider/);
  id('zx-step').fire('click');
  id('zx-run').fire('click');
  assert.match(id('zx-next').textContent, /Nothing left/);
  id('zx-extract').fire('click');
  assert.match(id('zx-verdict').textContent, /Equal to the bench circuit/);
  id('zx-back').fire('click');
  id('zx-reset').fire('click');
  id('tab-flats').fire('keydown', { key: 'ArrowRight' });
  assert.equal(id('panel-notes').hidden, false);
  id('map').children[0].children[0].fire('click');
  id('map').children[1].children[1].fire('keydown', { key: 'z' });
  assert.match(id('verdict').textContent, /Recovered|Lost/);
  id('storm').fire('click');
  id('survey').fire('click');
  assert.match(id('survey-result').textContent, /2000 runs/);
  id('more').fire('click');
  id('resample').fire('click');
});
