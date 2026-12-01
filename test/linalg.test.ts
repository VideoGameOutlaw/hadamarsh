import assert from 'node:assert/strict';
import { test } from 'node:test';
import { completeColumns, csd, eigHermitian, eigUnitary, randomUnitary, svd, unitaryPower } from '../src/core/linalg.ts';
import { det, Mat } from '../src/core/matrix.ts';
import { Rng } from '../src/core/rng.ts';

const random = (r: number, c: number, rng: Rng): Mat => {
  const m = new Mat(r, c);
  for (let k = 0; k < r * c; k++) {
    m.re[k] = rng.normal();
    m.im[k] = rng.normal();
  }
  return m;
};

test('the generator repeats and is uniform', () => {
  const a = new Rng(5);
  const b = new Rng(5);
  for (let i = 0; i < 100; i++) assert.equal(a.u32(), b.u32());
  let s = 0;
  let s2 = 0;
  for (let i = 0; i < 100000; i++) {
    const x = a.next();
    s += x;
    s2 += x * x;
  }
  assert.ok(Math.abs(s / 1e5 - 0.5) < 0.005 && Math.abs(s2 / 1e5 - 1 / 3) < 0.005);
});

test('Hermitian eigendecomposition reconstructs, including degenerate spectra', () => {
  const rng = new Rng(1);
  for (let it = 0; it < 200; it++) {
    const n = 1 + rng.int(8);
    const u = randomUnitary(n, rng);
    const w = Array.from({ length: n }, () => (it % 2 ? rng.int(3) : rng.normal()));
    const h = u.mul(Mat.diag(w.map((x) => [x, 0] as const))).mul(u.dagger());
    const e = eigHermitian(h);
    assert.ok(e.v.unitarityError() < 1e-12);
    assert.ok(e.v.mul(Mat.diag([...e.w].map((x) => [x, 0] as const))).mul(e.v.dagger()).maxDiff(h) < 1e-12);
    [...w].sort((a, b) => a - b).forEach((x, i) => assert.ok(Math.abs(x - e.w[i]) < 1e-11));
  }
});

test('SVD reconstructs tall, wide and rank-deficient matrices', () => {
  const rng = new Rng(2);
  for (let it = 0; it < 300; it++) {
    const m = 1 + rng.int(9);
    const n = 1 + rng.int(9);
    let a = random(m, n, rng);
    if (it % 3 === 0) {
      const k = 1 + rng.int(Math.min(m, n));
      a = random(m, k, rng).mul(random(k, n, rng));
    }
    const f = svd(a);
    const r = Math.min(m, n);
    const s = new Mat(r, r);
    f.s.forEach((x, i) => s.set(i, i, x));
    assert.ok(f.u.mul(s).mul(f.v.dagger()).maxDiff(a) < 1e-11);
    assert.ok(f.u.dagger().mul(f.u).maxDiff(Mat.id(r)) < 1e-11);
    assert.ok(f.v.dagger().mul(f.v).maxDiff(Mat.id(r)) < 1e-11);
    for (let i = 1; i < r; i++) assert.ok(f.s[i] <= f.s[i - 1]);
  }
  const z = svd(new Mat(4, 3));
  assert.deepEqual([...z.s], [0, 0, 0]);
  assert.ok(z.u.dagger().mul(z.u).maxDiff(Mat.id(3)) < 1e-12);
});

test('cosine-sine decomposition reconstructs generic and structured unitaries', () => {
  const rng = new Rng(3);
  const check = (u: Mat): void => {
    const h = u.rows / 2;
    const f = csd(u);
    const L = Mat.id(2 * h);
    const R = Mat.id(2 * h);
    L.paste(0, 0, f.l0);
    L.paste(h, h, f.l1);
    R.paste(0, 0, f.r0);
    R.paste(h, h, f.r1);
    const M = new Mat(2 * h, 2 * h);
    for (let i = 0; i < h; i++) {
      M.set(i, i, f.c[i]);
      M.set(i, h + i, -f.s[i]);
      M.set(h + i, i, f.s[i]);
      M.set(h + i, h + i, f.c[i]);
    }
    assert.ok(L.mul(M).mul(R).maxDiff(u) < 1e-10, `error ${L.mul(M).mul(R).maxDiff(u)}`);
  };
  for (let it = 0; it < 100; it++) check(randomUnitary(2 ** (1 + rng.int(4)), rng));
  for (const n of [2, 4, 8, 16]) {
    check(Mat.id(n));
    const anti = new Mat(n, n);
    for (let i = 0; i < n; i++) anti.set(i, n - 1 - i, 1);
    check(anti);
    check(randomUnitary(n / 2, rng).kron(Mat.id(2)));
    check(Mat.id(2).kron(randomUnitary(n / 2, rng)));
  }
});

test('unitary eigendecomposition and fractional powers', () => {
  const rng = new Rng(4);
  for (let it = 0; it < 100; it++) {
    const n = 1 + rng.int(6);
    const u = randomUnitary(n, rng);
    const { d, v } = eigUnitary(u);
    assert.ok(v.mul(Mat.diag(d)).mul(v.dagger()).maxDiff(u) < 1e-10);
    const root = unitaryPower(u, 1 / 3);
    assert.ok(root.mul(root).mul(root).maxDiff(u) < 1e-10);
    const [a, b] = det(u);
    assert.ok(Math.abs(Math.hypot(a, b) - 1) < 1e-12);
  }
  const m = new Mat(3, 2);
  completeColumns(m, [false, false]);
  assert.ok(m.dagger().mul(m).maxDiff(Mat.id(2)) < 1e-12);
});
