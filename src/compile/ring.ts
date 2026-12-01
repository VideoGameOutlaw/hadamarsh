/** Exact arithmetic in Z[sqrt2] and Z[omega], omega = e^{i pi/4}, over BigInt. */
export type Z2 = readonly [bigint, bigint]; // a + b sqrt2
export type Zw = readonly [bigint, bigint, bigint, bigint]; // a + b w + c w^2 + d w^3

export const z2 = {
  add: (x: Z2, y: Z2): Z2 => [x[0] + y[0], x[1] + y[1]],
  sub: (x: Z2, y: Z2): Z2 => [x[0] - y[0], x[1] - y[1]],
  mul: (x: Z2, y: Z2): Z2 => [x[0] * y[0] + 2n * x[1] * y[1], x[0] * y[1] + x[1] * y[0]],
  conj: (x: Z2): Z2 => [x[0], -x[1]],
  norm: (x: Z2): bigint => x[0] * x[0] - 2n * x[1] * x[1],
  isZero: (x: Z2): boolean => x[0] === 0n && x[1] === 0n,
  /** Exact quotient or null. */
  div: (x: Z2, y: Z2): Z2 | null => {
    const n = z2.norm(y);
    const t = z2.mul(x, z2.conj(y));
    return t[0] % n === 0n && t[1] % n === 0n ? [t[0] / n, t[1] / n] : null;
  },
  gcd: (x: Z2, y: Z2): Z2 => {
    let a = x;
    let b = y;
    while (!z2.isZero(b)) {
      const n = z2.norm(b);
      const t = z2.mul(a, z2.conj(b));
      const q: Z2 = [roundDiv(t[0], n), roundDiv(t[1], n)];
      [a, b] = [b, z2.sub(a, z2.mul(q, b))];
    }
    return a;
  },
  /** Sign of a + b sqrt2. */
  sign: (x: Z2): number => {
    const [a, b] = x;
    if (a >= 0n && b >= 0n) return a === 0n && b === 0n ? 0 : 1;
    if (a <= 0n && b <= 0n) return -1;
    const d = a * a - 2n * b * b;
    return a > 0n ? (d > 0n ? 1 : -1) : d > 0n ? -1 : 1;
  },
  toZw: (x: Z2): Zw => [x[0], x[1], 0n, -x[1]],
};

export const zw = {
  add: (x: Zw, y: Zw): Zw => [x[0] + y[0], x[1] + y[1], x[2] + y[2], x[3] + y[3]],
  sub: (x: Zw, y: Zw): Zw => [x[0] - y[0], x[1] - y[1], x[2] - y[2], x[3] - y[3]],
  neg: (x: Zw): Zw => [-x[0], -x[1], -x[2], -x[3]],
  mul: (x: Zw, y: Zw): Zw => [
    x[0] * y[0] - x[1] * y[3] - x[2] * y[2] - x[3] * y[1],
    x[0] * y[1] + x[1] * y[0] - x[2] * y[3] - x[3] * y[2],
    x[0] * y[2] + x[1] * y[1] + x[2] * y[0] - x[3] * y[3],
    x[0] * y[3] + x[1] * y[2] + x[2] * y[1] + x[3] * y[0],
  ],
  /** Complex conjugate. */
  dag: (x: Zw): Zw => [x[0], -x[3], -x[2], -x[1]],
  isZero: (x: Zw): boolean => x.every((v) => v === 0n),
  /** x x^dagger, which lies in Z[sqrt2]. */
  abs2: (x: Zw): Z2 => {
    const t = zw.mul(x, zw.dag(x));
    return [t[0], t[1]];
  },
  timesOmega: (x: Zw, k = 1): Zw => {
    let r = x;
    for (let i = 0; i < ((k % 8) + 8) % 8; i++) r = [-r[3], r[0], r[1], r[2]];
    return r;
  },
  /** Divide by sqrt2 if possible. */
  halve: (x: Zw): Zw | null => {
    // x / sqrt2 = x sqrt2 / 2, and sqrt2 = w - w^3
    const t = zw.mul(x, [0n, 1n, 0n, -1n]);
    return t.every((v) => v % 2n === 0n) ? [t[0] / 2n, t[1] / 2n, t[2] / 2n, t[3] / 2n] : null;
  },
  gcd: (x: Zw, y: Zw): Zw => {
    let a = x;
    let b = y;
    while (!zw.isZero(b)) {
      const bb = zw.abs2(b);
      const n = z2.norm(bb);
      const t = zw.mul(zw.mul(a, zw.dag(b)), z2.toZw(z2.conj(bb)));
      const q: Zw = [roundDiv(t[0], n), roundDiv(t[1], n), roundDiv(t[2], n), roundDiv(t[3], n)];
      [a, b] = [b, zw.sub(a, zw.mul(q, b))];
    }
    return a;
  },
  toComplex: (x: Zw): [number, number] => {
    const [a, b, c, d] = x.map(Number);
    return [a + (b - d) * Math.SQRT1_2, c + (b + d) * Math.SQRT1_2];
  },
};

export function roundDiv(a: bigint, b: bigint): bigint {
  if (b < 0n) return roundDiv(-a, -b);
  const t = 2n * a + b;
  const d = 2n * b;
  const q = t / d;
  return t % d < 0n ? q - 1n : q;
}

export function modPow(b: bigint, e: bigint, m: bigint): bigint {
  let r = 1n;
  let x = ((b % m) + m) % m;
  for (let k = e; k > 0n; k >>= 1n) {
    if (k & 1n) r = (r * x) % m;
    x = (x * x) % m;
  }
  return r;
}

/** Miller-Rabin with the first 24 primes as bases: proven for n < 3.3e24, probable beyond. */
export function isPrime(n: bigint): boolean {
  const ps = [2n, 3n, 5n, 7n, 11n, 13n, 17n, 19n, 23n, 29n, 31n, 37n, 41n, 43n, 47n, 53n, 59n, 61n, 67n, 71n, 73n, 79n, 83n, 89n];
  if (n < 2n) return false;
  for (const p of ps) if (n % p === 0n) return n === p;
  let d = n - 1n;
  let s = 0;
  while (!(d & 1n)) {
    d >>= 1n;
    s++;
  }
  outer: for (const a of ps) {
    let x = modPow(a, d, n);
    if (x === 1n || x === n - 1n) continue;
    for (let i = 1; i < s; i++) {
      x = (x * x) % n;
      if (x === n - 1n) continue outer;
    }
    return false;
  }
  return true;
}

/** Square root of a modulo prime p (Tonelli-Shanks), or null. */
export function sqrtMod(a: bigint, p: bigint): bigint | null {
  const v = ((a % p) + p) % p;
  if (v === 0n) return 0n;
  if (p === 2n) return v;
  if (modPow(v, (p - 1n) / 2n, p) !== 1n) return null;
  let q = p - 1n;
  let s = 0;
  while (!(q & 1n)) {
    q >>= 1n;
    s++;
  }
  let z = 2n;
  while (modPow(z, (p - 1n) / 2n, p) !== p - 1n) z++;
  let m = s;
  let c = modPow(z, q, p);
  let t = modPow(v, q, p);
  let r = modPow(v, (q + 1n) / 2n, p);
  while (t !== 1n) {
    let i = 0;
    for (let x = t; x !== 1n; x = (x * x) % p) i++;
    const b = modPow(c, 1n << BigInt(m - i - 1), p);
    m = i;
    c = (b * b) % p;
    t = (t * c) % p;
    r = (r * b) % p;
  }
  return r;
}

/** Solve t^dagger t = xi for t in Z[omega]. Returns null when there is no solution or xi is too hard to factor. */
export function solveNorm(xi0: Z2): Zw | null {
  if (z2.isZero(xi0)) return [0n, 0n, 0n, 0n];
  if (z2.sign(xi0) < 0 || z2.sign(z2.conj(xi0)) < 0) return null;
  let xi = xi0;
  let t: Zw = [1n, 0n, 0n, 0n];
  let n = z2.norm(xi);
  const strip = (pi: Z2, root: Zw | null): boolean => {
    let k = 0;
    for (let q = z2.div(xi, pi); q; q = z2.div(xi, pi)) {
      xi = q;
      k++;
    }
    for (let i = 0; i < k >> 1; i++) t = zw.mul(t, z2.toZw(pi));
    if (k & 1) {
      if (!root) return false;
      t = zw.mul(t, root);
    }
    return true;
  };
  const prime = (p: bigint): boolean => {
    const r = p % 8n;
    if (p === 2n) {
      for (let q = z2.div(xi, [0n, 1n]); q; q = z2.div(xi, [0n, 1n])) {
        xi = q;
        t = zw.mul(t, [1n, 1n, 0n, 0n]);
      }
      return true;
    }
    if (r === 1n || r === 7n) {
      const x = sqrtMod(2n, p)!;
      const pi = z2.gcd([p, 0n], [x, 1n]);
      for (const f of [pi, z2.conj(pi)]) {
        const root = r === 1n ? zw.gcd(z2.toZw(f), [sqrtMod(-1n, p)!, 0n, 1n, 0n]) : null;
        if (!strip(f, root)) return false;
      }
      return true;
    }
    const root: Zw = r === 5n ? zw.gcd([p, 0n, 0n, 0n], [sqrtMod(-1n, p)!, 0n, 1n, 0n]) : zw.gcd([p, 0n, 0n, 0n], [sqrtMod(-2n, p)!, 1n, 0n, 1n]);
    return strip([p, 0n], root);
  };
  for (let p = 2n; p < 2000n && p * p <= n; p += p === 2n ? 1n : 2n) {
    if (n % p) continue;
    while (n % p === 0n) n /= p;
    if (!prime(p)) return null;
  }
  if (n > 1n) {
    if (!isPrime(n)) return null;
    if (!prime(n)) return null;
  }
  // What is left is a totally positive unit, an even power of 1 + sqrt2.
  const unit = z2.div(xi0, zw.abs2(t));
  if (!unit) return null;
  let v: Z2 = unit;
  for (let guard = 0; guard < 4000 && !(v[0] === 1n && v[1] === 0n); guard++) {
    if (v[1] > 0n) {
      v = z2.mul(v, [3n, -2n]);
      t = zw.mul(t, z2.toZw([1n, 1n]));
    } else {
      v = z2.mul(v, [3n, 2n]);
      t = zw.mul(t, z2.toZw([-1n, 1n]));
    }
  }
  const check = zw.abs2(t);
  return check[0] === xi0[0] && check[1] === xi0[1] ? t : null;
}
