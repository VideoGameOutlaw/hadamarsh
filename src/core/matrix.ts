/** Dense complex matrices, row-major with separate real and imaginary arrays. */
export class Mat {
  readonly rows: number;
  readonly cols: number;
  readonly re: Float64Array;
  readonly im: Float64Array;
  constructor(rows: number, cols: number, re?: Float64Array, im?: Float64Array) {
    this.rows = rows;
    this.cols = cols;
    this.re = re ?? new Float64Array(rows * cols);
    this.im = im ?? new Float64Array(rows * cols);
  }
  static id(n: number): Mat {
    const m = new Mat(n, n);
    for (let i = 0; i < n; i++) m.re[i * n + i] = 1;
    return m;
  }
  /** Build from nested [re, im] pairs or plain numbers. */
  static of(rows: readonly (readonly (number | readonly [number, number])[])[]): Mat {
    const m = new Mat(rows.length, rows[0]!.length);
    rows.forEach((r, i) =>
      r.forEach((v, j) => {
        const k = i * m.cols + j;
        if (typeof v === 'number') m.re[k] = v;
        else {
          m.re[k] = v[0];
          m.im[k] = v[1];
        }
      }),
    );
    return m;
  }
  static diag(entries: readonly (readonly [number, number])[]): Mat {
    const n = entries.length;
    const m = new Mat(n, n);
    entries.forEach(([a, b], i) => m.set(i, i, a, b));
    return m;
  }
  clone(): Mat {
    return new Mat(this.rows, this.cols, this.re.slice(), this.im.slice());
  }
  set(i: number, j: number, re: number, im = 0): void {
    this.re[i * this.cols + j] = re;
    this.im[i * this.cols + j] = im;
  }
  get(i: number, j: number): [number, number] {
    const k = i * this.cols + j;
    return [this.re[k]!, this.im[k]!];
  }
  mul(b: Mat): Mat {
    if (this.cols !== b.rows) throw new Error(`matrix shapes ${this.rows}x${this.cols} and ${b.rows}x${b.cols} do not compose`);
    const n = this.rows;
    const m = this.cols;
    const p = b.cols;
    const out = new Mat(n, p);
    const { re: ar, im: ai } = this;
    const { re: br, im: bi } = b;
    const { re: or, im: oi } = out;
    for (let i = 0; i < n; i++)
      for (let k = 0; k < m; k++) {
        const x = ar[i * m + k]!;
        const y = ai[i * m + k]!;
        if (x === 0 && y === 0) continue;
        for (let j = 0; j < p; j++) {
          const u = br[k * p + j]!;
          const v = bi[k * p + j]!;
          or[i * p + j]! += x * u - y * v;
          oi[i * p + j]! += x * v + y * u;
        }
      }
    return out;
  }
  dagger(): Mat {
    const out = new Mat(this.cols, this.rows);
    for (let i = 0; i < this.rows; i++)
      for (let j = 0; j < this.cols; j++) {
        out.re[j * this.rows + i] = this.re[i * this.cols + j]!;
        out.im[j * this.rows + i] = -this.im[i * this.cols + j]!;
      }
    return out;
  }
  transpose(): Mat {
    const d = this.dagger();
    return d.conj();
  }
  conj(): Mat {
    return new Mat(this.rows, this.cols, this.re.slice(), this.im.map((v) => -v));
  }
  scale(a: number, b = 0): Mat {
    const out = new Mat(this.rows, this.cols);
    for (let k = 0; k < this.re.length; k++) {
      const x = this.re[k]!;
      const y = this.im[k]!;
      out.re[k] = a * x - b * y;
      out.im[k] = a * y + b * x;
    }
    return out;
  }
  add(b: Mat): Mat {
    const out = this.clone();
    for (let k = 0; k < out.re.length; k++) {
      out.re[k]! += b.re[k]!;
      out.im[k]! += b.im[k]!;
    }
    return out;
  }
  kron(b: Mat): Mat {
    const out = new Mat(this.rows * b.rows, this.cols * b.cols);
    for (let i = 0; i < this.rows; i++)
      for (let j = 0; j < this.cols; j++) {
        const x = this.re[i * this.cols + j]!;
        const y = this.im[i * this.cols + j]!;
        if (x === 0 && y === 0) continue;
        for (let k = 0; k < b.rows; k++)
          for (let l = 0; l < b.cols; l++) {
            const u = b.re[k * b.cols + l]!;
            const v = b.im[k * b.cols + l]!;
            out.set(i * b.rows + k, j * b.cols + l, x * u - y * v, x * v + y * u);
          }
      }
    return out;
  }
  sub(r0: number, c0: number, rows: number, cols: number): Mat {
    const out = new Mat(rows, cols);
    for (let i = 0; i < rows; i++)
      for (let j = 0; j < cols; j++) {
        const [a, b] = this.get(r0 + i, c0 + j);
        out.set(i, j, a, b);
      }
    return out;
  }
  paste(r0: number, c0: number, b: Mat): void {
    for (let i = 0; i < b.rows; i++) for (let j = 0; j < b.cols; j++) this.set(r0 + i, c0 + j, ...b.get(i, j));
  }
  trace(): [number, number] {
    let a = 0;
    let b = 0;
    for (let i = 0; i < this.rows; i++) {
      a += this.re[i * this.cols + i]!;
      b += this.im[i * this.cols + i]!;
    }
    return [a, b];
  }
  /** Largest absolute entry of this - b. */
  maxDiff(b: Mat): number {
    let m = 0;
    for (let k = 0; k < this.re.length; k++) m = Math.max(m, Math.hypot(this.re[k]! - b.re[k]!, this.im[k]! - b.im[k]!));
    return m;
  }
  /** Largest entry difference after removing the best relative global phase. */
  maxDiffPhase(b: Mat): number {
    let a = 0;
    let c = 0;
    for (let k = 0; k < this.re.length; k++) {
      a += this.re[k]! * b.re[k]! + this.im[k]! * b.im[k]!;
      c += this.im[k]! * b.re[k]! - this.re[k]! * b.im[k]!;
    }
    const h = Math.hypot(a, c);
    return h < 1e-12 ? this.maxDiff(b) : this.maxDiff(b.scale(a / h, c / h));
  }
  unitarityError(): number {
    return this.mul(this.dagger()).maxDiff(Mat.id(this.rows));
  }
}

/** Determinant by LU elimination with partial pivoting. */
export function det(m: Mat): [number, number] {
  const a = m.clone();
  const n = a.rows;
  let dr = 1;
  let di = 0;
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c; r < n; r++) if (Math.hypot(...a.get(r, c)) > Math.hypot(...a.get(p, c))) p = r;
    const [x, y] = a.get(p, c);
    const h = x * x + y * y;
    if (h === 0) return [0, 0];
    if (p !== c) {
      for (let j = 0; j < n; j++) {
        const t = a.get(p, j);
        a.set(p, j, ...a.get(c, j));
        a.set(c, j, ...t);
      }
      dr = -dr;
      di = -di;
    }
    [dr, di] = [dr * x - di * y, dr * y + di * x];
    for (let r = c + 1; r < n; r++) {
      const [u, v] = a.get(r, c);
      const fr = (u * x + v * y) / h;
      const fi = (v * x - u * y) / h;
      for (let j = c; j < n; j++) {
        const [s, t] = a.get(c, j);
        const [g, w] = a.get(r, j);
        a.set(r, j, g - (fr * s - fi * t), w - (fr * t + fi * s));
      }
    }
  }
  return [dr, di];
}
