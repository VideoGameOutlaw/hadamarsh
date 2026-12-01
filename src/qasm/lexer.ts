export class QasmError extends Error {
  readonly line: number;
  readonly col: number;
  readonly hint: string | undefined;
  readonly plain: string;
  constructor(message: string, src: string, offset: number, hint?: string) {
    const before = src.slice(0, offset);
    const line = before.split('\n').length;
    const col = offset - before.lastIndexOf('\n');
    const text = (src.split('\n')[line - 1] ?? '').replace(/\t/g, ' ');
    const num = String(line);
    super(`${message}\n  line ${line}, column ${col}\n  ${num} | ${text}\n  ${' '.repeat(num.length)} | ${' '.repeat(Math.max(0, col - 1))}^${hint ? `\n  hint: ${hint}` : ''}`);
    this.name = 'QasmError';
    this.line = line;
    this.col = col;
    this.hint = hint;
    this.plain = message;
  }
}

export type TokenKind = 'id' | 'int' | 'float' | 'str' | 'bits' | 'op' | 'eof' | 'ver';
export interface Token {
  kind: TokenKind;
  text: string;
  at: number;
  value: number;
}

const OPS = ['**=', '<<=', '>>=', '->', '==', '!=', '<=', '>=', '&&', '||', '++', '**', '<<', '>>', '+=', '-=', '*=', '/=', '&=', '|=', '^=', '%=',
  '+', '-', '*', '/', '%', '=', '<', '>', '!', '~', '&', '|', '^', '(', ')', '[', ']', '{', '}', ';', ',', ':', '@'];

const ID_START = /[\p{L}_$]/u;
const ID_PART = /[\p{L}\p{N}_$]/u;

export function lex(src: string): Token[] {
  const out: Token[] = [];
  let i = 0;
  while (i < src.length) {
    const c = src[i];
    if (c === ' ' || c === '\t' || c === '\n' || c === '\r' || c === '﻿') {
      i++;
      continue;
    }
    if (src.startsWith('//', i)) {
      while (i < src.length && src[i] !== '\n') i++;
      continue;
    }
    if (src.startsWith('/*', i)) {
      const e = src.indexOf('*/', i + 2);
      if (e < 0) throw new QasmError('comment is never closed', src, i, 'add */');
      i = e + 2;
      continue;
    }
    const at = i;
    if (c === '"' || c === "'") {
      const e = src.indexOf(c, i + 1);
      if (e < 0 || src.slice(i, e).includes('\n')) throw new QasmError('string is never closed', src, i);
      const text = src.slice(i + 1, e);
      out.push({ kind: /^[01_]+$/.test(text) ? 'bits' : 'str', text, at, value: 0 });
      i = e + 1;
      continue;
    }
    if (/[0-9]/.test(c) || (c === '.' && /[0-9]/.test(src[i + 1] ?? ''))) {
      const radix = /^0([xX][0-9a-fA-F_]+|[bB][01_]+|[oO][0-7_]+)/.exec(src.slice(i, i + 80));
      const m = radix ?? /^(\d[\d_]*\.?\d*|\.\d+)([eE][+-]?\d+)?/.exec(src.slice(i, i + 400))!;
      const text = m[0];
      i += text.length;
      if (ID_START.test(src[i] ?? ' ')) throw new QasmError(`number ${text} runs into a letter`, src, i, 'separate them with a space or an operator');
      const clean = text.replace(/_/g, '');
      out.push({ kind: radix || /^\d+$/.test(clean) ? 'int' : 'float', text, at, value: Number(clean.toLowerCase()) });
      continue;
    }
    if (ID_START.test(c)) {
      while (i < src.length && ID_PART.test(src[i])) i++;
      out.push({ kind: 'id', text: src.slice(at, i), at, value: 0 });
      continue;
    }
    const op = OPS.find((o) => src.startsWith(o, i));
    if (!op) throw new QasmError(`unexpected character ${JSON.stringify(c)}`, src, i);
    out.push({ kind: 'op', text: op, at, value: 0 });
    i += op.length;
  }
  out.push({ kind: 'eof', text: 'end of file', at: src.length, value: 0 });
  return out;
}

/** Closest candidate within a small edit distance, for "did you mean" hints. */
export function suggest(word: string, pool: Iterable<string>): string | undefined {
  let best: string | undefined;
  let bd = Math.max(1, Math.floor(word.length / 3)) + 1;
  for (const p of pool) {
    const row = Array.from({ length: p.length + 1 }, (_, j) => j);
    for (let i = 1; i <= word.length; i++) {
      let prev = row[0];
      row[0] = i;
      for (let j = 1; j <= p.length; j++) {
        const t = row[j];
        row[j] = Math.min(row[j] + 1, row[j - 1] + 1, prev + (word[i - 1] === p[j - 1] ? 0 : 1));
        prev = t;
      }
    }
    if (row[p.length] < bd) {
      bd = row[p.length];
      best = p;
    }
  }
  return best;
}
