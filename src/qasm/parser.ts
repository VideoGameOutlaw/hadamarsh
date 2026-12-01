import { lex, QasmError, type Token } from './lexer.ts';

export type Expr =
  | { t: 'num'; v: number; at: number; int: boolean }
  | { t: 'bits'; v: string; at: number }
  | { t: 'name'; name: string; at: number }
  | { t: 'index'; base: Expr; items: IndexItem[]; at: number }
  | { t: 'un'; op: '!' | '~' | '-'; a: Expr; at: number }
  | { t: 'bin'; op: string; a: Expr; b: Expr; at: number }
  | { t: 'call'; name: string; args: Expr[]; at: number }
  | { t: 'cast'; type: TypeRef; a: Expr; at: number }
  | { t: 'measure'; q: Expr; at: number };
export type IndexItem = { t: 'one'; e: Expr } | { t: 'range'; a: Expr | null; step: Expr | null; b: Expr | null };

export interface TypeRef {
  name: 'bit' | 'int' | 'uint' | 'float' | 'angle' | 'bool' | 'qubit';
  size: Expr | null;
  at: number;
}
export interface Modifier {
  kind: 'ctrl' | 'negctrl' | 'inv' | 'pow';
  arg: Expr | null;
  at: number;
}
export interface Param { name: string; type: TypeRef; at: number }

export type Stmt =
  | { t: 'include'; file: string; at: number }
  | { t: 'decl'; type: TypeRef; name: string; init: Expr | null; constant: boolean; at: number }
  | { t: 'let'; name: string; parts: Expr[]; at: number }
  | { t: 'gatedef'; name: string; params: string[]; qubits: string[]; body: Stmt[]; at: number }
  | { t: 'opaque'; name: string; at: number }
  | { t: 'def'; name: string; params: Param[]; ret: TypeRef | null; body: Stmt[]; at: number }
  | { t: 'gate'; name: string; mods: Modifier[]; params: Expr[]; args: Expr[]; at: number }
  | { t: 'measure'; q: Expr; target: Expr | null; at: number }
  | { t: 'reset'; q: Expr; at: number }
  | { t: 'barrier'; args: Expr[]; at: number }
  | { t: 'if'; cond: Expr; then: Stmt[]; else: Stmt[]; at: number }
  | { t: 'while'; cond: Expr; body: Stmt[]; at: number }
  | { t: 'for'; type: TypeRef; name: string; range: IndexItem | null; set: Expr[] | null; body: Stmt[]; at: number }
  | { t: 'assign'; target: Expr; op: string; value: Expr; at: number }
  | { t: 'expr'; e: Expr; at: number }
  | { t: 'return'; e: Expr | null; at: number };

export interface Program {
  version: 2 | 3;
  stmts: Stmt[];
  src: string;
}

const TYPES = new Set(['bit', 'int', 'uint', 'float', 'angle', 'bool', 'qubit']);
const UNSUPPORTED = new Set(['input', 'output', 'duration', 'stretch', 'box', 'delay', 'defcal', 'defcalgrammar', 'cal', 'extern', 'array', 'complex', 'break', 'continue', 'end', 'switch', 'pragma', 'durationof', 'mutable', 'readonly']);
const KEYWORDS = new Set([...TYPES, ...UNSUPPORTED, 'gate', 'def', 'if', 'else', 'for', 'while', 'in', 'measure', 'reset', 'barrier', 'let', 'const', 'return', 'ctrl', 'negctrl', 'inv', 'pow', 'include', 'opaque', 'OPENQASM', 'qreg', 'creg']);
const MAX_DEPTH = 200;

const PREC: Record<string, number> = {
  '||': 1, '&&': 2, '|': 3, '^': 4, '&': 5, '==': 6, '!=': 6, '<': 7, '>': 7, '<=': 7, '>=': 7, '<<': 8, '>>': 8, '+': 9, '-': 9, '*': 10, '/': 10, '%': 10, '**': 12,
};

export class Parser {
  private readonly src: string;
  private readonly toks: Token[];
  private p = 0;
  private depth = 0;
  private version: 2 | 3 = 3;
  constructor(src: string) {
    this.src = src;
    this.toks = lex(src);
  }
  private get cur(): Token { return this.toks[this.p]; }
  private peek(k = 1): Token { return this.toks[Math.min(this.p + k, this.toks.length - 1)]; }
  fail(msg: string, at = this.cur.at, hint?: string): never { throw new QasmError(msg, this.src, at, hint); }
  private is(text: string): boolean { return (this.cur.kind === 'op' || this.cur.kind === 'id') && this.cur.text === text; }
  private accept(text: string): boolean {
    if (!this.is(text)) return false;
    this.p++;
    return true;
  }
  private expect(text: string, where: string): Token {
    if (!this.is(text)) {
      const prev = this.toks[Math.max(0, this.p - 1)];
      const at = text === ';' ? prev.at + Math.max(1, prev.text.length) : this.cur.at;
      this.fail(`expected ${text} ${where}, found ${this.cur.text}`, Math.min(at, this.src.length), text === ';' ? 'statements end with a semicolon' : undefined);
    }
    return this.toks[this.p++];
  }
  private ident(what: string): Token {
    const t = this.cur;
    if (t.kind !== 'id') this.fail(`expected ${what}, found ${t.text}`);
    if (KEYWORDS.has(t.text)) this.fail(`${t.text} is a keyword and cannot be used as ${what}`);
    this.p++;
    return t;
  }
  private guard<T>(f: () => T): T {
    if (++this.depth > MAX_DEPTH) this.fail(`nesting is deeper than ${MAX_DEPTH} levels`);
    try {
      return f();
    } finally {
      this.depth--;
    }
  }
  program(): Program {
    if (this.is('OPENQASM')) {
      this.p++;
      const v = this.cur;
      if (v.kind !== 'int' && v.kind !== 'float') this.fail('expected a version number after OPENQASM');
      if (Math.floor(v.value) !== 2 && Math.floor(v.value) !== 3) this.fail(`OpenQASM ${v.text} is not supported`, v.at, 'use OPENQASM 2.0 or 3.0');
      this.version = Math.floor(v.value) as 2 | 3;
      this.p++;
      this.expect(';', 'after the version');
    }
    const stmts: Stmt[] = [];
    while (this.cur.kind !== 'eof') stmts.push(this.stmt());
    return { version: this.version, stmts, src: this.src };
  }
  private block(): Stmt[] {
    return this.guard(() => {
      if (!this.is('{')) return [this.stmt()];
      const open = this.expect('{', 'to open a block');
      const out: Stmt[] = [];
      while (!this.is('}')) {
        if (this.cur.kind === 'eof') this.fail('block is never closed', open.at, 'add }');
        out.push(this.stmt());
      }
      this.p++;
      return out;
    });
  }
  private type(): TypeRef {
    const t = this.cur;
    if (!TYPES.has(t.text)) this.fail(`expected a type, found ${t.text}`);
    this.p++;
    let size: Expr | null = null;
    if (this.accept('[')) {
      size = this.expr();
      this.expect(']', 'after the type width');
    }
    return { name: t.text as TypeRef['name'], size, at: t.at };
  }
  private stmt(): Stmt {
    return this.guard(() => this.stmtInner());
  }
  private stmtInner(): Stmt {
    const t = this.cur;
    if (t.kind === 'op' && t.text === ';') this.fail('empty statement');
    if (t.kind === 'id') {
      if (t.text === 'pragma' || UNSUPPORTED.has(t.text)) this.fail(`${t.text} is not part of the supported OpenQASM subset`, t.at);
      switch (t.text) {
        case 'include': {
          this.p++;
          const f = this.cur;
          if (f.kind !== 'str') this.fail('expected a file name in quotes');
          this.p++;
          this.expect(';', 'after include');
          return { t: 'include', file: f.text, at: t.at };
        }
        case 'qreg': case 'creg': {
          this.p++;
          const n = this.ident('a register name');
          let size: Expr | null = null;
          if (this.accept('[')) {
            size = this.expr();
            this.expect(']', 'after the register size');
          }
          this.expect(';', 'after the register');
          return { t: 'decl', type: { name: t.text === 'qreg' ? 'qubit' : 'bit', size, at: t.at }, name: n.text, init: null, constant: false, at: n.at };
        }
        case 'const': {
          this.p++;
          return this.decl(true);
        }
        case 'let': {
          this.p++;
          const n = this.ident('an alias name');
          this.expect('=', 'in the alias');
          const parts = [this.expr()];
          while (this.accept('++')) parts.push(this.expr());
          this.expect(';', 'after the alias');
          return { t: 'let', name: n.text, parts, at: n.at };
        }
        case 'gate': return this.gateDef();
        case 'opaque': {
          this.p++;
          const n = this.ident('a gate name');
          while (!this.is(';') && this.cur.kind !== 'eof') this.p++;
          this.expect(';', 'after opaque');
          return { t: 'opaque', name: n.text, at: n.at };
        }
        case 'def': return this.defDef();
        case 'measure': {
          this.p++;
          const q = this.expr();
          let target: Expr | null = null;
          if (this.accept('->')) target = this.expr();
          this.expect(';', 'after measure');
          return { t: 'measure', q, target, at: t.at };
        }
        case 'reset': {
          this.p++;
          const q = this.expr();
          this.expect(';', 'after reset');
          return { t: 'reset', q, at: t.at };
        }
        case 'barrier': {
          this.p++;
          const args: Expr[] = [];
          if (!this.is(';')) do args.push(this.expr()); while (this.accept(','));
          this.expect(';', 'after barrier');
          return { t: 'barrier', args, at: t.at };
        }
        case 'if': {
          this.p++;
          this.expect('(', 'after if');
          const cond = this.expr();
          this.expect(')', 'after the condition');
          const then = this.block();
          const els = this.accept('else') ? this.block() : [];
          return { t: 'if', cond, then, else: els, at: t.at };
        }
        case 'else': this.fail('else without a matching if');
        // falls through
        case 'while': {
          this.p++;
          this.expect('(', 'after while');
          const cond = this.expr();
          this.expect(')', 'after the condition');
          return { t: 'while', cond, body: this.block(), at: t.at };
        }
        case 'for': {
          this.p++;
          const type = this.type();
          const n = this.ident('a loop variable');
          this.expect('in', 'in the for loop');
          let range: IndexItem | null = null;
          let set: Expr[] | null = null;
          if (this.accept('[')) {
            range = this.rangeItem();
            if (range.t === 'one') this.fail('a for range needs at least start:stop', t.at, 'write [0:n-1]; the end is inclusive');
            this.expect(']', 'after the range');
          } else if (this.accept('{')) {
            set = [];
            if (!this.is('}')) do set.push(this.expr()); while (this.accept(','));
            this.expect('}', 'after the set');
          } else this.fail('expected [start:stop] or {a, b, c} after in');
          return { t: 'for', type, name: n.text, range, set, body: this.block(), at: t.at };
        }
        case 'return': {
          this.p++;
          const e = this.is(';') ? null : this.expr();
          this.expect(';', 'after return');
          return { t: 'return', e, at: t.at };
        }
        case 'ctrl': case 'negctrl': case 'inv': case 'pow': return this.gateCall();
        default: break;
      }
      if (TYPES.has(t.text)) {
        // A type followed by ( is a cast; anything else starts a declaration.
        return this.decl(false);
      }
      return this.assignOrGate();
    }
    return this.fail(`expected a statement, found ${t.text}`);
  }
  private decl(constant: boolean): Stmt {
    const type = this.type();
    const n = this.ident('a variable name');
    let init: Expr | null = null;
    if (this.accept('=')) init = this.expr();
    this.expect(';', 'after the declaration');
    if (constant && !init) this.fail(`const ${n.text} needs a value`, n.at);
    if (type.name === 'qubit' && (init || constant)) this.fail('qubits cannot be initialised with a value', n.at, 'use reset');
    return { t: 'decl', type, name: n.text, init, constant, at: n.at };
  }
  private gateDef(): Stmt {
    this.p++;
    const n = this.ident('a gate name');
    const params: string[] = [];
    if (this.accept('(')) {
      if (!this.is(')')) do params.push(this.ident('a parameter name').text); while (this.accept(','));
      this.expect(')', 'after the parameters');
    }
    const qubits: string[] = [];
    if (!this.is('{')) do qubits.push(this.ident('a qubit name').text); while (this.accept(','));
    if (!this.is('{')) this.fail(`expected { to start the body of gate ${n.text}`);
    const names = [...params, ...qubits];
    const dup = names.find((x, i) => names.indexOf(x) !== i);
    if (dup) this.fail(`gate ${n.text} names ${dup} twice`, n.at);
    return { t: 'gatedef', name: n.text, params, qubits, body: this.block(), at: n.at };
  }
  private defDef(): Stmt {
    this.p++;
    const n = this.ident('a subroutine name');
    this.expect('(', 'after the subroutine name');
    const params: Param[] = [];
    if (!this.is(')'))
      do {
        const type = this.type();
        const p = this.ident('a parameter name');
        params.push({ name: p.text, type, at: p.at });
      } while (this.accept(','));
    this.expect(')', 'after the parameters');
    const ret = this.accept('->') ? this.type() : null;
    if (!this.is('{')) this.fail(`expected { to start the body of ${n.text}`);
    return { t: 'def', name: n.text, params, ret, body: this.block(), at: n.at };
  }
  private gateCall(): Stmt {
    const at = this.cur.at;
    const mods: Modifier[] = [];
    while (['ctrl', 'negctrl', 'inv', 'pow'].includes(this.cur.text) && this.cur.kind === 'id') {
      const m = this.cur;
      this.p++;
      let arg: Expr | null = null;
      if (this.accept('(')) {
        arg = this.expr();
        this.expect(')', 'after the modifier argument');
      }
      if (m.text === 'pow' && !arg) this.fail('pow needs an exponent', m.at, 'write pow(2) @');
      if (m.text === 'inv' && arg) this.fail('inv takes no argument', m.at);
      this.expect('@', `after the ${m.text} modifier`);
      mods.push({ kind: m.text as Modifier['kind'], arg, at: m.at });
    }
    const n = this.ident('a gate name');
    const params: Expr[] = [];
    if (this.accept('(')) {
      if (!this.is(')')) do params.push(this.expr()); while (this.accept(','));
      this.expect(')', 'after the gate parameters');
    }
    const args: Expr[] = [];
    if (!this.is(';')) do args.push(this.expr()); while (this.accept(','));
    this.expect(';', `after ${n.text}`);
    return { t: 'gate', name: n.text, mods, params, args, at };
  }
  private assignOrGate(): Stmt {
    // Look ahead: name, then optional [..] or (..) groups, then decide.
    const at = this.cur.at;
    const save = this.p;
    if (this.peek().kind === 'op' && (this.peek().text === '[' || /^(=|\+=|-=|\*=|\/=|&=|\|=|\^=|%=|<<=|>>=|\*\*=)$/.test(this.peek().text))) {
      const target = this.postfix();
      const op = this.cur.text;
      if (this.cur.kind !== 'op' || !/=$/.test(op) || op === '==' || op === '!=' || op === '<=' || op === '>=') this.fail(`expected = after the assignment target, found ${this.cur.text}`);
      this.p++;
      const value = this.expr();
      this.expect(';', 'after the assignment');
      return { t: 'assign', target, op, value, at };
    }
    // name(args); is a subroutine call; name(args) q; or name q; is a gate.
    if (this.peek().text === '(' && this.peek().kind === 'op') {
      let k = this.p + 1;
      let d = 0;
      for (; k < this.toks.length; k++) {
        if (this.toks[k].kind !== 'op') continue;
        if (this.toks[k].text === '(') d++;
        if (this.toks[k].text === ')' && --d === 0) break;
      }
      if (this.toks[k + 1]?.text === ';' && this.cur.text !== 'gphase') {
        const e = this.expr();
        this.expect(';', 'after the call');
        return { t: 'expr', e, at };
      }
    }
    this.p = save;
    return this.gateCall();
  }
  private rangeItem(): IndexItem {
    let a: Expr | null = null;
    if (!this.is(':')) a = this.expr();
    if (!this.accept(':')) return { t: 'one', e: a! };
    let b: Expr | null = this.is(']') || this.is(',') ? null : this.expr();
    let step: Expr | null = null;
    if (this.accept(':')) {
      step = b;
      b = this.is(']') || this.is(',') ? null : this.expr();
    }
    return { t: 'range', a, step, b };
  }
  private expr(min = 1): Expr {
    return this.guard(() => {
      let a = this.unary();
      for (;;) {
        const t = this.cur;
        if (t.kind !== 'op') break;
        let op = t.text;
        if (this.version === 2 && op === '^') op = '**';
        const prec = PREC[op];
        if (prec === undefined || prec < min) break;
        this.p++;
        const b = this.expr(op === '**' ? prec : prec + 1);
        a = { t: 'bin', op, a, b, at: t.at };
      }
      return a;
    });
  }
  private unary(): Expr {
    return this.guard((): Expr => {
      const t = this.cur;
      if (t.kind === 'op' && (t.text === '-' || t.text === '!' || t.text === '~' || t.text === '+')) {
        this.p++;
        // Power binds tighter than a leading minus.
        let a = this.unary();
        if (this.is('**') || (this.version === 2 && this.is('^'))) {
          const op = this.cur;
          this.p++;
          a = { t: 'bin', op: '**', a, b: this.expr(12), at: op.at };
        }
        return t.text === '+' ? a : { t: 'un', op: t.text as '-' | '!' | '~', a, at: t.at };
      }
      if (t.kind === 'id' && t.text === 'measure') {
        this.p++;
        return { t: 'measure', q: this.postfix(), at: t.at };
      }
      return this.postfix();
    });
  }
  private postfix(): Expr {
    let e = this.primary();
    while (this.is('[')) {
      const at = this.cur.at;
      this.p++;
      const items: IndexItem[] = [];
      if (this.accept('{')) {
        if (!this.is('}')) do items.push({ t: 'one', e: this.expr() }); while (this.accept(','));
        this.expect('}', 'after the index set');
      } else do items.push(this.rangeItem()); while (this.accept(','));
      this.expect(']', 'after the index');
      e = { t: 'index', base: e, items, at };
    }
    return e;
  }
  private primary(): Expr {
    const t = this.cur;
    if (t.kind === 'int' || t.kind === 'float') {
      this.p++;
      return { t: 'num', v: t.value, at: t.at, int: t.kind === 'int' };
    }
    if (t.kind === 'bits') {
      this.p++;
      return { t: 'bits', v: t.text.replace(/_/g, ''), at: t.at };
    }
    if (t.kind === 'op' && t.text === '(') {
      this.p++;
      const e = this.expr();
      this.expect(')', 'to close the parenthesis');
      return e;
    }
    if (t.kind === 'id') {
      if (t.text === 'true' || t.text === 'false') {
        this.p++;
        return { t: 'num', v: t.text === 'true' ? 1 : 0, at: t.at, int: true };
      }
      if (TYPES.has(t.text) && t.text !== 'qubit') {
        const type = this.type();
        this.expect('(', 'after the cast type');
        const a = this.expr();
        this.expect(')', 'after the cast');
        return { t: 'cast', type, a, at: t.at };
      }
      if (t.text === 'pow' && this.peek().text === '(') this.p++;
      else if (KEYWORDS.has(t.text)) this.fail(`unexpected keyword ${t.text} in an expression`);
      else this.p++;
      if (this.accept('(')) {
        const args: Expr[] = [];
        if (!this.is(')')) do args.push(this.expr()); while (this.accept(','));
        this.expect(')', `after the arguments of ${t.text}`);
        return { t: 'call', name: t.text, args, at: t.at };
      }
      return { t: 'name', name: t.text, at: t.at };
    }
    return this.fail(`expected an expression, found ${t.text}`);
  }
}

export const parseProgram = (src: string): Program => new Parser(src).program();
