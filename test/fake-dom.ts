/** Enough of a DOM to execute the studio modules in Node. It parses index.html for elements with ids and
 *  records listeners, so start-up order, missing ids and event handlers are exercised without a browser. */
import { readFileSync } from 'node:fs';

type Handler = (e: Record<string, unknown>) => void;
export class FakeElement {
  tag: string;
  attrs = new Map<string, string>();
  children: FakeElement[] = [];
  style: Record<string, string> = {};
  dataset: Record<string, string> = {};
  textContent = '';
  value = '';
  hidden = false;
  disabled = false;
  tabIndex = 0;
  className = '';
  max = '';
  clientWidth = 340;
  private html = '';
  private handlers = new Map<string, Handler[]>();
  constructor(tag: string) { this.tag = tag; }
  get innerHTML(): string { return this.html; }
  set innerHTML(v: string) {
    if (/undefined|NaN/.test(v)) throw new Error(`bad markup: ${v.slice(0, 200)}`);
    this.html = v;
    this.children = [];
  }
  setAttribute(k: string, v: string): void {
    this.attrs.set(k, v);
    if (k.startsWith('data-')) this.dataset[k.slice(5)] = v;
    if (k === 'value') this.value = v;
    if (k === 'id') FakeElement.ids.set(v, this);
  }
  getAttribute(k: string): string | null { return this.attrs.get(k) ?? null; }
  append(...xs: (FakeElement | string)[]): void {
    for (const x of xs) if (x instanceof FakeElement) this.children.push(x);
  }
  replaceChildren(...xs: FakeElement[]): void { this.children = xs; }
  contains(): boolean { return false; }
  focus(): void {}
  addEventListener(t: string, f: Handler): void { this.handlers.set(t, [...(this.handlers.get(t) ?? []), f]); }
  fire(t: string, e: Record<string, unknown> = {}): void {
    const hs = this.handlers.get(t);
    if (!hs) throw new Error(`no ${t} handler on ${this.tag} ${this.attrs.get('id') ?? ''}`);
    for (const h of hs) h({ preventDefault() {}, ...e });
  }
  all(): FakeElement[] { return [this, ...this.children.flatMap((c) => c.all())]; }
  static ids = new Map<string, FakeElement>();
}
export function install(htmlPath: URL): void {
  const html = readFileSync(htmlPath, 'utf8');
  for (const m of html.matchAll(/<(\w+)([^>]*\bid="([^"]+)"[^>]*)>/g)) {
    const e = new FakeElement(m[1]);
    for (const a of m[2].matchAll(/([\w-]+)(?:="([^"]*)")?/g)) e.setAttribute(a[1], a[2] ?? '');
    if (m[1] === 'select') {
      const body = html.slice(m.index, html.indexOf('</select>', m.index));
      const opt = /<option[^>]*selected[^>]*>([^<]*)/.exec(body) ?? /<option(?: value="([^"]*)")?>/.exec(body);
      if (opt) e.value = opt[1] ?? '';
    }
    e.hidden = /\bhidden\b/.test(m[2]);
  }
  const g = globalThis as unknown as Record<string, unknown>;
  g['document'] = {
    getElementById: (id: string) => FakeElement.ids.get(id) ?? null,
    createElement: (t: string) => new FakeElement(t),
    querySelectorAll: (s: string) => [...FakeElement.ids.values()].flatMap((e) => e.all()).filter((e) => s === '.chip' && e.attrs.get('class') === 'chip'),
    activeElement: null,
    documentElement: new FakeElement('html'),
  };
  g['location'] = { hash: '' };
  g['history'] = { replaceState() {} };
  g['ResizeObserver'] = class { observe(): void {} };
}
