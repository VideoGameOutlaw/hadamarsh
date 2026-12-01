import { Bench } from './bench.ts';
import { Flats } from './flats.ts';
import { Marsh } from './marsh.ts';
import { $, say } from './dom.ts';

const tabs = ['bench', 'marsh', 'flats', 'notes'] as const;
type Tab = (typeof tabs)[number];
const marsh = new Marsh((q) => {
  bench.load(q);
  open('bench');
});
const bench: Bench = new Bench((c) => marsh.set(c));
new Flats();

function open(t: Tab): void {
  for (const k of tabs) {
    const on = k === t;
    const b = $(`tab-${k}`);
    b.setAttribute('aria-selected', String(on));
    b.tabIndex = on ? 0 : -1;
    $(`panel-${k}`).hidden = !on;
  }
  if (t === 'marsh') marsh.show();
  say('');
  history.replaceState(null, '', `#${t}`);
}
tabs.forEach((t, i) => {
  const b = $(`tab-${t}`);
  b.addEventListener('click', () => open(t));
  b.addEventListener('keydown', (e) => {
    const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
    if (!d) return;
    e.preventDefault();
    const n = tabs[(i + d + tabs.length) % tabs.length];
    open(n);
    $(`tab-${n}`).focus();
  });
});
const start = location.hash.slice(1) as Tab;
open(tabs.includes(start) ? start : 'bench');
document.documentElement.dataset['ready'] = 'yes';
