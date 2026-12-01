// Browser checks for CI: npm install --no-save playwright@1.65.0 and a Chromium must be available.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { after, before, test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const PORT = 8199;
const URL_ = `http://localhost:${PORT}/`;
let server;
let browser;
before(async () => {
  server = spawn(process.execPath, [fileURLToPath(new URL('../../tools/serve.mjs', import.meta.url))], { env: { ...process.env, PORT: String(PORT) }, stdio: ['ignore', 'pipe', 'inherit'] });
  await new Promise((ok) => server.stdout.once('data', ok));
  browser = await chromium.launch();
});
after(async () => {
  await browser?.close();
  server?.kill();
});

async function open(width, height = 900, hash = '') {
  const page = await browser.newPage({ viewport: { width, height } });
  const problems = [];
  page.on('pageerror', (e) => problems.push(e.message));
  page.on('console', (m) => m.type() === 'error' && problems.push(m.text()));
  await page.goto(URL_ + hash);
  await page.waitForSelector('html[data-ready=yes]');
  return { page, problems };
}

for (const width of [375, 768, 1024, 1440])
  test(`no sideways overflow at ${width}px on any tab`, async () => {
    const { page, problems } = await open(width);
    for (const t of ['bench', 'marsh', 'flats', 'notes']) {
      await page.click(`#tab-${t}`);
      const over = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      assert.ok(over <= 0, `${t} overflows by ${over}px`);
      // No word may be split between lines: every word's client rects must share one line.
      const split = await page.evaluate(() => {
        const bad = [];
        const walk = document.createTreeWalker(document.querySelector('main'), NodeFilter.SHOW_TEXT);
        for (let n = walk.nextNode(); n; n = walk.nextNode()) {
          if (!n.parentElement.checkVisibility() || n.parentElement.closest('textarea, pre, svg')) continue;
          for (const m of n.data.matchAll(/[A-Za-z]{3,}/g)) {
            const r = document.createRange();
            r.setStart(n, m.index);
            r.setEnd(n, m.index + m[0].length);
            if (new Set([...r.getClientRects()].map((x) => Math.round(x.top))).size > 1) bad.push(m[0]);
          }
        }
        return bad;
      });
      assert.deepEqual(split, []);
    }
    assert.deepEqual(problems, []);
    await page.close();
  });

test('placing, dragging and typing keep text and picture together', async () => {
  const { page, problems } = await open(1200);
  await page.click('#clear');
  await page.click('[data-chip=h]');
  await page.locator('#board [role=gridcell]').first().click();
  await page.click('[data-chip=cx]');
  await page.getByRole('gridcell', { name: 'qubit 0, column 2: empty' }).click();
  await page.getByRole('gridcell', { name: 'qubit 1, column 2: empty' }).click();
  assert.match(await page.inputValue('#source'), /h q\[0\];\ncx q\[0\], q\[1\];/);
  await page.dragAndDrop('[data-chip=t]', '#board [aria-label="qubit 2, column 1: empty"]');
  assert.match(await page.inputValue('#source'), /t q\[2\];/);
  await page.fill('#source', 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nx q[1];\n');
  await page.getByRole('gridcell', { name: 'qubit 1, column 1: x' }).waitFor();
  await page.fill('#source', 'qubit q; nope q;');
  await page.waitForSelector('#source-error:not([hidden])');
  assert.deepEqual(problems, []);
  await page.close();
});

test('keyboard only', async () => {
  const { page } = await open(1024);
  await page.focus('#tab-bench');
  await page.keyboard.press('ArrowRight');
  assert.equal(await page.isVisible('#panel-marsh'), true);
  await page.keyboard.press('ArrowLeft');
  await page.click('#clear');
  await page.locator('#board [tabindex="0"]').focus();
  await page.keyboard.press('h');
  await page.keyboard.press('ArrowDown');
  await page.keyboard.press('x');
  // The two gates act on different wires, so either order is right.
  assert.match(await page.inputValue('#source'), /\nh q\[0\];/);
  assert.match(await page.inputValue('#source'), /\nx q\[1\];/);
  assert.equal(await page.evaluate(() => document.activeElement.getAttribute('role')), 'gridcell');
  await page.keyboard.press('Delete');
  assert.ok(!/\nx q\[1\];/.test(await page.inputValue('#source')));
  await page.close();
});

test('ZX rewriting ends in a certified circuit and the sandbox decodes', async () => {
  const { page, problems } = await open(1200, 900, '#marsh');
  await page.click('#zx-step');
  await page.click('#zx-run');
  await page.click('#zx-extract');
  assert.match(await page.textContent('#zx-verdict'), /Equal to the bench circuit/);
  await page.click('#tab-flats');
  await page.click('#calm');
  await page.locator('#map [role=gridcell]').nth(12).click();
  assert.match(await page.textContent('#verdict'), /Recovered/);
  await page.click('#survey');
  assert.match(await page.textContent('#survey-result'), /2000 runs/);
  assert.deepEqual(problems, []);
  await page.close();
});
