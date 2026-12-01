// Compile src to dist with tsc and assemble the static site. No bundler: the browser loads the ES modules.
import { execFileSync } from 'node:child_process';
import { chmodSync, cpSync, mkdirSync, readdirSync, rmSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const tsc = createRequire(import.meta.url).resolve('typescript/bin/tsc');
rmSync(join(root, 'dist'), { recursive: true, force: true });
rmSync(join(root, 'site'), { recursive: true, force: true });
execFileSync(process.execPath, [tsc, '-p', join(root, 'tsconfig.build.json')], { stdio: 'inherit', cwd: root });
chmodSync(join(root, 'dist/cli/main.js'), 0o755);

mkdirSync(join(root, 'site'), { recursive: true });
cpSync(join(root, 'web'), join(root, 'site'), { recursive: true });
cpSync(join(root, 'dist'), join(root, 'site/lib'), { recursive: true, filter: (s) => !s.endsWith('.d.ts') && !s.includes(join('dist', 'cli')) });
const count = readdirSync(join(root, 'site/lib'), { recursive: true }).filter((f) => String(f).endsWith('.js')).length;
console.log(`built dist and site (${count} modules)`);
