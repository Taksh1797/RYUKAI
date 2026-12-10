// browser:check — real smoke test: spawn the RYUKAI server on an isolated temp
// notes dir, drive the production build with the system browser (Edge via
// playwright-core, no download), verify the four routes render, one API call
// round-trips, and there are no console/page errors. Cleans up on exit.
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
import { setTimeout as sleep } from 'node:timers/promises';

const require = createRequire('D:/RYUKAI/frontend/package.json');
const { chromium } = require('playwright-core');

// script lives at <root>/frontend/scripts/browser-check.mjs → root is two up.
const ROOT = fileURLToPath(new URL('../..', import.meta.url));
const PORT = process.env.RYUKAI_CHECK_PORT || 8899;
const BASE = `http://127.0.0.1:${PORT}`;
const EDGE = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const notesDir = mkdtempSync('ryukai-browser-check-');

const server = spawn(
  'python',
  ['-X', 'utf8', '-m', 'src.study_assistant', '--port', String(PORT)],
  { cwd: ROOT, env: { ...process.env, RYUKAI_NOTES_DIR: notesDir }, stdio: 'inherit' },
);

let exitCode = 1;
try {
  // wait for the server (PyTorch import + model load takes a few seconds)
  let up = false;
  for (let i = 0; i < 60; i++) {
    if (server.exitCode !== null) break; // died during startup
    try { if ((await fetch(BASE + '/')).ok) { up = true; break; } } catch {}
    await sleep(500);
  }
  if (!up) throw new Error(`server did not come up on ${BASE}`);

  const browser = await chromium.launch({
    executablePath: EDGE,
    args: ['--no-first-run', '--no-default-browser-check'],
  });
  const page = await (await browser.newContext({ viewport: { width: 1280, height: 800 } })).newPage();
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', (e) => errors.push(`PAGEERROR ${e.message}`));

  // each of the four real routes renders its own <h1>
  for (const [path, heading] of [
    ['/study', 'AI Study'],
    ['/documents', 'Documents'],
    ['/notes', 'My Notes'],
    ['/about', 'About'],
  ]) {
    await page.goto(BASE + path, { waitUntil: 'networkidle' });
    if (!(await page.locator(`main h1:has-text("${heading}")`).count()))
      throw new Error(`${path}: heading "${heading}" not found`);
  }

  // a direct deep-link refresh resolves (SPA static fallback)
  await page.goto(BASE + '/documents', { waitUntil: 'networkidle' });
  await page.reload({ waitUntil: 'networkidle' });

  // one real API round-trip
  const api = await page.request.get(BASE + '/api/notes');
  if (!api.ok()) throw new Error(`/api/notes returned ${api.status()}`);

  await browser.close();
  if (errors.length) throw new Error(`console/page errors:\n${errors.join('\n')}`);

  console.log(`\nbrowser:check OK — 4 routes render, /api/notes ${api.status()}, no console errors`);
  exitCode = 0;
} catch (err) {
  console.error(`\nbrowser:check FAILED — ${err.message}`);
} finally {
  if (server.exitCode === null) server.kill('SIGTERM');
  rmSync(notesDir, { recursive: true, force: true });
}
process.exit(exitCode);
