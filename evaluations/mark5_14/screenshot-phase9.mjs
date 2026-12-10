// Phase D: real browser screenshots of all 4 screens at 4 viewports.
// Launches the installed Edge via playwright-core; no browser download.
import { createRequire } from 'node:module';
const require = createRequire('D:/RYUKAI/frontend/package.json');
const { chromium } = require('playwright-core');

const BASE = 'http://127.0.0.1:8813';
const OUT = 'D:/RYUKAI/evaluations/mark5_14/screenshots';
const SITES = [
  { name: 'study', path: '/study' },
  { name: 'documents', path: '/documents' },
  { name: 'notes', path: '/notes' },
  { name: 'about', path: '/about' },
];
const VIEWPORTS = [
  { w: 1440, h: 900 },
  { w: 1280, h: 800 },
  { w: 768, h: 1024 },
  { w: 390, h: 844 },
];

const browser = await chromium.launch({
  executablePath: 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  args: ['--no-first-run', '--no-default-browser-check'],
});

for (const vp of VIEWPORTS) {
  const ctx = await browser.newContext({
    viewport: { width: vp.w, height: vp.h },
    isMobile: vp.w < 500,
    hasTouch: vp.w < 500,
  });
  const page = await ctx.newPage();
  for (const site of SITES) {
    const errors = [];
    page.on('pageerror', e => errors.push(String(e)));
    page.on('requestfailed', r => errors.push(`REQ ${r.url()} ${r.failure()?.errorText}`));
    await page.goto(BASE + site.path, { waitUntil: 'networkidle', timeout: 20000 });
    await page.waitForTimeout(1200);
    const file = `${OUT}/${site.name}-${vp.w}x${vp.h}.png`;
    await page.screenshot({ path: file });
    if (errors.length) console.log(`WARN ${site.name} @${vp.w}x${vp.h}: ${errors.join(' | ')}`);
    else console.log(`ok ${site.name} @${vp.w}x${vp.h}`);
  }
  await ctx.close();
}
await browser.close();
