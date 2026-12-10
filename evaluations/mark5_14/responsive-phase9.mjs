// Phase F: responsive overflow + accessibility checks at 4 viewports.
import { createRequire } from 'node:module';
const require = createRequire('D:/RYUKAI/frontend/package.json');
const { chromium } = require('playwright-core');

const BASE = 'http://127.0.0.1:8813';
const VPS = [[1440, 900], [1280, 800], [768, 1024], [390, 844]];
const browser = await chromium.launch({
  executablePath: 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  args: ['--no-first-run', '--no-default-browser-check'],
});

for (const [w, h] of VPS) {
  const ctx = await browser.newContext({ viewport: { width: w, height: h } });
  const page = await ctx.newPage();
  for (const r of ['/study', '/documents', '/notes', '/about']) {
    await page.goto(BASE + r, { waitUntil: 'networkidle' });
    await page.waitForTimeout(300);
    const m = await page.evaluate(() => ({
      overflow: document.documentElement.scrollWidth > window.innerWidth,
      sw: document.documentElement.scrollWidth, iw: window.innerWidth,
      h1: document.querySelectorAll('h1').length,
      landmarks: document.querySelectorAll('nav').length,
      ariaSearch: document.querySelectorAll('[aria-label]').length,
    }));
    console.log(`${r} @${w}x${h}: overflow=${m.overflow} (${m.sw}/${m.iw}) h1=${m.h1} nav=${m.landmarks} aria-labeled=${m.ariaSearch}`);
  }
  // focus visibility on the sidebar link
  await page.goto(BASE + '/study', { waitUntil: 'networkidle' });
  await page.keyboard.press('Tab');
  const focus = await page.evaluate(() => {
    const el = document.activeElement;
    const cs = getComputedStyle(el);
    return `${el.tagName}.${el.className} outline:${cs.outlineWidth} ${cs.outlineColor} boxShadow:${cs.boxShadow !== 'none'}`;
  });
  console.log(`focus @${w}: ${focus}`);
  // study answer source citation
  if (w === 1440) {
    await page.fill('input[placeholder*="question" i], textarea', 'What is a BPE tokenizer?');
    await page.keyboard.press('Enter');
    await page.waitForTimeout(2500);
    const src = await page.evaluate(() => {
      const els = [...document.querySelectorAll('li')].filter(li => /page/i.test(li.textContent));
      return els.map(e => e.textContent.slice(0, 90));
    });
    console.log('study source citations:', JSON.stringify(src, null, 1));
  }
  await ctx.close();
}
await browser.close();
