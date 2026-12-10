// Phase H probe: which shell element forces /documents min-content at 390px?
import { createRequire } from 'node:module';
const require = createRequire('D:/RYUKAI/frontend/package.json');
const { chromium } = require('playwright-core');

const browser = await chromium.launch({
  executablePath: 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  headless: true,
});
const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
await page.goto('http://127.0.0.1:8813/documents', { waitUntil: 'networkidle' });
await page.waitForTimeout(800);

const res = await page.evaluate(() => {
  const out = {};
  out.scrollWidth = document.scrollingElement.scrollWidth;
  const sel = [
    '.app-header', '.app-nav', '.app-main',
    '.page', '.page h1', '.page-summary',
    '.documents-list', '.document-item', '.document-info',
    '.document-file', '.document-meta', '.document-actions',
  ];
  for (const s of sel) {
    const el = document.querySelector(s);
    if (!el) { out[s] = 'missing'; continue; }
    const prev = el.style.width;
    el.style.width = 'min-content';
    const minC = el.offsetWidth;
    el.style.width = prev;
    out[s] = { minContent: minC, layout: el.offsetWidth };
  }
  // also first document-item's actions content
  const actions = document.querySelector('.document-actions');
  if (actions) out['actionsText'] = actions.textContent.trim().slice(0, 120);
  const file = document.querySelector('.document-file');
  if (file) out['fileText'] = file.textContent.trim().slice(0, 120);
  return out;
});
console.log(JSON.stringify(res, null, 2));
await browser.close();
