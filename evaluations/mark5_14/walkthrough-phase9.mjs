// Phase E + G: functional walkthrough with console diagnostics.
import { createRequire } from 'node:module';
const require = createRequire('D:/RYUKAI/frontend/package.json');
const { chromium } = require('playwright-core');

const BASE = 'http://127.0.0.1:8813';
const browser = await chromium.launch({
  executablePath: 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  args: ['--no-first-run', '--no-default-browser-check'],
});
const page = await (await browser.newContext({ viewport: { width: 1440, height: 900 } })).newPage();

const consoleMsgs = [];
const apiCalls = [];
page.on('console', m => { if (m.type() === 'error') consoleMsgs.push(m.text()); });
page.on('pageerror', e => consoleMsgs.push(`PAGEERROR ${e.message}`));
page.on('response', r => {
  if (r.url().includes('/api/') || r.url().includes('/pdf/')) {
    apiCalls.push(`${r.status()} ${r.url().replace(BASE, '')}`);
  }
});

// 1. shell nav
for (const p of ['/study', '/documents', '/notes', '/about']) {
  await page.goto(BASE + p, { waitUntil: 'networkidle' });
  await page.waitForTimeout(300);
}
console.log('nav: all 4 routes loaded');

// 2. AI Study chat
await page.goto(BASE + '/study', { waitUntil: 'networkidle' });
await page.fill('input[placeholder*="question" i], textarea', 'What is a BPE tokenizer?');
await page.keyboard.press('Enter');
await page.waitForTimeout(2500);
const chatText = await page.textContent('body');
console.log('chat answered:', /BPE|tokenizer/i.test(chatText));

// 3. create a note
await page.goto(BASE + '/notes', { waitUntil: 'networkidle' });
await page.click('button:has-text("Add Note")');
const dlg = page.locator('[role="dialog"]');
await dlg.waitFor({ timeout: 5000 });
await dlg.locator('input').first().fill('P9 walkthrough note');
const ta = dlg.locator('textarea');
if (await ta.count()) await ta.fill('Body typed during Phase E walkthrough.');
await dlg.locator('button:has-text("Save Note")').click();
await page.waitForTimeout(700);
console.log('note listed:', await page.locator('.note-item-title:has-text("P9 walkthrough note")').count() > 0);

// 4. search hit + miss
await page.fill('input[aria-label="Search notes"]', 'P9 walkthrough');
await page.waitForTimeout(500);
console.log('search hit:', await page.locator('.note-item-title:has-text("P9 walkthrough note")').count() > 0);
await page.fill('input[aria-label="Search notes"]', 'zzz-no-match-zzz');
await page.waitForTimeout(500);
console.log('search miss:', await page.locator('[role="status"]:has-text("No notes match")').count() > 0);
await page.fill('input[aria-label="Search notes"]', '');
await page.waitForTimeout(500);

// 5. open note -> jumps to Study with the note shown
await page.locator('.note-item:has-text("P9 walkthrough note")').first().click();
await page.waitForTimeout(1500);
console.log('on study:', page.url().includes('/study'), '| note shown:', await page.locator('text=P9 walkthrough note').count() > 0);

// 6. About: source PDF control
await page.goto(BASE + '/about', { waitUntil: 'networkidle' });
const pdfCtl = page.locator('a[href*="pdf"], button:has-text("pdf")').first();
if (await pdfCtl.count()) {
  const [resp] = await Promise.all([
    page.waitForResponse(r => r.url().includes('/pdf/'), { timeout: 8000 }).catch(() => null),
    pdfCtl.click(),
  ]);
  console.log('pdf source:', resp ? resp.status() : '(no response captured)');
} else {
  console.log('no pdf control found on about');
}

// 7. persistence: hard reload, note still there
await page.goto(BASE + '/notes', { waitUntil: 'networkidle' });
await page.reload({ waitUntil: 'networkidle' });
await page.waitForTimeout(500);
console.log('persisted after reload:', await page.locator('.note-item-title:has-text("P9 walkthrough note")').count() > 0);

console.log('--- API calls (dedup) ---');
[...new Set(apiCalls)].slice(0, 40).forEach(c => console.log(c));
console.log('--- console errors ---');
console.log(consoleMsgs.length ? consoleMsgs.join('\n') : '(none)');
await browser.close();
