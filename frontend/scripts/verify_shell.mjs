/**
 * Playwright verification for the main UI shell.
 * Run from frontend/: node scripts/verify_shell.mjs
 */
import { chromium } from 'playwright';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const OUT = path.resolve(__dirname, '../../reports/frontend_shell');
const BASE = process.env.MARINEX_UI_URL || 'http://127.0.0.1:5173';
fs.mkdirSync(OUT, { recursive: true });

const results = [];
function record(name, ok, detail) {
  results.push({ name, ok, detail });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? ` — ${detail}` : ''}`);
}

async function overflowOk(page) {
  return page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1);
}

async function wordmarkFit(page, selector) {
  return page.evaluate((sel) => {
    const el = document.querySelector(sel);
    if (!el) return { ok: false, detail: 'missing' };
    const box = el.parentElement;
    const delta = Math.abs(el.scrollWidth - box.clientWidth);
    return { ok: delta <= 2, detail: `delta=${delta.toFixed(2)} text=${el.scrollWidth} box=${box.clientWidth}` };
  }, selector);
}

const browser = await chromium.launch({ headless: true });
const context = await browser.newContext({ deviceScaleFactor: 2, viewport: { width: 1440, height: 900 } });
const page = await context.newPage();
const consoleErrors = [];
page.on('pageerror', (err) => consoleErrors.push(String(err)));
page.on('console', (msg) => {
  if (msg.type() === 'error') consoleErrors.push(msg.text());
});

try {
  await page.goto(`${BASE}/`, { waitUntil: 'networkidle' });
  const shell = await page.locator('[data-shell="main"]').count();
  const wordmark = await page.locator('#land-title').innerText();
  record('home renders shell + landing', shell === 1 && wordmark.includes('MARIN'), `shell=${shell} mark=${wordmark}`);
  await page.screenshot({ path: path.join(OUT, 'home-1440.png'), fullPage: false });

  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`${BASE}/`, { waitUntil: 'networkidle' });
  await page.screenshot({ path: path.join(OUT, 'home-390.png'), fullPage: false });
  record('home 390 screenshot', true, 'home-390.png');

  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(`${BASE}/`, { waitUntil: 'networkidle' });
  await page.getByRole('button', { name: 'Collapse sidebar' }).click();
  await page.screenshot({ path: path.join(OUT, 'home-1440-collapsed.png'), fullPage: false });
  record('collapsed sidebar screenshot', await page.locator('.shell-sidebar.is-collapsed').count() === 1);
  await page.getByRole('button', { name: 'Expand sidebar' }).click();

  const navLabels = [
    'Home', 'Overview', 'Investigations', 'Detection', 'Satellite Discovery', 'Research & Sources',
    'Drift Analysis', 'AIS Intelligence', 'Vessel Attribution', 'Evidence Ledger', 'Reports',
    'Model Intelligence', 'Explainability', 'Settings',
  ];
  for (const label of navLabels) {
    consoleErrors.length = 0;
    await page.locator('.shell-nav').getByRole('link', { name: label, exact: true }).click();
    await page.waitForTimeout(400);
    const current = await page.locator('.shell-nav-item[aria-current="page"]').getAttribute('href');
    const url = page.url();
    const ok = !!current && consoleErrors.filter((e) => !e.includes('health') && !e.includes('Failed to load')).length === 0;
    record(`sidebar ${label}`, ok, `${url} active=${current} errors=${consoleErrors.join(' | ') || 'none'}`);
  }
  await page.getByRole('link', { name: 'Detection', exact: true }).click();
  await page.waitForTimeout(500);
  await page.screenshot({ path: path.join(OUT, 'view-detection.png') });
  await page.getByRole('link', { name: 'Drift Analysis', exact: true }).click();
  await page.waitForTimeout(500);
  await page.screenshot({ path: path.join(OUT, 'view-drift.png') });

  await page.goto(`${BASE}/`, { waitUntil: 'networkidle' });
  const connectBtn = page.getByRole('button', { name: 'Connect' });
  if (await connectBtn.count()) {
    await connectBtn.click();
    await page.waitForTimeout(800);
  } else {
    await page.getByRole('button', { name: /Connect|Connecting/ }).count();
  }
  const afterConnect = new URL(page.url());
  const stillShell = await page.locator('[data-shell="main"]').count();
  const legacyChrome = await page.locator('.workspace-sidebar-title').count();
  record(
    'connect stays in new shell',
    afterConnect.pathname === '/' && stillShell === 1 && legacyChrome === 0,
    `url=${afterConnect.pathname} shell=${stillShell} legacyTitle=${legacyChrome}`
  );

  await page.getByRole('link', { name: 'Overview', exact: true }).click();
  await page.getByRole('link', { name: 'Home', exact: true }).click();
  record('Home returns landing', (await page.locator('#land-title').count()) === 1, page.url());

  await page.goto(`${BASE}/detection`, { waitUntil: 'networkidle' });
  await page.reload({ waitUntil: 'networkidle' });
  record('deep link refresh stays on Detection', page.url().includes('/detection') && (await page.locator('[data-shell="main"]').count()) === 1, page.url());

  await page.goto(`${BASE}/`, { waitUntil: 'networkidle' });
  await page.evaluate(() => sessionStorage.removeItem('marinex_last_workspace_view'));
  await page.reload({ waitUntil: 'networkidle' });
  await page.getByRole('link', { name: /Open workspace/ }).click();
  await page.waitForTimeout(400);
  const openPath = new URL(page.url()).pathname;
  record('Open workspace goes to first workspace view', openPath === '/app', openPath);

  await page.goto(`${BASE}/`, { waitUntil: 'networkidle' });
  await page.evaluate(() => sessionStorage.removeItem('marinex_last_workspace_view'));
  await page.reload({ waitUntil: 'networkidle' });
  await page.getByRole('link', { name: /Enter the workspace/ }).click();
  await page.waitForTimeout(400);
  record('Enter the workspace goes to first workspace view', new URL(page.url()).pathname === '/app', page.url());

  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`${BASE}/`, { waitUntil: 'networkidle' });
  await page.getByRole('button', { name: 'Menu', exact: true }).click();
  const drawerOpen = await page.locator('.shell-sidebar.is-mobile-open').count();
  await page.keyboard.press('Escape');
  const drawerClosed = await page.locator('.shell-sidebar.is-mobile-open').count();
  const focused = await page.evaluate(() => document.activeElement?.getAttribute('aria-label'));
  record('mobile drawer Escape + focus return', drawerOpen === 1 && drawerClosed === 0 && focused === 'Menu', `open=${drawerOpen} closed=${drawerClosed} focus=${focused}`);

  await page.getByRole('button', { name: 'Menu', exact: true }).click();
  await page.getByRole('link', { name: 'Overview', exact: true }).click();
  await page.waitForTimeout(300);
  record('mobile drawer closes on route change', (await page.locator('.shell-sidebar.is-mobile-open').count()) === 0, page.url());

  const widths = [320, 390, 768, 1024, 1440, 2560];
  for (const w of widths) {
    await page.setViewportSize({ width: w, height: 900 });
    await page.goto(`${BASE}/`, { waitUntil: 'networkidle' });
    const openOk = await overflowOk(page);
    record(`overflow ${w} expanded`, openOk, `scrollWidth check`);
    if (w >= 1024) {
      const collapse = page.getByRole('button', { name: 'Collapse sidebar' });
      if (await collapse.count()) await collapse.click();
      const collapsedOk = await overflowOk(page);
      record(`overflow ${w} collapsed`, collapsedOk);
      const expand = page.getByRole('button', { name: 'Expand sidebar' });
      if (await expand.count()) await expand.click();
    }
  }

  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(`${BASE}/`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(300);
  let fit = await wordmarkFit(page, '#land-title');
  record('hero wordmark fit expanded', fit.ok, fit.detail);
  await page.getByRole('button', { name: 'Collapse sidebar' }).click();
  await page.waitForTimeout(300);
  fit = await wordmarkFit(page, '#land-title');
  record('hero wordmark fit collapsed', fit.ok, fit.detail);
  const closeFit = await wordmarkFit(page, '.land-footer-logo');
  record('closing wordmark fit collapsed', closeFit.ok, closeFit.detail);
  await page.getByRole('button', { name: 'Expand sidebar' }).click();
  await page.waitForTimeout(300);
  const closeFit2 = await wordmarkFit(page, '.land-footer-logo');
  record('closing wordmark fit expanded', closeFit2.ok, closeFit2.detail);

  const reduced = await browser.newContext({
    deviceScaleFactor: 2,
    viewport: { width: 1440, height: 900 },
    reducedMotion: 'reduce',
  });
  const rpage = await reduced.newPage();
  await rpage.goto(`${BASE}/`, { waitUntil: 'networkidle' });
  const motion = await rpage.evaluate(() => {
    const nodes = [...document.querySelectorAll('.land-enter, .landing *')];
    const running = nodes.filter((n) => {
      const s = getComputedStyle(n);
      return s.animationName !== 'none' && s.animationDuration !== '0s';
    }).length;
    const hidden = [...document.querySelectorAll('.land-hero, .land-capabilities, .land-closing')].some((n) => getComputedStyle(n).opacity === '0');
    return { running, hidden, title: document.querySelector('#land-title')?.textContent };
  });
  record('reduced motion', motion.running === 0 && !motion.hidden && !!motion.title, JSON.stringify(motion));
  await reduced.close();

  await page.goto(`${BASE}/this-route-does-not-exist`, { waitUntil: 'networkidle' });
  record('unknown route redirects home', new URL(page.url()).pathname === '/', page.url());
} catch (err) {
  record('script exception', false, String(err));
} finally {
  await browser.close();
}

const failed = results.filter((r) => !r.ok);
fs.writeFileSync(path.join(OUT, 'verify_shell.json'), JSON.stringify({ results, failed: failed.length }, null, 2));
console.log(`\n${results.length - failed.length}/${results.length} passed`);
if (failed.length) process.exit(1);
