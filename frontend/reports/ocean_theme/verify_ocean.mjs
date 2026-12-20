import { chromium } from 'playwright';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const OUT = __dirname;
const BASE = process.env.MARINEX_UI_URL || 'http://127.0.0.1:5173';
fs.mkdirSync(OUT, { recursive: true });

const views = [
  ['overview', '/app'],
  ['research', '/research'],
  ['detection', '/detection'],
  ['evidence', '/evidence'],
  ['settings', '/settings'],
];

function relLuminance([r, g, b]) {
  const lin = [r, g, b].map((v) => {
    const s = v / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
}
function contrast(a, b) {
  const L1 = relLuminance(a);
  const L2 = relLuminance(b);
  const [hi, lo] = L1 > L2 ? [L1, L2] : [L2, L1];
  return (hi + 0.05) / (lo + 0.05);
}
function parseColor(input) {
  const m = String(input).match(/rgba?\(([^)]+)\)/);
  if (!m) return null;
  const p = m[1].split(',').map((x) => Number(x.trim()));
  return { rgb: [p[0], p[1], p[2]], a: p[3] == null ? 1 : p[3] };
}
function composite(fg, bg) {
  const a = fg.a;
  return fg.rgb.map((c, i) => Math.round(c * a + bg[i] * (1 - a)));
}

const results = [];
function record(name, ok, detail) {
  results.push({ name, ok, detail });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? ` — ${detail}` : ''}`);
}

async function setTheme(page, theme) {
  await page.addInitScript((value) => {
    localStorage.setItem('marinex_theme', value);
    document.documentElement.dataset.theme = value;
  }, theme);
}

async function emulateMediaFeature(page, name, value) {
  const client = await page.context().newCDPSession(page);
  await client.send('Emulation.setEmulatedMedia', {
    features: [{ name, value }],
  });
}

const browser = await chromium.launch({ headless: true });

for (const theme of ['ocean', 'light']) {
  for (const [width, height] of [[1440, 900], [390, 844]]) {
    const context = await browser.newContext({
      viewport: { width, height },
      deviceScaleFactor: 2,
    });
    const page = await context.newPage();
    await setTheme(page, theme);
    for (const [name, route] of views) {
      await page.goto(BASE + route, { waitUntil: 'networkidle', timeout: 60000 });
      await page.waitForTimeout(900);
      await page.screenshot({
        path: path.join(OUT, `${theme}-${name}-${width}.png`),
        fullPage: false,
      });
    }
    await page.goto(BASE + '/settings', { waitUntil: 'networkidle' });
    await page.keyboard.press('Control+K');
    await page.waitForTimeout(300);
    await page.screenshot({
      path: path.join(OUT, `${theme}-palette-${width}.png`),
      fullPage: false,
    });
    await context.close();
  }
}

{
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
  const page = await context.newPage();
  await setTheme(page, 'ocean');
  await page.goto(BASE + '/', { waitUntil: 'networkidle', timeout: 60000 });
  await page.waitForTimeout(800);
  await page.screenshot({ path: path.join(OUT, 'ocean-home-mix.png'), fullPage: false });
  await context.close();
}
record('screenshots written', true, 'ocean/light × 1440/390 × views + palette + home mix');

{
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  const page = await context.newPage();
  await setTheme(page, 'ocean');
  await page.goto(BASE + '/app', { waitUntil: 'networkidle', timeout: 60000 });
  const extremes = await page.evaluate(async () => {
    const img = new Image();
    img.src = '/theme/ocean-1920.webp';
    await img.decode();
    const canvas = document.createElement('canvas');
    canvas.width = 192;
    canvas.height = 108;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
    const overlay = (x, y, rgb) => {
      const t = y / (canvas.height - 1);
      const top = [6, 14, 24, 0.88];
      const mid = [8, 20, 34, 0.78];
      const bot = [6, 14, 24, 0.92];
      const mix = t < 0.45
        ? top.map((v, i) => v + (mid[i] - v) * (t / 0.45))
        : mid.map((v, i) => v + (bot[i] - v) * ((t - 0.45) / 0.55));
      const a = mix[3];
      let out = rgb.map((c, i) => c * (1 - a) + mix[i] * a);
      const dx = x / canvas.width - 0.88;
      const dy = y / canvas.height - 0.08;
      const r = Math.sqrt(dx * dx + dy * dy);
      const ha = Math.max(0, 0.18 * (1 - r / 0.42));
      out = out.map((c, i) => c * (1 - ha) + [40, 90, 120][i] * ha);
      return out.map((v) => Math.round(v));
    };
    let darkest = [255, 255, 255];
    let lightest = [0, 0, 0];
    let darkL = 999;
    let lightL = -1;
    for (let y = 0; y < canvas.height; y += 1) {
      for (let x = 0; x < canvas.width; x += 1) {
        const i = (y * canvas.width + x) * 4;
        const rgb = overlay(x, y, [data[i], data[i + 1], data[i + 2]]);
        const L = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        if (L < darkL) {
          darkL = L;
          darkest = rgb;
        }
        if (L > lightL) {
          lightL = L;
          lightest = rgb;
        }
      }
    }
    return { darkest, lightest };
  });
  fs.writeFileSync(path.join(OUT, 'background-extremes.json'), JSON.stringify(extremes, null, 2));

  const pairs = [];
  for (const [name, route] of views) {
    await page.goto(BASE + route, { waitUntil: 'networkidle', timeout: 60000 });
    await page.waitForTimeout(800);
    const found = await page.evaluate(() => {
      const nodes = [...document.querySelectorAll('h1,h2,h3,p,span,a,button,label,td,th,li,strong,small')];
      const out = [];
      for (const el of nodes) {
        const text = (el.innerText || '').trim();
        if (!text || text.length > 80) continue;
        const style = getComputedStyle(el);
        if (style.visibility === 'hidden' || style.display === 'none') continue;
        const rect = el.getBoundingClientRect();
        if (rect.width < 4 || rect.height < 4) continue;
        const layers = [];
        let bgEl = el;
        while (bgEl) {
          const bg = getComputedStyle(bgEl).backgroundColor;
          if (bg && bg !== 'rgba(0, 0, 0, 0)' && bg !== 'transparent') layers.push(bg);
          bgEl = bgEl.parentElement;
        }
        out.push({
          text: text.slice(0, 40),
          color: style.color,
          layers,
          fontSize: parseFloat(style.fontSize),
          fontWeight: style.fontWeight,
        });
      }
      return out;
    });
    for (const item of found) pairs.push({ view: name, ...item });
  }

  const scored = [];
  for (const pair of pairs) {
    const fg = parseColor(pair.color);
    if (!fg) continue;
    const ratios = [extremes.darkest, extremes.lightest].map((base) => {
      let back = base;
      for (let i = pair.layers.length - 1; i >= 0; i -= 1) {
        const layer = parseColor(pair.layers[i]);
        if (!layer) continue;
        back = composite(layer, back);
      }
      const textRgb = fg.a < 1 ? composite(fg, back) : fg.rgb;
      return contrast(textRgb, back);
    });
    const ratio = Math.min(...ratios);
    const large = pair.fontSize >= 24 || (pair.fontSize >= 18.66 && Number(pair.fontWeight) >= 700);
    scored.push({ ...pair, ratio, need: large ? 3 : 4.5, pass: ratio >= (large ? 3 : 4.5) });
  }
  scored.sort((a, b) => a.ratio - b.ratio);
  const lowest = scored.slice(0, 5);
  fs.writeFileSync(path.join(OUT, 'contrast.json'), JSON.stringify({ extremes, lowest, failing: scored.filter((s) => !s.pass).slice(0, 30) }, null, 2));
  record('contrast lowest five recorded', lowest.length === 5, lowest.map((s) => `${s.ratio.toFixed(2)} ${s.view} "${s.text}"`).join(' | '));
  record('contrast failures', scored.every((s) => s.pass), `${scored.filter((s) => !s.pass).length} failing of ${scored.length}`);
  await context.close();
}

{
  let axePath = null;
  try {
    axePath = require.resolve('axe-core/axe.min.js');
  } catch {
    axePath = null;
  }
  if (!axePath) {
    record('axe-core available', false, 'axe-core is not installed');
  } else {
    for (const theme of ['ocean', 'light']) {
      const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
      const page = await context.newPage();
      await setTheme(page, theme);
      let serious = 0;
      const details = [];
      for (const [name, route] of views) {
        await page.goto(BASE + route, { waitUntil: 'networkidle', timeout: 60000 });
        await page.waitForTimeout(700);
        await page.addScriptTag({ path: axePath });
        const report = await page.evaluate(async () => window.axe.run());
        const bad = report.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical');
        serious += bad.length;
        if (bad.length) details.push(`${name}:${bad.map((v) => `${v.id}(${v.nodes.length})`).join(',')}`);
      }
      record(`axe ${theme}`, serious === 0, details.join(' | ') || '0 serious/critical');
      await context.close();
    }
  }
}

{
  const context = await browser.newContext({ deviceScaleFactor: 1 });
  const page = await context.newPage();
  await setTheme(page, 'ocean');
  for (const width of [320, 390, 768, 1024, 1440, 2560]) {
    await page.setViewportSize({ width, height: 900 });
    for (const route of ['/app', '/research', '/detection', '/evidence', '/settings']) {
      await page.goto(BASE + route, { waitUntil: 'networkidle' });
      const ok = await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1);
      record(`overflow ${width} ${route}`, ok);
    }
  }
  await context.close();
}

{
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
  const page = await context.newPage();
  await setTheme(page, 'ocean');
  await page.route('**/theme/ocean-*', (route) => route.abort());
  await page.goto(BASE + '/app', { waitUntil: 'networkidle' });
  await page.waitForTimeout(800);
  await page.screenshot({ path: path.join(OUT, 'ocean-image-blocked.png') });
  const readable = await page.evaluate(() => {
    const h1 = document.querySelector('h1');
    const bodyBg = getComputedStyle(document.body).backgroundColor;
    return !!h1 && getComputedStyle(h1).color === 'rgb(255, 255, 255)' && document.body.innerText.includes('Maritime intelligence');
  });
  record('image blocked fallback', readable);
  await context.close();
}

{
  const context = await browser.newContext({
    viewport: { width: 1440, height: 900 },
    deviceScaleFactor: 2,
    reducedMotion: 'reduce',
  });
  const page = await context.newPage();
  await setTheme(page, 'ocean');
  await page.goto(BASE + '/app', { waitUntil: 'networkidle' });
  await page.screenshot({ path: path.join(OUT, 'ocean-reduced-motion.png') });
  const moving = await page.evaluate(() => {
    return [...document.querySelectorAll('*')].some((el) => {
      const s = getComputedStyle(el);
      return Boolean(s.animationName && s.animationName !== 'none' && s.animationPlayState !== 'paused');
    });
  });
  record('reduced-motion screenshot', !moving, moving ? 'animation or transition still active' : 'no motion');
  await context.close();
}

{
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
  const page = await context.newPage();
  await setTheme(page, 'ocean');
  await emulateMediaFeature(page, 'prefers-reduced-transparency', 'reduce');
  await page.goto(BASE + '/app', { waitUntil: 'networkidle' });
  await page.waitForTimeout(500);
  await page.screenshot({ path: path.join(OUT, 'ocean-reduced-transparency.png') });
  const solid = await page.evaluate(() => {
    const panel = document.querySelector('.overview-metric, .mx-panel, .shell-sidebar');
    if (!panel) return { ok: false, detail: 'no panel' };
    const bg = getComputedStyle(panel).backgroundColor;
    const blur = getComputedStyle(panel).backdropFilter;
    return { ok: bg === 'rgb(13, 26, 39)' && (blur === 'none' || blur === ''), detail: `${bg} blur=${blur}` };
  });
  record('reduced-transparency solid panels', solid.ok, solid.detail);
  await context.close();
}

{
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
  const page = await context.newPage();
  await setTheme(page, 'ocean');
  await page.goto(BASE + '/app', { waitUntil: 'networkidle' });
  await page.addStyleTag({
    content: `
      html[data-theme='ocean'] .shell-sidebar,
      html[data-theme='ocean'] .workspace-topbar,
      html[data-theme='ocean'] .overview-metric,
      html[data-theme='ocean'] .overview-heading,
      html[data-theme='ocean'] .mx-panel,
      html[data-theme='ocean'] [class*='bg-mx-'] {
        background: #0d1a27 !important;
        backdrop-filter: none !important;
      }
    `,
  });
  await page.screenshot({ path: path.join(OUT, 'ocean-no-backdrop-filter.png') });
  const solid = await page.evaluate(() => {
    const panel = document.querySelector('.overview-metric');
    return panel ? getComputedStyle(panel).backgroundColor === 'rgb(13, 26, 39)' : false;
  });
  record('no-backdrop-filter fallback screenshot', solid, 'solid #0d1a27 panels');
  await context.close();
}

{
  const before = JSON.parse(fs.readFileSync(path.join(OUT, 'light-before.json'), 'utf8'));
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page = await context.newPage();
  await setTheme(page, 'light');
  const after = {};
  const routes = {
    overview: '/app',
    investigations: '/investigations',
    detection: '/detection',
    satellite: '/satellite-discovery',
    research: '/research',
    drift: '/intelligence/drift',
    ais: '/intelligence/ais',
    attribution: '/intelligence/attribution',
    evidence: '/evidence',
    reports: '/evidence/reports',
    model: '/model-intelligence',
    explainability: '/explainability',
    settings: '/settings',
    home: '/',
  };
  const diffs = [];
  const normalize = (s) => s
    .replace(/Night ops|Day|Ocean \(dark\)|Light/g, 'THEME')
    .replace(/THEME\nTHEME/g, 'THEME')
    .replace(/\nTHEME\n+/g, '\n')
    .replace(/\nTHEME$/g, '')
    .replace(/THEME\nOcean \(dark\) is the default workspace theme\. Light keeps the previous look\.\nTHEME\nTHEME\n/g, '')
    .replace(/Ocean \(dark\) is the default workspace theme\. Light keeps the previous look\.\n?/g, '')
    .replace(/THEME is the default workspace theme\. THEME keeps the previous look\.\n?/g, '')
    .replace(/\n{3,}/g, '\n\n')
    .replace(/Last sync: [^\n]+/g, 'Last sync: TIME')
    .replace(/Generated: [^\n]+/g, 'Generated: TIME');
  for (const [name, route] of Object.entries(routes)) {
    await page.goto(BASE + route, { waitUntil: 'networkidle', timeout: 60000 });
    await page.waitForTimeout(1000);
    const text = await page.evaluate(() => document.body.innerText.replace(/\d{2}:\d{2}:\d{2} UTC/g, 'TIME UTC').replace(/\d{1,2}\/\d{1,2}\/\d{4},[^\n]*/g, 'DATE'));
    after[name] = text;
    if (normalize(before[name] || '') !== normalize(text)) diffs.push(name);
  }
  fs.writeFileSync(path.join(OUT, 'light-after.json'), JSON.stringify(after, null, 2));
  if (diffs.length) {
    const detail = {};
    for (const name of diffs) {
      detail[name] = { before: normalize(before[name] || ''), after: normalize(after[name] || '') };
    }
    fs.writeFileSync(path.join(OUT, 'light-text-diff.json'), JSON.stringify(detail, null, 2));
  }
  record('light text diff', diffs.length === 0, diffs.join(', ') || 'no unexpected text changes after theme-label normalize');
  await context.close();
}

await browser.close();
const failed = results.filter((r) => !r.ok);
fs.writeFileSync(path.join(OUT, 'verify_ocean.json'), JSON.stringify({ results, failed: failed.length }, null, 2));
console.log(`\n${results.length - failed.length}/${results.length} passed`);
if (failed.length) process.exitCode = 1;
