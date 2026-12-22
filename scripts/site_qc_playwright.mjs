#!/usr/bin/env node
/**
 * Repeatable Headless Chromium Regression QC Suite for zk0.bot Hardware Facelift.
 *
 * Tests:
 *   1. Responsive layout & theme matrix: 1440x900 (light/dark), 390x844 (light/dark), 360x800 (light)
 *   2. Normal click-to-load TX-101 MuJoCo 4.2.0 WASM viewer boot (zero external requests, zero uncaught errors)
 *   3. ALL 5 mandatory forced degraded modes:
 *        - mode1_nojs           (JavaScript disabled / <noscript>)
 *        - mode2_nowebgl        (WebGL stubbed null)
 *        - mode3_nowasm         (WebAssembly deleted/undefined)
 *        - mode4_blocked_bundle (ES module/WASM bundle aborted via route.abort)
 *        - mode5_runtime_throw  (induced runtime throw inside viewer initialization)
 *      Asserts on every degraded mode: friendly fallback message + visible TX-101 RC2 still image
 *      (naturalWidth > 0), ZERO blank canvas, ZERO hung spinner, ZERO unhandled page error.
 *   4. Visual regression screenshots saved to --out-dir with deterministic SHA-256 manifest.
 *
 * Exits non-zero on ANY failed assertion.
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');

function parseArgs(argv) {
  const args = { baseUrl: '', outDir: 'tmp/site-qc-evidence' };
  for (let i = 2; i < argv.length; i += 1) {
    if (argv[i] === '--base-url' && argv[i + 1]) args.baseUrl = argv[++i];
    else if (argv[i] === '--out-dir' && argv[i + 1]) args.outDir = argv[++i];
  }
  if (!args.baseUrl) {
    throw new Error('Missing required --base-url');
  }
  return args;
}

function sha256File(filePath) {
  const hash = crypto.createHash('sha256');
  hash.update(fs.readFileSync(filePath));
  return hash.digest('hex');
}

function assert(cond, msg) {
  if (!cond) throw new Error(`ASSERTION_FAILED: ${msg}`);
}

async function captureCleanElement(page, selector, shotPath) {
  // Temporarily switch sticky nav to static during isolated element screenshot
  // so the 64px sticky header never paints over the captured section/card.
  await page.evaluate((sel) => {
    const nav = document.querySelector('.z-nav');
    if (nav) nav.dataset.prevPos = nav.style.position || '';
    if (nav) nav.style.position = 'static';
    const el = document.querySelector(sel);
    if (el) el.scrollIntoView({ behavior: 'instant', block: 'start' });
  }, selector);
  await page.locator(selector).screenshot({ path: shotPath });
  await page.evaluate(() => {
    const nav = document.querySelector('.z-nav');
    if (nav) nav.style.position = nav.dataset.prevPos || '';
  });
}

async function checkLayoutAndImages(page, label) {
  const metrics = await page.evaluate(() => {
    const doc = document.documentElement;
    const overflowPx = Math.round(doc.scrollWidth - window.innerWidth);
    const imgs = Array.from(document.querySelectorAll('img')).map((img) => {
      const r = img.getBoundingClientRect();
      const style = window.getComputedStyle(img);
      const visible = style.display !== 'none' && style.visibility !== 'hidden' && !img.closest('[hidden]');
      return {
        src: img.getAttribute('src'),
        complete: img.complete,
        naturalWidth: img.naturalWidth,
        naturalHeight: img.naturalHeight,
        renderWidth: r.width,
        renderHeight: r.height,
        visible,
      };
    });

    // Check overlapping buttons/links in nav and TX-101 bar
    function checkOverlap(selector) {
      const els = Array.from(document.querySelectorAll(selector)).filter((el) => {
        const s = window.getComputedStyle(el);
        const r = el.getBoundingClientRect();
        return s.display !== 'none' && s.visibility !== 'hidden' && r.width > 0 && r.height > 0;
      });
      const overlaps = [];
      for (let i = 0; i < els.length; i += 1) {
        const a = els[i].getBoundingClientRect();
        for (let j = i + 1; j < els.length; j += 1) {
          const b = els[j].getBoundingClientRect();
          const xOverlap = Math.min(a.right, b.right) - Math.max(a.left, b.left);
          const yOverlap = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
          if (xOverlap > 2 && yOverlap > 2) {
            overlaps.push(`${els[i].textContent.trim()} <-> ${els[j].textContent.trim()}`);
          }
        }
      }
      return overlaps;
    }

    const hwHeadline = document.querySelector('#hardware h2')?.textContent?.trim() || '';
    const floor7Text = document.querySelector('.z-floor-item-hw')?.textContent?.trim() || '';

    return {
      overflowPx,
      imgs,
      navOverlaps: checkOverlap('.z-nav-inner a, .z-nav-inner button'),
      txBarOverlaps: checkOverlap('.z-tx-bar button, .z-tx-bar a'),
      hwHeadline,
      floor7Text,
    };
  });

  assert(
    metrics.overflowPx <= 1,
    `[${label}] Horizontal overflow detected: ${metrics.overflowPx}px`
  );
  assert(
    metrics.navOverlaps.length === 0,
    `[${label}] Overlapping nav buttons: ${metrics.navOverlaps.join(', ')}`
  );
  assert(
    metrics.txBarOverlaps.length === 0,
    `[${label}] Overlapping viewer bar buttons: ${metrics.txBarOverlaps.join(', ')}`
  );
  assert(
    metrics.hwHeadline === 'The PC of robotics. Personal Autonomous Robot.',
    `[${label}] Verbatim headline mismatch: ${metrics.hwHeadline}`
  );
  assert(
    metrics.floor7Text.includes('Hardware Design & Prototyping'),
    `[${label}] Missing Floor 7 item`
  );

  for (const img of metrics.imgs) {
    assert(
      img.complete && img.naturalWidth > 0 && img.naturalHeight > 0,
      `[${label}] Broken image: ${img.src} (${img.naturalWidth}x${img.naturalHeight})`
    );
    if (img.visible && img.src && img.src.includes('tx101-rc2-')) {
      const natRatio = img.naturalWidth / img.naturalHeight;
      const renRatio = img.renderWidth / img.renderHeight;
      assert(
        Math.abs(natRatio - renRatio) < 0.04,
        `[${label}] Hardware image aspect ratio distorted on ${img.src}: nat=${natRatio.toFixed(3)} ren=${renRatio.toFixed(3)}`
      );
    }
  }
  return metrics;
}

async function assertDegradedFallback(page, modeName, { jsDisabled = false } = {}) {
  const res = await page.evaluate((isNoJs) => {
    const card = document.getElementById('tx101-viewer-card');
    const poster = card.querySelector('.z-tx-poster');
    const posterWrap = card.querySelector('.z-tx-poster-wrap');
    const posterRect = poster.getBoundingClientRect();
    const mount = card.querySelector('.z-tx-mount');
    const iframe = card.querySelector('iframe');
    const canvas = card.querySelector('canvas');
    const statusEl = document.getElementById('z-tx101-status');
    const loadBtn = document.getElementById('z-tx101-load-btn');

    let fallbackVisible = false;
    let fallbackText = '';
    if (isNoJs) {
      const ns = card.querySelector('noscript');
      // In Chromium with javaScriptEnabled: false, <noscript> children are rendered in the DOM
      const nsFallback = card.querySelector('noscript .z-tx-fallback');
      if (nsFallback) {
        const s = window.getComputedStyle(nsFallback);
        const r = nsFallback.getBoundingClientRect();
        fallbackVisible = s.display !== 'none' && r.height > 10;
        fallbackText = nsFallback.textContent.trim();
      } else if (ns) {
        fallbackText = ns.textContent.trim();
      }
    } else {
      const fb = document.getElementById('z-tx101-fallback');
      if (fb) {
        const s = window.getComputedStyle(fb);
        const r = fb.getBoundingClientRect();
        fallbackVisible = !fb.hidden && s.display !== 'none' && r.height > 10;
        fallbackText = fb.textContent.trim();
      }
    }

    const statusVisible =
      statusEl && !statusEl.hidden && window.getComputedStyle(statusEl).display !== 'none' && statusEl.textContent.trim().length > 0;
    const loadBtnVisible =
      loadBtn && !loadBtn.hidden && window.getComputedStyle(loadBtn).display !== 'none';

    return {
      state: card.getAttribute('data-viewer-state'),
      reason: card.getAttribute('data-fallback-reason'),
      posterVisible: !posterWrap.hidden && posterRect.width > 100 && posterRect.height > 50,
      posterNaturalWidth: poster.naturalWidth,
      posterNaturalHeight: poster.naturalHeight,
      hasIframe: Boolean(iframe),
      hasCanvas: Boolean(canvas),
      mountVisible: mount && !mount.hidden,
      statusVisible,
      loadBtnVisible,
      fallbackVisible,
      fallbackText,
    };
  }, jsDisabled);

  assert(res.posterVisible && res.posterNaturalWidth > 0, `[${modeName}] Certified still poster not visible`);
  assert(!res.hasIframe && !res.hasCanvas && !res.mountVisible, `[${modeName}] Blank canvas/iframe leaked in fallback mode`);
  assert(!res.statusVisible, `[${modeName}] Hung loading status/spinner visible in fallback mode`);
  assert(res.fallbackVisible, `[${modeName}] Friendly fallback message not visible (got text=${JSON.stringify(res.fallbackText)})`);
  assert(
    res.fallbackText.includes('interactive 3D viewer couldn') && res.fallbackText.includes('TX-101'),
    `[${modeName}] Fallback copy missing required friendly message: ${res.fallbackText}`
  );
  if (jsDisabled) {
    assert(!res.loadBtnVisible, `[${modeName}] JS-only load button should be hidden when JS disabled`);
  } else {
    assert(res.state === 'fallback', `[${modeName}] Expected data-viewer-state=fallback, got ${res.state}`);
  }
  return res;
}

async function main() {
  const { baseUrl, outDir } = parseArgs(process.argv);
  fs.mkdirSync(outDir, { recursive: true });

  const results = [];
  const screenshots = {};

  const browser = await chromium.launch({
    headless: true,
    args: [
      '--no-sandbox',
      '--disable-dev-shm-usage',
      '--use-gl=angle',
      '--use-angle=swiftshader',
      '--enable-unsafe-swiftshader',
    ],
  });

  try {
    // 1. Responsive + Theme Matrix (light & dark across desktop 1440x900, mobile 390x844, 360x800)
    const matrix = [
      { name: 'desktop_1440_light', width: 1440, height: 900, colorScheme: 'light', shot: 'desktop_1440_light_normal.png', fullPage: true },
      { name: 'desktop_1440_dark', width: 1440, height: 900, colorScheme: 'dark', shot: 'desktop_1440_dark_hardware.png', fullPage: false, selector: '#hardware' },
      { name: 'mobile_390_light', width: 390, height: 844, colorScheme: 'light', shot: 'mobile_390_light_hardware.png', fullPage: false, selector: '#hardware' },
      { name: 'mobile_390_dark', width: 390, height: 844, colorScheme: 'dark', shot: null },
      { name: 'mobile_360_light', width: 360, height: 800, colorScheme: 'light', shot: 'mobile_360_light_hardware.png', fullPage: false, selector: '#hardware' },
    ];

    for (const cfg of matrix) {
      const ctx = await browser.newContext({
        viewport: { width: cfg.width, height: cfg.height },
        colorScheme: cfg.colorScheme,
      });
      const page = await ctx.newPage();
      const pageErrors = [];
      const consoleErrors = [];
      page.on('pageerror', (err) => pageErrors.push(String(err)));
      page.on('console', (msg) => {
        if (msg.type() === 'error') consoleErrors.push(msg.text());
      });

      await page.goto(baseUrl, { waitUntil: 'networkidle' });
      const metrics = await checkLayoutAndImages(page, cfg.name);

      // Verify click-to-load default: poster shown, zero iframe/WASM loaded before click
      const preClick = await page.evaluate(() => {
        const card = document.getElementById('tx101-viewer-card');
        return {
          state: card.getAttribute('data-viewer-state'),
          hasIframe: Boolean(card.querySelector('iframe')),
          loadBtnVisible: !document.getElementById('z-tx101-load-btn').hidden,
        };
      });
      assert(preClick.state === 'poster' && !preClick.hasIframe && preClick.loadBtnVisible, `[${cfg.name}] Click-to-load default violated`);
      assert(pageErrors.length === 0, `[${cfg.name}] Uncaught page errors: ${pageErrors.join('; ')}`);
      assert(consoleErrors.length === 0, `[${cfg.name}] Console errors: ${consoleErrors.join('; ')}`);

      if (cfg.shot) {
        const shotPath = path.join(outDir, cfg.shot);
        if (cfg.selector) {
          await captureCleanElement(page, cfg.selector, shotPath);
        } else {
          await page.screenshot({ path: shotPath, fullPage: cfg.fullPage });
        }
        screenshots[cfg.shot] = sha256File(shotPath);
      }

      results.push({ test: cfg.name, status: 'PASS', overflowPx: metrics.overflowPx, imgCount: metrics.imgs.length });
      await ctx.close();
    }

    // 2. Normal Live Click-to-Load TX-101 WASM Boot (1440x900)
    {
      const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: 'dark' });
      const page = await ctx.newPage();
      const pageErrors = [];
      const externalReqs = [];
      const origin = new URL(baseUrl).origin;
      page.on('pageerror', (err) => pageErrors.push(String(err)));
      page.on('request', (req) => {
        const u = req.url();
        if (u.startsWith('http://') || u.startsWith('https://')) {
          if (!u.startsWith(origin)) externalReqs.push(u);
        }
      });

      await page.goto(baseUrl, { waitUntil: 'networkidle' });
      await page.locator('#tx101-viewer-card').scrollIntoViewIfNeeded();
      await page.click('#z-tx101-load-btn');
      await page.waitForFunction(
        () => document.getElementById('tx101-viewer-card')?.getAttribute('data-viewer-state') === 'live',
        null,
        { timeout: 20000 }
      );
      await page.waitForTimeout(800);

      const liveCheck = await page.evaluate(() => {
        const card = document.getElementById('tx101-viewer-card');
        const iframe = card.querySelector('iframe');
        const canvas = iframe?.contentDocument?.querySelector('canvas');
        return {
          state: card.getAttribute('data-viewer-state'),
          canvasW: canvas ? canvas.width : 0,
          canvasH: canvas ? canvas.height : 0,
          resetVisible: !document.getElementById('z-tx101-reset-btn').hidden,
        };
      });

      assert(liveCheck.state === 'live', `[normal_wasm_boot] Expected live state, got ${liveCheck.state}`);
      assert(liveCheck.canvasW > 0 && liveCheck.canvasH > 0, `[normal_wasm_boot] Live WebGL canvas missing/empty (${liveCheck.canvasW}x${liveCheck.canvasH})`);
      assert(liveCheck.resetVisible, `[normal_wasm_boot] Return-to-still button not visible`);
      assert(pageErrors.length === 0, `[normal_wasm_boot] Uncaught page errors: ${pageErrors.join('; ')}`);
      assert(externalReqs.length === 0, `[normal_wasm_boot] Unexpected external runtime requests: ${externalReqs.join(', ')}`);

      const liveShot = path.join(outDir, 'desktop_1440_viewer_live.png');
      await captureCleanElement(page, '#tx101-viewer-card', liveShot);
      screenshots['desktop_1440_viewer_live.png'] = sha256File(liveShot);

      // Verify Return to still image restores clean poster state
      await page.click('#z-tx101-reset-btn');
      const afterReset = await page.evaluate(() => document.getElementById('tx101-viewer-card').getAttribute('data-viewer-state'));
      assert(afterReset === 'poster', `[normal_wasm_boot] Reset failed: ${afterReset}`);

      results.push({ test: 'normal_wasm_click_to_load', status: 'PASS', canvas: `${liveCheck.canvasW}x${liveCheck.canvasH}`, externalReqs: 0 });
      await ctx.close();
    }

    // 3. ALL 5 Mandatory Forced Degraded Modes
    // Mode 1: JavaScript disabled (<noscript>)
    {
      const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, javaScriptEnabled: false });
      const page = await ctx.newPage();
      await page.goto(baseUrl, { waitUntil: 'load' });
      await page.locator('#tx101-viewer-card').scrollIntoViewIfNeeded();
      const fb = await assertDegradedFallback(page, 'mode1_nojs', { jsDisabled: true });
      const shot = path.join(outDir, 'fallback_mode1_nojs.png');
      // javaScriptEnabled is false, so capture full card via direct scroll + screenshot
      await page.locator('#tx101-viewer-card').screenshot({ path: shot });
      screenshots['fallback_mode1_nojs.png'] = sha256File(shot);
      results.push({ test: 'mode1_nojs', status: 'PASS', poster: `${fb.posterNaturalWidth}x${fb.posterNaturalHeight}` });
      await ctx.close();
    }

    // Mode 2: WebGL forcibly disabled / stubbed null
    {
      const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
      await ctx.addInitScript(() => {
        const orig = HTMLCanvasElement.prototype.getContext;
        HTMLCanvasElement.prototype.getContext = function (type, ...rest) {
          if (String(type).toLowerCase().includes('webgl')) return null;
          return orig.call(this, type, ...rest);
        };
      });
      const page = await ctx.newPage();
      const pageErrors = [];
      page.on('pageerror', (err) => pageErrors.push(String(err)));
      await page.goto(baseUrl, { waitUntil: 'networkidle' });
      await page.locator('#tx101-viewer-card').scrollIntoViewIfNeeded();
      await page.click('#z-tx101-load-btn');
      const fb = await assertDegradedFallback(page, 'mode2_nowebgl');
      assert(fb.reason === 'no-webgl', `[mode2_nowebgl] Unexpected reason: ${fb.reason}`);
      assert(pageErrors.length === 0, `[mode2_nowebgl] Page errors: ${pageErrors.join('; ')}`);
      const shot = path.join(outDir, 'fallback_mode2_nowebgl.png');
      await captureCleanElement(page, '#tx101-viewer-card', shot);
      screenshots['fallback_mode2_nowebgl.png'] = sha256File(shot);
      results.push({ test: 'mode2_nowebgl', status: 'PASS', reason: fb.reason });
      await ctx.close();
    }

    // Mode 3: WebAssembly forcibly deleted / undefined
    {
      const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
      await ctx.addInitScript(() => {
        try {
          Object.defineProperty(window, 'WebAssembly', { value: undefined, configurable: true, writable: true });
        } catch (_e) {
          delete window.WebAssembly;
        }
      });
      const page = await ctx.newPage();
      const pageErrors = [];
      page.on('pageerror', (err) => pageErrors.push(String(err)));
      await page.goto(baseUrl, { waitUntil: 'networkidle' });
      await page.locator('#tx101-viewer-card').scrollIntoViewIfNeeded();
      await page.click('#z-tx101-load-btn');
      const fb = await assertDegradedFallback(page, 'mode3_nowasm');
      assert(fb.reason === 'no-webassembly', `[mode3_nowasm] Unexpected reason: ${fb.reason}`);
      assert(pageErrors.length === 0, `[mode3_nowasm] Page errors: ${pageErrors.join('; ')}`);
      const shot = path.join(outDir, 'fallback_mode3_nowasm.png');
      await captureCleanElement(page, '#tx101-viewer-card', shot);
      screenshots['fallback_mode3_nowasm.png'] = sha256File(shot);
      results.push({ test: 'mode3_nowasm', status: 'PASS', reason: fb.reason });
      await ctx.close();
    }

    // Mode 4: ES module / WASM bundle blocked (route.abort)
    {
      const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
      const page = await ctx.newPage();
      const pageErrors = [];
      page.on('pageerror', (err) => pageErrors.push(String(err)));
      await page.route('**/assets/tx101-viewer/**', (route) => route.abort('blockedbyclient'));
      await page.goto(baseUrl, { waitUntil: 'networkidle' });
      await page.locator('#tx101-viewer-card').scrollIntoViewIfNeeded();
      await page.click('#z-tx101-load-btn');
      await page.waitForFunction(
        () => document.getElementById('tx101-viewer-card')?.getAttribute('data-viewer-state') === 'fallback',
        null,
        { timeout: 10000 }
      );
      const fb = await assertDegradedFallback(page, 'mode4_blocked_bundle');
      assert(fb.reason === 'bundle-blocked', `[mode4_blocked_bundle] Unexpected reason: ${fb.reason}`);
      assert(pageErrors.length === 0, `[mode4_blocked_bundle] Page errors: ${pageErrors.join('; ')}`);
      const shot = path.join(outDir, 'fallback_mode4_blocked_bundle.png');
      await captureCleanElement(page, '#tx101-viewer-card', shot);
      screenshots['fallback_mode4_blocked_bundle.png'] = sha256File(shot);
      results.push({ test: 'mode4_blocked_bundle', status: 'PASS', reason: fb.reason, viewport: '390x844' });
      await ctx.close();
    }

    // Mode 5: Induced runtime throw inside viewer initialization
    {
      const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
      await ctx.addInitScript(() => {
        window.__ZK0_TX101_INJECT_INIT_ERROR__ = true;
      });
      const page = await ctx.newPage();
      const pageErrors = [];
      page.on('pageerror', (err) => pageErrors.push(String(err)));
      await page.goto(baseUrl, { waitUntil: 'networkidle' });
      await page.locator('#tx101-viewer-card').scrollIntoViewIfNeeded();
      await page.click('#z-tx101-load-btn');
      const fb = await assertDegradedFallback(page, 'mode5_runtime_throw');
      assert(fb.reason === 'runtime-error', `[mode5_runtime_throw] Unexpected reason: ${fb.reason}`);
      assert(pageErrors.length === 0, `[mode5_runtime_throw] Page errors: ${pageErrors.join('; ')}`);
      const shot = path.join(outDir, 'fallback_mode5_runtime_throw.png');
      await captureCleanElement(page, '#tx101-viewer-card', shot);
      screenshots['fallback_mode5_runtime_throw.png'] = sha256File(shot);
      results.push({ test: 'mode5_runtime_throw', status: 'PASS', reason: fb.reason });
      await ctx.close();
    }
  } finally {
    await browser.close();
  }

  const report = {
    verdict: 'PASS',
    total_tests: results.length,
    passed_tests: results.filter((r) => r.status === 'PASS').length,
    results,
    screenshots,
  };
  const reportPath = path.join(outDir, 'playwright_qc_report.json');
  fs.writeFileSync(reportPath, JSON.stringify(report, null, 2) + '\n');
  console.log(`PLAYWRIGHT_QC_PASS passed=${report.passed_tests}/${report.total_tests} report=${reportPath}`);
}

main().catch((err) => {
  console.error('PLAYWRIGHT_QC_FAIL:', err && err.stack ? err.stack : err);
  process.exit(1);
});
