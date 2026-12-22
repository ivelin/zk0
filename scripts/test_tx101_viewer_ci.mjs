#!/usr/bin/env node
/**
 * CI Playwright Verification Suite for TX-101 Interactive MuJoCo WASM Viewer
 *
 * Tests the BUILT static site (--site-dir, default ./_site) over a local HTTP
 * server serving application/wasm, exercising the critical-path branches of
 * website/assets/js/tx101-viewer-loader.js and the static/serving contracts.
 *
 * Usage:
 *   node scripts/test_tx101_viewer_ci.mjs --site-dir ./_site [--offline] [--report path.json]
 *
 * Exits non-zero on ANY failed assertion or if critical-path branch coverage < 80%.
 */
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.htm': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.mp4': 'video/mp4',
  '.ico': 'image/x-icon',
  '.txt': 'text/plain; charset=utf-8',
  '.xml': 'application/xml; charset=utf-8',
  '.webmanifest': 'application/manifest+json; charset=utf-8',
};

// Complete critical-path branch inventory of website/assets/js/tx101-viewer-loader.js
// plus explicit accounting of any uncovered defensive/unreachable branches.
const LOADER_BRANCH_CATALOG = [
  { id: 'B01_boot_set_idle', desc: 'Initial boot -> setIdle() poster state; zero WASM/iframe preloaded before click' },
  { id: 'B02_live_wasm_boot', desc: 'LIVE path: WebGL-capable Chromium click -> preflight -> iframe canvas -> setLive()' },
  { id: 'B03_reset_to_poster', desc: 'RESET path: live -> click Return to still image -> teardownIframe() + setIdle()' },
  { id: 'B04_no_webgl', desc: 'NO-WEBGL path: Chromium launched with WebGL disabled -> !hasWebGL() -> showFallback(no-webgl)' },
  { id: 'B04b_webgl1_only_rejected', desc: 'WEBGL1-ONLY path: WebGL2 unavailable while WebGL1 present -> !hasWebGL() -> showFallback(no-webgl) before WASM fetch' },
  { id: 'B05_no_wasm_api', desc: 'NO-WASM API path: WebAssembly unavailable -> !hasWebAssembly() -> showFallback(no-webassembly)' },
  { id: 'B06_no_wasm_blocked', desc: 'NO-WASM network path: .wasm request aborted -> preflightBundle reject -> showFallback(bundle-blocked)' },
  { id: 'B07_blocked_js_bundle', desc: 'BLOCKED-BUNDLE path: viewer JS request aborted -> preflightBundle reject -> showFallback(bundle-blocked)' },
  { id: 'B08_preflight_http_error', desc: 'Preflight non-2xx HTTP status (!res.ok) -> showFallback(bundle-blocked)' },
  { id: 'B09_runtime_error_init', desc: 'Init runtime throw -> outer catch -> showFallback(runtime-error)' },
  { id: 'B10_iframe_post_load_error', desc: 'Post-load iframe unhandledrejection -> attachFrameErrorTraps -> failSafe(runtime-error)' },
  { id: 'B10b_iframe_preload_error', desc: 'Pre-load iframe runtime error before window.load -> early attachFrameErrorTraps -> failSafe(runtime-error)' },
  { id: 'B11_load_timeout', desc: 'Iframe mounts without rendering canvas before data-timeout-ms -> activeTimeout -> failSafe(load-timeout)' },
  { id: 'B12_double_click_guard', desc: 'Re-entrant click while loading === true -> ignored; single iframe mount only' },
  {
    id: 'B13_iframe_element_error_event',
    desc: 'iframe.addEventListener("error") -> failSafe(bundle-blocked)',
    untestableReason: 'Chromium does not reliably dispatch an error event on same-origin <iframe> elements after preflightBundle already verified HTTP 200 on the viewer bundle.',
  },
  {
    id: 'B14_iframe_content_doc_security_error',
    desc: 'iframe.contentDocument SecurityError catch -> failSafe(runtime-error)',
    untestableReason: 'Defensive cross-origin catch unreachable because VIEWER_INDEX is strictly same-origin (/assets/tx101-viewer/index.html).',
  },
];

function parseArgs(argv) {
  const args = { siteDir: './_site', offline: false, report: '' };
  for (let i = 2; i < argv.length; i += 1) {
    if (argv[i] === '--site-dir' && argv[i + 1]) args.siteDir = argv[++i];
    else if (argv[i] === '--offline') args.offline = true;
    else if (argv[i] === '--report' && argv[i + 1]) args.report = argv[++i];
    else throw new Error(`Unknown argument: ${argv[i]}`);
  }
  return args;
}

function assert(cond, msg) {
  if (!cond) throw new Error(`ASSERTION_FAILED: ${msg}`);
}

function startStaticServer(siteDir) {
  const absRoot = path.resolve(siteDir);
  assert(fs.existsSync(path.join(absRoot, 'index.html')), `Built site missing index.html at ${absRoot}`);

  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      try {
        const reqUrl = new URL(req.url || '/', 'http://127.0.0.1');
        const decodedPath = decodeURIComponent(reqUrl.pathname);
        const relPath = decodedPath.replace(/^\/+/, '');
        let filePath = path.resolve(absRoot, relPath);

        if (!filePath.startsWith(absRoot)) {
          res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
          res.end('Forbidden');
          return;
        }
        if (fs.existsSync(filePath) && fs.statSync(filePath).isDirectory()) {
          filePath = path.join(filePath, 'index.html');
        }
        if (!fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
          res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
          res.end('Not Found');
          return;
        }
        const ext = path.extname(filePath).toLowerCase();
        const mime = MIME_TYPES[ext] || 'application/octet-stream';
        const data = fs.readFileSync(filePath);
        res.writeHead(200, {
          'Content-Type': mime,
          'Content-Length': String(data.byteLength),
          'Cache-Control': 'no-cache',
        });
        if (req.method === 'HEAD') {
          res.end();
        } else {
          res.end(data);
        }
      } catch (err) {
        res.writeHead(500, { 'Content-Type': 'text/plain; charset=utf-8' });
        res.end(String(err));
      }
    });
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, baseUrl: `http://127.0.0.1:${addr.port}/`, absRoot });
    });
  });
}

async function checkExternalUrlResolves(url) {
  let lastStatus = 'no-response';
  for (let attempt = 1; attempt <= 2; attempt += 1) {
    try {
      let res = await fetch(url, {
        method: 'HEAD',
        redirect: 'follow',
        headers: { 'User-Agent': 'zk0-viewer-ci/1.0' },
        signal: AbortSignal.timeout(15000),
      });
      if (res.status === 405 || res.status === 403) {
        res = await fetch(url, {
          method: 'GET',
          redirect: 'follow',
          headers: { 'User-Agent': 'zk0-viewer-ci/1.0' },
          signal: AbortSignal.timeout(15000),
        });
      }
      lastStatus = res.status;
      if (res.status >= 200 && res.status < 400) return res.status;
    } catch (err) {
      lastStatus = String(err && err.message ? err.message : err);
    }
  }
  throw new Error(`External fallback link did not resolve: ${url} (status=${lastStatus})`);
}

async function readFallbackState(page) {
  return page.evaluate(() => {
    const card = document.getElementById('tx101-viewer-card');
    const poster = card.querySelector('.z-tx-poster');
    const posterWrap = card.querySelector('.z-tx-poster-wrap');
    const posterRect = poster.getBoundingClientRect();
    const mount = card.querySelector('.z-tx-mount');
    const statusEl = document.getElementById('z-tx101-status');
    const fb = document.getElementById('z-tx101-fallback');
    const fbDetail = document.getElementById('z-tx101-fallback-detail');
    const loadBtn = document.getElementById('z-tx101-load-btn');
    const resetBtn = document.getElementById('z-tx101-reset-btn');
    const fbStyle = fb ? window.getComputedStyle(fb) : null;
    const fbRect = fb ? fb.getBoundingClientRect() : { height: 0 };
    const statusVisible = Boolean(
      statusEl &&
        !statusEl.hidden &&
        window.getComputedStyle(statusEl).display !== 'none' &&
        statusEl.textContent.trim().length > 0
    );
    const links = fb
      ? Array.from(fb.querySelectorAll('a[href]')).map((a) => ({
          href: a.getAttribute('href'),
          text: a.textContent.trim(),
        }))
      : [];

    return {
      state: card.getAttribute('data-viewer-state'),
      reason: card.getAttribute('data-fallback-reason'),
      posterVisible: !posterWrap.hidden && posterRect.width > 100 && posterRect.height > 50,
      posterNaturalWidth: poster.naturalWidth,
      posterNaturalHeight: poster.naturalHeight,
      hasIframe: Boolean(card.querySelector('iframe')),
      hasCanvas: Boolean(card.querySelector('canvas')),
      mountVisible: Boolean(mount && !mount.hidden),
      statusVisible,
      loadBtnHidden: Boolean(loadBtn && loadBtn.hidden),
      resetBtnHidden: Boolean(!resetBtn || resetBtn.hidden),
      fallbackVisible: Boolean(fb && !fb.hidden && fbStyle.display !== 'none' && fbRect.height > 10),
      fallbackText: fb ? fb.textContent.trim() : '',
      fallbackDetail: fbDetail ? fbDetail.textContent.trim() : '',
      links,
    };
  });
}

function assertCleanFallback(fb, testName, expectedReason) {
  assert(fb.state === 'fallback', `[${testName}] Expected data-viewer-state="fallback", got ${fb.state}`);
  assert(
    fb.reason === expectedReason,
    `[${testName}] Expected data-fallback-reason="${expectedReason}", got ${fb.reason}`
  );
  assert(fb.fallbackVisible, `[${testName}] Fallback banner is not visible`);
  assert(fb.posterVisible && fb.posterNaturalWidth > 0, `[${testName}] Static poster image not visible`);
  assert(!fb.hasIframe && !fb.hasCanvas && !fb.mountVisible, `[${testName}] Blank canvas/iframe leaked into fallback`);
  assert(!fb.statusVisible, `[${testName}] Hung loading status/spinner still visible in fallback`);
  assert(fb.loadBtnHidden && fb.resetBtnHidden, `[${testName}] Action buttons not cleanly hidden in fallback`);
}

async function main() {
  const suiteStartMs = Date.now();
  const { siteDir, offline, report: reportOutPath } = parseArgs(process.argv);
  const { server, baseUrl, absRoot } = await startStaticServer(siteDir);
  const origin = new URL(baseUrl).origin;

  const testResults = [];
  const coveredBranches = new Map();

  function markCovered(branchIds, testName) {
    for (const id of branchIds) {
      if (!coveredBranches.has(id)) coveredBranches.set(id, []);
      coveredBranches.get(id).push(testName);
    }
  }

  async function runTest(name, branchIds, fn) {
    const t0 = Date.now();
    const detail = await fn();
    const durationMs = Date.now() - t0;
    markCovered(branchIds, name);
    testResults.push({ name, status: 'PASS', duration_ms: durationMs, branches: branchIds, detail: detail || {} });
    console.log(`PASS  ${name} (${durationMs} ms)`);
  }

  let webglBrowser = null;
  let noWebglBrowser = null;

  try {
    // -------------------------------------------------------------------------
    // Contract 5: ASSET CONTRACT (HTTP 200, application/wasm, referenced paths)
    // -------------------------------------------------------------------------
    await runTest('asset_serving_contract', [], async () => {
      const indexHtml = fs.readFileSync(path.join(absRoot, 'index.html'), 'utf-8');
      const loaderJs = fs.readFileSync(path.join(absRoot, 'assets/js/tx101-viewer-loader.js'), 'utf-8');
      const viewerHtml = fs.readFileSync(path.join(absRoot, 'assets/tx101-viewer/index.html'), 'utf-8');

      // Extract referenced loader script & hardware images from built index.html
      assert(
        indexHtml.includes('/assets/js/tx101-viewer-loader.js'),
        'Built index.html does not reference /assets/js/tx101-viewer-loader.js'
      );
      const imgMatches = [...indexHtml.matchAll(/src=["'](\/assets\/images\/tx101-rc2-[^"']+)["']/g)].map((m) => m[1]);
      assert(imgMatches.length >= 2, `Expected >=2 TX-101 images in index.html, found ${imgMatches.length}`);

      // Extract VIEWER_INDEX, VIEWER_JS, VIEWER_WASM constants directly from loader JS
      const loaderUrls = {};
      for (const key of ['VIEWER_INDEX', 'VIEWER_JS', 'VIEWER_WASM']) {
        const m = loaderJs.match(new RegExp(`var\\s+${key}\\s*=\\s*['"]([^'"]+)['"]`));
        assert(m && m[1], `Could not locate ${key} constant in tx101-viewer-loader.js`);
        loaderUrls[key] = m[1];
      }

      // Extract assets referenced by viewer's own index.html
      const viewerSubRefs = [...viewerHtml.matchAll(/(?:href|src)=["'](\.\/assets\/[^"']+)["']/g)].map(
        (m) => `/assets/tx101-viewer/${m[1].replace(/^\.\//, '')}`
      );
      assert(viewerSubRefs.length >= 2, `Expected CSS+JS refs inside tx101-viewer/index.html, found ${viewerSubRefs.length}`);

      const requiredAssets = Array.from(
        new Set([
          '/assets/js/tx101-viewer-loader.js',
          loaderUrls.VIEWER_INDEX,
          loaderUrls.VIEWER_JS,
          loaderUrls.VIEWER_WASM,
          ...viewerSubRefs,
          ...imgMatches,
        ])
      );

      const checked = {};
      for (const assetPath of requiredAssets) {
        const res = await fetch(new URL(assetPath, baseUrl));
        assert(res.status === 200, `Asset ${assetPath} returned HTTP ${res.status}`);
        const buf = new Uint8Array(await res.arrayBuffer());
        assert(buf.byteLength > 0, `Asset ${assetPath} returned empty body`);
        const ct = (res.headers.get('content-type') || '').toLowerCase();

        if (assetPath.endsWith('.wasm')) {
          assert(
            ct.includes('application/wasm'),
            `WASM asset ${assetPath} Content-Type must be application/wasm, got ${ct}`
          );
          assert(buf.byteLength > 1_000_000, `WASM asset unexpectedly small: ${buf.byteLength} B`);
          // Verify real WebAssembly binary magic header: \0asm (0x00 0x61 0x73 0x6d)
          assert(
            buf[0] === 0x00 && buf[1] === 0x61 && buf[2] === 0x73 && buf[3] === 0x6d,
            `WASM asset ${assetPath} failed binary magic-header check`
          );
        } else if (assetPath.endsWith('.js')) {
          assert(ct.includes('javascript'), `JS asset ${assetPath} unexpected Content-Type: ${ct}`);
        } else if (assetPath.endsWith('.css')) {
          assert(ct.includes('text/css'), `CSS asset ${assetPath} unexpected Content-Type: ${ct}`);
        } else if (assetPath.endsWith('.png')) {
          assert(ct.includes('image/png'), `PNG asset ${assetPath} unexpected Content-Type: ${ct}`);
        }
        checked[assetPath] = { status: res.status, contentType: ct, bytes: buf.byteLength };
      }

      return { assets_verified: Object.keys(checked).length, wasm_bytes: checked[loaderUrls.VIEWER_WASM].bytes };
    });

    // Launch WebGL-capable Chromium (matching manual SwiftShader verification)
    webglBrowser = await chromium.launch({
      headless: true,
      args: [
        '--no-sandbox',
        '--disable-dev-shm-usage',
        '--use-gl=angle',
        '--use-angle=swiftshader',
        '--enable-unsafe-swiftshader',
      ],
    });

    // -------------------------------------------------------------------------
    // Contract 6: STATIC / NO-JS CONTRACT (image, links, disclosure without JS)
    // -------------------------------------------------------------------------
    await runTest('static_nojs_contract', [], async () => {
      const ctx = await webglBrowser.newContext({ viewport: { width: 1440, height: 900 }, javaScriptEnabled: false });
      try {
        const page = await ctx.newPage();
        await page.goto(baseUrl, { waitUntil: 'load' });
        await page.locator('#tx101-viewer-card').scrollIntoViewIfNeeded();

        const noJs = await page.evaluate(() => {
          const card = document.getElementById('tx101-viewer-card');
          const section = document.getElementById('hardware');
          const poster = card.querySelector('.z-tx-poster');
          const posterRect = poster.getBoundingClientRect();
          const loadBtn = document.getElementById('z-tx101-load-btn');
          const loadBtnVisible =
            loadBtn && window.getComputedStyle(loadBtn).display !== 'none' && !loadBtn.hidden;
          const nsFallback = card.querySelector('noscript .z-tx-fallback');
          const nsStyle = nsFallback ? window.getComputedStyle(nsFallback) : null;
          const nsRect = nsFallback ? nsFallback.getBoundingClientRect() : { height: 0 };
          const nsLinks = nsFallback
            ? Array.from(nsFallback.querySelectorAll('a[href]')).map((a) => a.getAttribute('href'))
            : [];
          const hiddenFallbackLinks = Array.from(
            document.querySelectorAll('#z-tx101-fallback a[href]')
          ).map((a) => a.getAttribute('href'));
          const sectionText = section ? section.textContent : '';
          return {
            posterVisible: posterRect.width > 100 && posterRect.height > 50,
            posterNaturalWidth: poster.naturalWidth,
            loadBtnVisible,
            nsFallbackVisible: Boolean(nsFallback && nsStyle.display !== 'none' && nsRect.height > 10),
            nsFallbackText: nsFallback ? nsFallback.textContent.trim() : '',
            nsLinks,
            hiddenFallbackLinks,
            sectionText,
          };
        });

        assert(noJs.posterVisible && noJs.posterNaturalWidth > 0, 'Static poster image not rendered with JS disabled');
        assert(!noJs.loadBtnVisible, 'JS-only load button must be hidden when JS is disabled');
        assert(noJs.nsFallbackVisible, '<noscript> fallback block not rendered when JS is disabled');
        assert(
          noJs.nsLinks.some((u) => u.includes('github.com/zk0bot/tx-101')),
          `Missing tx-101 repo link in <noscript>: ${JSON.stringify(noJs.nsLinks)}`
        );
        assert(
          noJs.nsLinks.some((u) => u.includes('huggingface.co/datasets/zk0bot/tx-101-media')),
          `Missing HF media link in <noscript>: ${JSON.stringify(noJs.nsLinks)}`
        );
        assert(
          noJs.hiddenFallbackLinks.some((u) => u.includes('BOM.md')),
          `Missing BOM.md link in static #z-tx101-fallback markup: ${JSON.stringify(noJs.hiddenFallbackLinks)}`
        );
        const lower = noJs.sectionText.toLowerCase();
        assert(lower.includes('not a built or shipping robot'), 'Missing static disclosure: not a built or shipping robot');
        assert(lower.includes('design release candidate'), 'Missing static disclosure: design release candidate');
        assert(lower.includes('simulation only'), 'Missing static disclosure: simulation only');
        assert(lower.includes('g2') && lower.includes('g15'), 'Missing static disclosure: open bench gates G2-G15');

        return {
          poster: `${noJs.posterNaturalWidth}px`,
          noscript_links: noJs.nsLinks.length,
          static_fallback_links: noJs.hiddenFallbackLinks.length,
        };
      } finally {
        await ctx.close();
      }
    });

    // -------------------------------------------------------------------------
    // Path 1: LIVE PATH + Boot setIdle + Reset-to-Poster (B01, B02, B03)
    // -------------------------------------------------------------------------
    await runTest('live_click_to_load_and_reset', ['B01_boot_set_idle', 'B02_live_wasm_boot', 'B03_reset_to_poster'], async () => {
      const ctx = await webglBrowser.newContext({ viewport: { width: 1440, height: 900 } });
      try {
        const page = await ctx.newPage();
        const pageErrors = [];
        const externalReqs = [];
        const preClickViewerReqs = [];
        let clicked = false;

        page.on('pageerror', (err) => pageErrors.push(String(err)));
        page.on('request', (req) => {
          const u = req.url();
          if ((u.startsWith('http://') || u.startsWith('https://')) && !u.startsWith(origin)) {
            externalReqs.push(u);
          }
          if (!clicked && u.includes('/assets/tx101-viewer/')) {
            preClickViewerReqs.push(u);
          }
        });

        await page.goto(baseUrl, { waitUntil: 'networkidle' });
        await page.locator('#tx101-viewer-card').scrollIntoViewIfNeeded();

        // B01: Verify initial click-to-load idle poster state
        const preClick = await page.evaluate(() => {
          const card = document.getElementById('tx101-viewer-card');
          const poster = card.querySelector('.z-tx-poster');
          const fb = document.getElementById('z-tx101-fallback');
          const loadBtn = document.getElementById('z-tx101-load-btn');
          const resetBtn = document.getElementById('z-tx101-reset-btn');
          return {
            state: card.getAttribute('data-viewer-state'),
            hasIframe: Boolean(card.querySelector('iframe')),
            posterNaturalWidth: poster.naturalWidth,
            fallbackHidden: Boolean(fb.hidden),
            loadBtnVisible: !loadBtn.hidden && !loadBtn.disabled,
            resetBtnHidden: Boolean(resetBtn.hidden),
          };
        });
        assert(preClick.state === 'poster', `Expected initial state="poster", got ${preClick.state}`);
        assert(!preClick.hasIframe, 'Iframe must not exist before user click');
        assert(preClickViewerReqs.length === 0, `Viewer assets fetched before click: ${preClickViewerReqs.join(', ')}`);
        assert(preClick.posterNaturalWidth > 0, 'Initial poster failed to load');
        assert(preClick.fallbackHidden && preClick.loadBtnVisible && preClick.resetBtnHidden, 'Initial idle controls invalid');

        // B02: Click load -> live state with rendered WebGL canvas
        clicked = true;
        await page.click('#z-tx101-load-btn');
        await page.waitForFunction(
          () => document.getElementById('tx101-viewer-card')?.getAttribute('data-viewer-state') === 'live',
          null,
          { timeout: 25000 }
        );
        await page.waitForTimeout(400);

        const live = await page.evaluate(() => {
          const card = document.getElementById('tx101-viewer-card');
          const iframe = card.querySelector('iframe');
          const canvas = iframe?.contentDocument?.querySelector('canvas');
          const rect = canvas ? canvas.getBoundingClientRect() : { width: 0, height: 0 };
          const fb = document.getElementById('z-tx101-fallback');
          const statusEl = document.getElementById('z-tx101-status');
          const posterWrap = card.querySelector('.z-tx-poster-wrap');
          const resetBtn = document.getElementById('z-tx101-reset-btn');
          return {
            state: card.getAttribute('data-viewer-state'),
            reason: card.getAttribute('data-fallback-reason'),
            fallbackHidden: Boolean(fb.hidden),
            posterHidden: Boolean(posterWrap.hidden),
            statusHidden: Boolean(statusEl.hidden),
            resetVisible: !resetBtn.hidden,
            canvasW: canvas ? canvas.width : 0,
            canvasH: canvas ? canvas.height : 0,
            rectW: Math.round(rect.width),
            rectH: Math.round(rect.height),
          };
        });
        assert(live.state === 'live' && !live.reason, `Expected live state with no fallback reason, got ${JSON.stringify(live)}`);
        assert(live.fallbackHidden && live.posterHidden && live.statusHidden && live.resetVisible, `Live DOM flags invalid: ${JSON.stringify(live)}`);
        assert(live.canvasW > 0 && live.canvasH > 0 && live.rectW > 0 && live.rectH > 0, `Live canvas empty: ${JSON.stringify(live)}`);
        assert(pageErrors.length === 0, `Uncaught page errors during live boot: ${pageErrors.join('; ')}`);
        assert(externalReqs.length === 0, `Unexpected external requests during live boot: ${externalReqs.join(', ')}`);

        // B03: Reset button restores clean poster state and tears down iframe
        // Trigger native button click without starving behind SwiftShader's continuous rAF loop
        await page.evaluate(() => {
          const btn = document.getElementById('z-tx101-reset-btn');
          if (!btn || btn.hidden || btn.disabled) {
            throw new Error('Reset button not interactive');
          }
          btn.click();
        });
        const afterReset = await page.evaluate(() => {
          const card = document.getElementById('tx101-viewer-card');
          return {
            state: card.getAttribute('data-viewer-state'),
            hasIframe: Boolean(card.querySelector('iframe')),
            posterVisible: !card.querySelector('.z-tx-poster-wrap').hidden,
            loadBtnVisible: !document.getElementById('z-tx101-load-btn').hidden,
            resetBtnHidden: document.getElementById('z-tx101-reset-btn').hidden,
          };
        });
        assert(
          afterReset.state === 'poster' && !afterReset.hasIframe && afterReset.posterVisible && afterReset.loadBtnVisible && afterReset.resetBtnHidden,
          `Reset-to-poster failed: ${JSON.stringify(afterReset)}`
        );

        return { canvas: `${live.canvasW}x${live.canvasH}`, external_requests: 0 };
      } finally {
        await ctx.close();
      }
    });

    // -------------------------------------------------------------------------
    // Path 2: NO-WEBGL PATH (REAL Chromium launched with WebGL disabled) (B04)
    // -------------------------------------------------------------------------
    noWebglBrowser = await chromium.launch({
      headless: true,
      args: [
        '--no-sandbox',
        '--disable-dev-shm-usage',
        '--disable-webgl',
        '--disable-webgl2',
        '--disable-3d-apis',
        '--disable-gpu',
        '--disable-software-rasterizer',
      ],
    });

    await runTest('no_webgl_browser_disabled', ['B04_no_webgl'], async () => {
      const ctx = await noWebglBrowser.newContext({ viewport: { width: 1440, height: 900 } });
      try {
        const page = await ctx.newPage();
        const pageErrors = [];
        const wasmReqs = [];
        page.on('pageerror', (err) => pageErrors.push(String(err)));
        page.on('request', (req) => {
          if (req.url().includes('/assets/tx101-viewer/')) wasmReqs.push(req.url());
        });

        await page.goto(baseUrl, { waitUntil: 'networkidle' });

        // Confirm WebGL is genuinely disabled at the browser process level (no JS stub)
        const nativeGl = await page.evaluate(() => {
          const c = document.createElement('canvas');
          return {
            webgl2: Boolean(c.getContext('webgl2')),
            webgl: Boolean(c.getContext('webgl')),
            exp: Boolean(c.getContext('experimental-webgl')),
          };
        });
        assert(
          !nativeGl.webgl2 && !nativeGl.webgl && !nativeGl.exp,
          `Expected browser-level WebGL disabled, but context was available: ${JSON.stringify(nativeGl)}`
        );

        await page.locator('#tx101-viewer-card').scrollIntoViewIfNeeded();
        await page.click('#z-tx101-load-btn');
        const fb = await readFallbackState(page);
        assertCleanFallback(fb, 'no_webgl_browser_disabled', 'no-webgl');
        assert(fb.fallbackDetail.toLowerCase().includes('webgl'), `Expected WebGL detail copy, got: ${fb.fallbackDetail}`);
        assert(wasmReqs.length === 0, `NO-WEBGL must fail closed before fetching viewer assets, saw: ${wasmReqs.join(', ')}`);
        assert(pageErrors.length === 0, `Page errors in NO-WEBGL mode: ${pageErrors.join('; ')}`);

        // Verify repo, BOM, and media links are present in fallback AND resolve
        const hrefs = fb.links.map((l) => l.href);
        const repoUrl = hrefs.find((u) => u.includes('github.com/zk0bot/tx-101/releases/tag/'));
        const bomUrl = hrefs.find((u) => u.includes('github.com/zk0bot/tx-101/') && u.includes('BOM.md'));
        const mediaUrl = hrefs.find((u) => u.includes('huggingface.co/datasets/zk0bot/tx-101-media'));
        assert(repoUrl, `Missing repository link in fallback: ${JSON.stringify(hrefs)}`);
        assert(bomUrl, `Missing BOM link in fallback: ${JSON.stringify(hrefs)}`);
        assert(mediaUrl, `Missing media link in fallback: ${JSON.stringify(hrefs)}`);

        const linkStatuses = {};
        if (!offline) {
          for (const u of [repoUrl, bomUrl, mediaUrl]) {
            linkStatuses[u] = await checkExternalUrlResolves(u);
          }
        }
        return { reason: fb.reason, wasm_fetches: 0, links_checked: linkStatuses };
      } finally {
        await ctx.close();
      }
    });

    // -------------------------------------------------------------------------
    // Path 2b: WEBGL1-ONLY REJECTED (WebGL2 null, WebGL1 present) (B04b)
    // -------------------------------------------------------------------------
    await runTest('webgl1_only_rejected', ['B04b_webgl1_only_rejected'], async () => {
      const ctx = await webglBrowser.newContext({ viewport: { width: 1440, height: 900 } });
      try {
        await ctx.addInitScript(() => {
          const orig = HTMLCanvasElement.prototype.getContext;
          HTMLCanvasElement.prototype.getContext = function (type, ...rest) {
            if (type === 'webgl2') return null;
            if (type === 'webgl' || type === 'experimental-webgl') {
              return { getExtension: () => null };
            }
            return orig.call(this, type, ...rest);
          };
        });
        const page = await ctx.newPage();
        const pageErrors = [];
        const wasmReqs = [];
        page.on('pageerror', (err) => pageErrors.push(String(err)));
        page.on('request', (req) => {
          if (req.url().includes('/assets/tx101-viewer/')) wasmReqs.push(req.url());
        });

        await page.goto(baseUrl, { waitUntil: 'networkidle' });
        await page.locator('#tx101-viewer-card').scrollIntoViewIfNeeded();
        await page.click('#z-tx101-load-btn');
        const fb = await readFallbackState(page);
        assertCleanFallback(fb, 'webgl1_only_rejected', 'no-webgl');
        assert(fb.fallbackDetail.includes('WebGL 2'), `Expected WebGL 2 recovery guidance, got: ${fb.fallbackDetail}`);
        assert(wasmReqs.length === 0, `WebGL1-only must fail closed before fetching WASM, saw: ${wasmReqs.join(', ')}`);
        assert(pageErrors.length === 0, `Page errors in WebGL1-only mode: ${pageErrors.join('; ')}`);
        return { reason: fb.reason, wasm_fetches: 0 };
      } finally {
        await ctx.close();
      }
    });

    // -------------------------------------------------------------------------
    // Path 3a: NO-WASM API UNAVAILABLE (B05)
    // -------------------------------------------------------------------------
    await runTest('no_wasm_api_unavailable', ['B05_no_wasm_api'], async () => {
      const ctx = await webglBrowser.newContext({ viewport: { width: 1440, height: 900 } });
      try {
        await ctx.addInitScript(() => {
          try {
            Object.defineProperty(window, 'WebAssembly', { value: undefined, configurable: true, writable: true });
          } catch (_e) {
            delete window.WebAssembly;
          }
        });
        const page = await ctx.newPage();
        const pageErrors = [];
        const wasmReqs = [];
        page.on('pageerror', (err) => pageErrors.push(String(err)));
        page.on('request', (req) => {
          if (req.url().includes('/assets/tx101-viewer/')) wasmReqs.push(req.url());
        });

        await page.goto(baseUrl, { waitUntil: 'networkidle' });
        await page.locator('#tx101-viewer-card').scrollIntoViewIfNeeded();
        await page.click('#z-tx101-load-btn');
        const fb = await readFallbackState(page);
        assertCleanFallback(fb, 'no_wasm_api_unavailable', 'no-webassembly');
        assert(fb.fallbackDetail.toLowerCase().includes('webassembly'), `Unexpected detail: ${fb.fallbackDetail}`);
        assert(wasmReqs.length === 0, `Expected 0 viewer fetches when WebAssembly absent, saw: ${wasmReqs.join(', ')}`);
        assert(pageErrors.length === 0, `Page errors: ${pageErrors.join('; ')}`);
        return { reason: fb.reason, detail: fb.fallbackDetail };
      } finally {
        await ctx.close();
      }
    });

    // -------------------------------------------------------------------------
    // Path 3b: NO-WASM (.wasm HTTP request ONLY blocked; JS allowed) (B06)
    // -------------------------------------------------------------------------
    await runTest('no_wasm_request_blocked', ['B06_no_wasm_blocked'], async () => {
      const ctx = await webglBrowser.newContext({ viewport: { width: 1440, height: 900 } });
      try {
        const page = await ctx.newPage();
        const pageErrors = [];
        let wasmAborted = 0;
        let jsRequested = 0;
        let jsFailed = 0;
        page.on('pageerror', (err) => pageErrors.push(String(err)));
        page.on('request', (req) => {
          if (req.url().includes('/assets/tx101-viewer/assets/') && req.url().endsWith('.js')) {
            jsRequested += 1;
          }
        });
        page.on('requestfailed', (req) => {
          if (req.url().includes('/assets/tx101-viewer/assets/') && req.url().endsWith('.js')) {
            jsFailed += 1;
          }
        });
        await page.route('**/*.wasm', (route) => {
          wasmAborted += 1;
          return route.abort('blockedbyclient');
        });

        await page.goto(baseUrl, { waitUntil: 'networkidle' });
        await page.locator('#tx101-viewer-card').scrollIntoViewIfNeeded();
        await page.click('#z-tx101-load-btn');
        await page.waitForFunction(
          () => document.getElementById('tx101-viewer-card')?.getAttribute('data-viewer-state') === 'fallback',
          null,
          { timeout: 10000 }
        );
        const fb = await readFallbackState(page);
        assertCleanFallback(fb, 'no_wasm_request_blocked', 'bundle-blocked');
        assert(wasmAborted >= 1, 'Expected .wasm request to be intercepted and aborted');
        assert(jsRequested >= 1 && jsFailed === 0, `Expected viewer JS request to remain unblocked (requested=${jsRequested}, failed=${jsFailed})`);
        assert(
          fb.fallbackDetail.toLowerCase().includes('webassembly'),
          `Expected WebAssembly explanation in detail, got: ${fb.fallbackDetail}`
        );
        assert(pageErrors.length === 0, `Page errors: ${pageErrors.join('; ')}`);
        return { reason: fb.reason, wasm_aborted: wasmAborted, js_requested: jsRequested };
      } finally {
        await ctx.close();
      }
    });

    // -------------------------------------------------------------------------
    // Path 4: BLOCKED-BUNDLE (viewer JS ONLY blocked; .wasm allowed) (B07)
    // -------------------------------------------------------------------------
    await runTest('blocked_js_bundle', ['B07_blocked_js_bundle'], async () => {
      const ctx = await webglBrowser.newContext({ viewport: { width: 390, height: 844 } });
      try {
        const page = await ctx.newPage();
        const pageErrors = [];
        let jsAborted = 0;
        page.on('pageerror', (err) => pageErrors.push(String(err)));
        await page.route('**/assets/tx101-viewer/assets/*.js', (route) => {
          jsAborted += 1;
          return route.abort('blockedbyclient');
        });

        await page.goto(baseUrl, { waitUntil: 'networkidle' });
        await page.locator('#tx101-viewer-card').scrollIntoViewIfNeeded();
        await page.click('#z-tx101-load-btn');
        await page.waitForFunction(
          () => document.getElementById('tx101-viewer-card')?.getAttribute('data-viewer-state') === 'fallback',
          null,
          { timeout: 10000 }
        );
        const fb = await readFallbackState(page);
        assertCleanFallback(fb, 'blocked_js_bundle', 'bundle-blocked');
        assert(jsAborted >= 1, 'Expected viewer JS bundle request to be intercepted and aborted');
        assert(pageErrors.length === 0, `Page errors: ${pageErrors.join('; ')}`);
        return { reason: fb.reason, js_aborted: jsAborted };
      } finally {
        await ctx.close();
      }
    });

    // -------------------------------------------------------------------------
    // Branch B08: Preflight HTTP 404 (!res.ok) fails closed
    // -------------------------------------------------------------------------
    await runTest('preflight_http_error', ['B08_preflight_http_error'], async () => {
      const ctx = await webglBrowser.newContext({ viewport: { width: 1440, height: 900 } });
      try {
        const page = await ctx.newPage();
        const pageErrors = [];
        page.on('pageerror', (err) => pageErrors.push(String(err)));
        await page.route('**/*.wasm', (route) =>
          route.fulfill({ status: 404, contentType: 'text/plain', body: 'Not Found' })
        );

        await page.goto(baseUrl, { waitUntil: 'networkidle' });
        await page.locator('#tx101-viewer-card').scrollIntoViewIfNeeded();
        await page.click('#z-tx101-load-btn');
        await page.waitForFunction(
          () => document.getElementById('tx101-viewer-card')?.getAttribute('data-viewer-state') === 'fallback',
          null,
          { timeout: 10000 }
        );
        const fb = await readFallbackState(page);
        assertCleanFallback(fb, 'preflight_http_error', 'bundle-blocked');
        assert(pageErrors.length === 0, `Page errors: ${pageErrors.join('; ')}`);
        return { reason: fb.reason };
      } finally {
        await ctx.close();
      }
    });

    // -------------------------------------------------------------------------
    // Branch B09: Runtime error during init -> runtime-error fallback
    // -------------------------------------------------------------------------
    await runTest('runtime_error_init_throw', ['B09_runtime_error_init'], async () => {
      const ctx = await webglBrowser.newContext({ viewport: { width: 1440, height: 900 } });
      try {
        await ctx.addInitScript(() => {
          window.__ZK0_TX101_INJECT_INIT_ERROR__ = true;
        });
        const page = await ctx.newPage();
        const pageErrors = [];
        page.on('pageerror', (err) => pageErrors.push(String(err)));

        await page.goto(baseUrl, { waitUntil: 'networkidle' });
        await page.locator('#tx101-viewer-card').scrollIntoViewIfNeeded();
        await page.click('#z-tx101-load-btn');
        const fb = await readFallbackState(page);
        assertCleanFallback(fb, 'runtime_error_init_throw', 'runtime-error');
        assert(pageErrors.length === 0, `Uncaught pageerror escaped init catch: ${pageErrors.join('; ')}`);
        return { reason: fb.reason };
      } finally {
        await ctx.close();
      }
    });

    // -------------------------------------------------------------------------
    // Branch B10: Post-load iframe unhandledrejection trap -> runtime-error
    // -------------------------------------------------------------------------
    await runTest('iframe_post_load_runtime_error', ['B10_iframe_post_load_error'], async () => {
      const ctx = await webglBrowser.newContext({ viewport: { width: 1440, height: 900 } });
      try {
        const page = await ctx.newPage();
        await page.route('**/assets/tx101-viewer/index.html', (route) =>
          route.fulfill({
            status: 200,
            contentType: 'text/html; charset=utf-8',
            body: '<!doctype html><html><body><div id="root"></div><script>window.addEventListener("load", function () { setTimeout(function () { Promise.reject(new Error("synthetic iframe rejection")); }, 120); });</script></body></html>',
          })
        );

        await page.goto(baseUrl, { waitUntil: 'networkidle' });
        await page.locator('#tx101-viewer-card').scrollIntoViewIfNeeded();
        await page.click('#z-tx101-load-btn');
        await page.waitForFunction(
          () => document.getElementById('tx101-viewer-card')?.getAttribute('data-viewer-state') === 'fallback',
          null,
          { timeout: 10000 }
        );
        const fb = await readFallbackState(page);
        assertCleanFallback(fb, 'iframe_post_load_runtime_error', 'runtime-error');
        return { reason: fb.reason, detail: fb.fallbackDetail };
      } finally {
        await ctx.close();
      }
    });

    // -------------------------------------------------------------------------
    // Branch B10b: Pre-load iframe runtime error trapped BEFORE window.load
    // -------------------------------------------------------------------------
    await runTest('iframe_preload_runtime_error', ['B10b_iframe_preload_error'], async () => {
      const ctx = await webglBrowser.newContext({ viewport: { width: 1440, height: 900 } });
      let blockerTimer = null;
      try {
        const page = await ctx.newPage();
        let iframeReqTs = 0;
        let slowBlockerReleased = false;
        // Hold iframe window.load open for 12s via a slow sub-resource while firing an error at 250ms
        await page.route('**/assets/tx101-viewer/slow-blocker.png', async (route) => {
          await new Promise((r) => {
            blockerTimer = setTimeout(r, 12000);
            if (blockerTimer.unref) blockerTimer.unref();
          });
          slowBlockerReleased = true;
          await route.abort('timedout').catch(() => {});
        });
        await page.route('**/assets/tx101-viewer/index.html', (route) => {
          iframeReqTs = Date.now();
          return route.fulfill({
            status: 200,
            contentType: 'text/html; charset=utf-8',
            body: '<!doctype html><html><body><div id="root"></div><img src="./slow-blocker.png"><script>setTimeout(function () { Promise.reject(new Error("pre-load synthetic rejection")); }, 250);</script></body></html>',
          });
        });

        await page.goto(baseUrl, { waitUntil: 'networkidle' });
        await page.locator('#tx101-viewer-card').scrollIntoViewIfNeeded();
        await page.click('#z-tx101-load-btn');
        await page.waitForFunction(
          () => document.getElementById('tx101-viewer-card')?.getAttribute('data-viewer-state') === 'fallback',
          null,
          { timeout: 15000 }
        );
        const sinceIframeMs = iframeReqTs > 0 ? Date.now() - iframeReqTs : -1;
        const fb = await readFallbackState(page);
        assertCleanFallback(fb, 'iframe_preload_runtime_error', 'runtime-error');
        assert(iframeReqTs > 0, 'Expected iframe index.html request before fallback');
        assert(!slowBlockerReleased, 'Fallback fired only after window.load unblocked — pre-load trap did not catch early error');
        assert(sinceIframeMs < 4000, `Pre-load error trap took too long after iframe mount (${sinceIframeMs} ms)`);
        return { reason: fb.reason, since_iframe_ms: sinceIframeMs, before_window_load: !slowBlockerReleased };
      } finally {
        if (blockerTimer) clearTimeout(blockerTimer);
        await ctx.close();
      }
    });

    // -------------------------------------------------------------------------
    // Branch B11: Load timeout before canvas renders -> load-timeout fallback
    // -------------------------------------------------------------------------
    await runTest('load_timeout_fallback', ['B11_load_timeout'], async () => {
      const ctx = await webglBrowser.newContext({ viewport: { width: 1440, height: 900 } });
      try {
        const page = await ctx.newPage();
        const pageErrors = [];
        page.on('pageerror', (err) => pageErrors.push(String(err)));
        // Valid same-origin HTML with no <canvas>, so preflight passes and canvas poll times out cleanly
        await page.route('**/assets/tx101-viewer/index.html', (route) =>
          route.fulfill({
            status: 200,
            contentType: 'text/html; charset=utf-8',
            body: '<!doctype html><html><body><div id="root"></div></body></html>',
          })
        );

        await page.goto(baseUrl, { waitUntil: 'networkidle' });
        await page.evaluate(() => {
          document.getElementById('tx101-viewer-card').setAttribute('data-timeout-ms', '1200');
        });
        await page.locator('#tx101-viewer-card').scrollIntoViewIfNeeded();
        await page.click('#z-tx101-load-btn');
        await page.waitForFunction(
          () => document.getElementById('tx101-viewer-card')?.getAttribute('data-viewer-state') === 'fallback',
          null,
          { timeout: 10000 }
        );
        const fb = await readFallbackState(page);
        assertCleanFallback(fb, 'load_timeout_fallback', 'load-timeout');
        assert(pageErrors.length === 0, `Page errors in load-timeout mode: ${pageErrors.join('; ')}`);
        return { reason: fb.reason };
      } finally {
        await ctx.close();
      }
    });

    // -------------------------------------------------------------------------
    // Branch B12: Double-click / in-flight loading guard -> single iframe only
    // -------------------------------------------------------------------------
    await runTest('double_click_loading_guard', ['B12_double_click_guard'], async () => {
      const ctx = await webglBrowser.newContext({ viewport: { width: 1440, height: 900 } });
      try {
        const page = await ctx.newPage();
        let jsFetches = 0;
        await page.route('**/assets/tx101-viewer/assets/*.js', async (route) => {
          jsFetches += 1;
          await new Promise((r) => setTimeout(r, 350));
          await route.continue();
        });

        await page.goto(baseUrl, { waitUntil: 'networkidle' });
        await page.locator('#tx101-viewer-card').scrollIntoViewIfNeeded();

        const duringLoad = await page.evaluate(() => {
          const btn = document.getElementById('z-tx101-load-btn');
          const card = document.getElementById('tx101-viewer-card');
          btn.click();
          // Dispatch second click directly while loading=true (bypassing disabled attribute)
          btn.dispatchEvent(new MouseEvent('click', { bubbles: true }));
          return {
            state: card.getAttribute('data-viewer-state'),
            disabled: btn.disabled,
          };
        });
        assert(duringLoad.state === 'loading' && duringLoad.disabled, `Expected loading+disabled state, got ${JSON.stringify(duringLoad)}`);

        await page.waitForFunction(
          () => document.getElementById('tx101-viewer-card')?.getAttribute('data-viewer-state') === 'live',
          null,
          { timeout: 25000 }
        );
        const iframeCount = await page.locator('#tx101-viewer-card iframe').count();
        assert(iframeCount === 1, `Expected exactly 1 iframe after double-click, found ${iframeCount}`);
        assert(jsFetches <= 2, `Unexpected duplicate JS fetches during double-click guard: ${jsFetches}`);
        return { iframe_count: iframeCount, js_fetches: jsFetches };
      } finally {
        await ctx.close();
      }
    });
  } finally {
    if (noWebglBrowser) await noWebglBrowser.close();
    if (webglBrowser) await webglBrowser.close();
    server.close();
  }

  // Coverage accounting across all enumerated loader branches
  const totalBranches = LOADER_BRANCH_CATALOG.length;
  const coveredCount = LOADER_BRANCH_CATALOG.filter((b) => coveredBranches.has(b.id)).length;
  const coveragePct = Number(((coveredCount / totalBranches) * 100).toFixed(1));
  const uncovered = LOADER_BRANCH_CATALOG.filter((b) => !coveredBranches.has(b.id)).map((b) => ({
    id: b.id,
    desc: b.desc,
    reason: b.untestableReason || 'not covered',
  }));

  const suiteDurationMs = Date.now() - suiteStartMs;
  const summary = {
    verdict: coveragePct >= 80 ? 'PASS' : 'FAIL',
    suite_duration_ms: suiteDurationMs,
    tests_passed: testResults.length,
    branch_coverage: {
      covered: coveredCount,
      total: totalBranches,
      percent: coveragePct,
      threshold_percent: 80,
      branches: LOADER_BRANCH_CATALOG.map((b) => ({
        id: b.id,
        covered: coveredBranches.has(b.id),
        tests: coveredBranches.get(b.id) || [],
        desc: b.desc,
        ...(b.untestableReason ? { untestable_reason: b.untestableReason } : {}),
      })),
      uncovered,
    },
    tests: testResults,
  };

  if (reportOutPath) {
    fs.mkdirSync(path.dirname(path.resolve(reportOutPath)), { recursive: true });
    fs.writeFileSync(reportOutPath, JSON.stringify(summary, null, 2) + '\n');
  }

  console.log('\n=== TX-101 VIEWER CI BRANCH COVERAGE ===');
  console.log(`Covered: ${coveredCount}/${totalBranches} (${coveragePct}%) [bar >= 80%]`);
  console.log(`Runtime: ${(suiteDurationMs / 1000).toFixed(2)}s across ${testResults.length} tests`);
  if (uncovered.length > 0) {
    console.log('Uncovered defensive branches (named):');
    for (const u of uncovered) console.log(`  - ${u.id}: ${u.reason}`);
  }
  assert(coveragePct >= 80, `Branch coverage ${coveragePct}% is below required 80% threshold`);
  console.log('TX101_VIEWER_CI_PASS');
}

main().catch((err) => {
  console.error('TX101_VIEWER_CI_FAIL:', err && err.stack ? err.stack : err);
  process.exit(1);
});
