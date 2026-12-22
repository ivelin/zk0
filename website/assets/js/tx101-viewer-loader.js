/* TX-101 RC2 Interactive MuJoCo 4.2.0 WASM Viewer — Click-to-Load + Fail-Closed Fallback
 * Zero external runtime dependencies: serves strictly same-origin /assets/tx101-viewer/.
 * Guarantees in ALL degraded modes (no JS, no WebGL 2, no WebAssembly, blocked bundle,
 * runtime throw, or load timeout): visible TX-101 RC2 still image, friendly fallback text,
 * zero blank canvas, zero hung spinner, and zero uncaught JS exceptions.
 */
(function () {
  'use strict';

  var VIEWER_INDEX = '/assets/tx101-viewer/index.html';
  var VIEWER_JS = '/assets/tx101-viewer/assets/index-knhxrdgd.js';
  var VIEWER_WASM = '/assets/tx101-viewer/assets/mujoco-eqn7tagd.wasm';

  function hasWebAssembly() {
    try {
      return (
        typeof window.WebAssembly === 'object' &&
        window.WebAssembly !== null &&
        typeof window.WebAssembly.instantiate === 'function' &&
        typeof window.WebAssembly.Module === 'function'
      );
    } catch (_err) {
      return false;
    }
  }

  function hasWebGL() {
    try {
      var probe = document.createElement('canvas');
      if (!probe || typeof probe.getContext !== 'function') return false;
      var ctx = probe.getContext('webgl2');
      if (!ctx) return false;
      try {
        var ext = ctx.getExtension && ctx.getExtension('WEBGL_lose_context');
        if (ext && typeof ext.loseContext === 'function') ext.loseContext();
      } catch (_ignore) {}
      return true;
    } catch (_err) {
      return false;
    }
  }

  function preflightBundle(timeoutMs) {
    var urls = [VIEWER_JS, VIEWER_WASM];
    var checks = urls.map(function (url) {
      var ctrl = typeof AbortController !== 'undefined' ? new AbortController() : null;
      var timer = ctrl
        ? window.setTimeout(function () {
            try {
              ctrl.abort();
            } catch (_e) {}
          }, timeoutMs)
        : null;
      return window
        .fetch(url, {
          method: 'GET',
          credentials: 'same-origin',
          cache: 'force-cache',
          signal: ctrl ? ctrl.signal : undefined,
        })
        .then(function (res) {
          if (timer) window.clearTimeout(timer);
          if (!res || !res.ok) {
            throw new Error('Asset HTTP ' + (res ? res.status : 'error') + ' for ' + url);
          }
          return res.arrayBuffer();
        })
        .then(function (buf) {
          if (!buf || buf.byteLength === 0) {
            throw new Error('Empty asset response for ' + url);
          }
          return true;
        })
        .catch(function (err) {
          if (timer) window.clearTimeout(timer);
          throw err;
        });
    });
    return Promise.all(checks);
  }

  function initTx101Viewer() {
    var card = document.getElementById('tx101-viewer-card');
    if (!card) return;

    var stage = card.querySelector('.z-tx-stage');
    var posterWrap = card.querySelector('.z-tx-poster-wrap');
    var mount = card.querySelector('.z-tx-mount');
    var loadBtn = document.getElementById('z-tx101-load-btn');
    var resetBtn = document.getElementById('z-tx101-reset-btn');
    var statusEl = document.getElementById('z-tx101-status');
    var fallbackEl = document.getElementById('z-tx101-fallback');
    var fallbackDetail = document.getElementById('z-tx101-fallback-detail');

    if (!stage || !posterWrap || !mount || !loadBtn || !fallbackEl) return;

    var activePoll = null;
    var activeTimeout = null;
    var activeIframe = null;
    var loading = false;

    function clearTimers() {
      if (activePoll) {
        window.clearInterval(activePoll);
        activePoll = null;
      }
      if (activeTimeout) {
        window.clearTimeout(activeTimeout);
        activeTimeout = null;
      }
    }

    function teardownIframe() {
      clearTimers();
      if (activeIframe && activeIframe.parentNode) {
        try {
          activeIframe.parentNode.removeChild(activeIframe);
        } catch (_e) {}
      }
      activeIframe = null;
      mount.innerHTML = '';
      mount.hidden = true;
    }

    function setIdle() {
      loading = false;
      teardownIframe();
      posterWrap.hidden = false;
      fallbackEl.hidden = true;
      loadBtn.hidden = false;
      loadBtn.disabled = false;
      if (resetBtn) resetBtn.hidden = true;
      if (statusEl) {
        statusEl.hidden = true;
        statusEl.textContent = '';
      }
      card.setAttribute('data-viewer-state', 'poster');
      card.removeAttribute('data-fallback-reason');
    }

    function showFallback(reasonCode, detailText) {
      loading = false;
      teardownIframe();
      posterWrap.hidden = false;
      fallbackEl.hidden = false;
      loadBtn.hidden = true;
      loadBtn.disabled = false;
      if (resetBtn) resetBtn.hidden = true;
      if (statusEl) {
        statusEl.hidden = true;
        statusEl.textContent = '';
      }
      if (fallbackDetail) {
        fallbackDetail.textContent = detailText || '';
      }
      card.setAttribute('data-viewer-state', 'fallback');
      card.setAttribute('data-fallback-reason', reasonCode || 'unavailable');
    }

    function setLive() {
      loading = false;
      clearTimers();
      posterWrap.hidden = true;
      mount.hidden = false;
      fallbackEl.hidden = true;
      loadBtn.hidden = true;
      loadBtn.disabled = false;
      if (resetBtn) resetBtn.hidden = false;
      if (statusEl) {
        statusEl.hidden = true;
        statusEl.textContent = '';
      }
      card.setAttribute('data-viewer-state', 'live');
      card.removeAttribute('data-fallback-reason');
    }

    function startLoad() {
      if (loading) return;
      loading = true;
      var timeoutMs = parseInt(card.getAttribute('data-timeout-ms') || '15000', 10);
      if (!isFinite(timeoutMs) || timeoutMs < 1000) timeoutMs = 15000;

      try {
        if (window.__ZK0_TX101_INJECT_INIT_ERROR__) {
          throw new Error('Injected viewer initialization fault');
        }

        if (!hasWebAssembly()) {
          showFallback(
            'no-webassembly',
            'WebAssembly is turned off or unavailable in this browser. Try opening this page in a current desktop browser.'
          );
          return;
        }

        if (!hasWebGL()) {
          showFallback(
            'no-webgl',
            '3D graphics (WebGL 2) are turned off or unavailable in this browser. Try enabling hardware acceleration or opening this page in a WebGL 2-capable desktop browser.'
          );
          return;
        }

        loadBtn.disabled = true;
        fallbackEl.hidden = true;
        card.setAttribute('data-viewer-state', 'loading');
        if (statusEl) {
          statusEl.hidden = false;
          statusEl.textContent = 'Loading local MuJoCo 4.2.0 WebAssembly simulation (~7.3 MB)...';
        }

        preflightBundle(Math.min(timeoutMs, 10000))
          .then(function () {
            if (!loading) return;
            try {
              if (window.__ZK0_TX101_INJECT_INIT_ERROR__) {
                throw new Error('Injected viewer initialization fault');
              }

              var iframe = document.createElement('iframe');
              iframe.className = 'z-tx-iframe';
              iframe.src = VIEWER_INDEX;
              iframe.title = 'TX-101 RC2 interactive MuJoCo 4.2.0 3D simulation';
              iframe.setAttribute('allow', 'fullscreen');
              iframe.setAttribute('loading', 'eager');

              activeIframe = iframe;
              mount.innerHTML = '';
              mount.appendChild(iframe);
              mount.hidden = false;

              var settled = false;
              function failSafe(code, msg) {
                if (settled) return;
                settled = true;
                showFallback(code, msg);
              }

              function attachFrameErrorTraps() {
                try {
                  var fw = iframe.contentWindow;
                  if (!fw || fw.__zk0Tx101TrapsAttached) return;
                  fw.__zk0Tx101TrapsAttached = true;
                  fw.addEventListener('error', function (ev) {
                    if (ev && typeof ev.preventDefault === 'function') ev.preventDefault();
                    failSafe(
                      'runtime-error',
                      'The interactive 3D viewer hit an unexpected error while running.'
                    );
                  });
                  fw.addEventListener('unhandledrejection', function (ev) {
                    if (ev && typeof ev.preventDefault === 'function') ev.preventDefault();
                    failSafe(
                      'runtime-error',
                      'The interactive 3D viewer could not finish starting up.'
                    );
                  });
                } catch (_ignore) {}
              }

              attachFrameErrorTraps();
              iframe.addEventListener('load', attachFrameErrorTraps);
              iframe.addEventListener('error', function () {
                failSafe(
                  'bundle-blocked',
                  'The interactive 3D viewer files could not be loaded.'
                );
              });

              activePoll = window.setInterval(function () {
                if (settled) return;
                attachFrameErrorTraps();
                try {
                  var doc = iframe.contentDocument;
                  if (!doc) return;
                  var canvas = doc.querySelector('canvas');
                  if (canvas && canvas.width > 0 && canvas.height > 0) {
                    var rect = canvas.getBoundingClientRect();
                    if (rect.width > 0 && rect.height > 0) {
                      settled = true;
                      setLive();
                    }
                  }
                } catch (_err) {
                  failSafe(
                    'runtime-error',
                    'The interactive 3D viewer frame could not start cleanly.'
                  );
                }
              }, 20);

              activeTimeout = window.setTimeout(function () {
                failSafe(
                  'load-timeout',
                  'The interactive 3D viewer took too long to start (timed out before rendering).'
                );
              }, timeoutMs);
            } catch (_innerErr) {
              showFallback(
                'runtime-error',
                'The interactive 3D viewer stopped during startup.'
              );
            }
          })
          .catch(function () {
            showFallback(
              'bundle-blocked',
              'The local WebAssembly viewer files were blocked or could not be fetched.'
            );
          });
      } catch (_outerErr) {
        showFallback(
          'runtime-error',
          'The interactive 3D viewer stopped during startup.'
        );
      }
    }

    loadBtn.addEventListener('click', startLoad);
    if (resetBtn) {
      resetBtn.addEventListener('click', setIdle);
    }
    setIdle();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initTx101Viewer);
  } else {
    initTx101Viewer();
  }
})();
