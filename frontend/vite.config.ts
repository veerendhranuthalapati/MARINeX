import { defineConfig, loadEnv, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { get } from 'node:http';
import { createConnection } from 'node:net';
import { resolve } from 'node:path';

// Only manage the local development API. A configured remote API remains external.
function localBackend(target: string): Plugin {
  let address: URL;
  try { address = new URL(target); } catch { return { name: 'marinex-local-backend' }; }
  if (address.protocol !== 'http:' || address.hostname !== '127.0.0.1' || address.pathname !== '/') {
    return { name: 'marinex-local-backend' };
  }
  const port = Number(address.port || 80);
  const root = resolve(process.cwd(), '..');
  const python = resolve(root, process.platform === 'win32' ? '.venv312/Scripts/python.exe' : '.venv312/bin/python');
  let pending: Promise<boolean> | undefined;
  let healthyUntil = 0;
  let retryAfter = 0;

  const health = () => new Promise<boolean>((done) => {
    const request = get(`${address.origin}/api/v1/health`, { timeout: 1200 }, (response) => {
      let body = '';
      response.on('data', (chunk) => { body += chunk; });
      response.on('end', () => {
        try { done(response.statusCode === 200 && JSON.parse(body).service === 'MARINeX'); }
        catch { done(false); }
      });
    });
    request.on('timeout', () => request.destroy());
    request.on('error', () => done(false));
  });
  const portOccupied = () => new Promise<boolean>((done) => {
    const socket = createConnection({ host: '127.0.0.1', port });
    socket.setTimeout(1000);
    socket.once('connect', () => { socket.destroy(); done(true); });
    socket.once('timeout', () => { socket.destroy(); done(true); });
    socket.once('error', () => done(false));
  });
  const ensureBackend = (): Promise<boolean> => {
    if (Date.now() < healthyUntil) return Promise.resolve(true);
    if (pending) return pending;
    if (Date.now() < retryAfter) return Promise.resolve(false);
    pending = (async () => {
      if (await health()) { healthyUntil = Date.now() + 3000; return true; }
      if (await portOccupied()) {
        console.error(`[MARINeX] Port ${port} is occupied, but the MARINeX API did not respond. Leaving the existing service untouched.`);
        return false;
      }
      if (!existsSync(python)) {
        console.error('[MARINeX] Backend environment .venv312 is missing. Install the backend dependencies to start the API.');
        return false;
      }
      console.log(`[MARINeX] Starting local backend on port ${port}...`);
      const child = spawn(python, ['-m', 'uvicorn', 'app.main:app', '--app-dir', 'backend', '--host', '127.0.0.1', '--port', String(port)], {
        cwd: root, detached: true, stdio: 'ignore', windowsHide: true,
        env: { ...process.env, CUDA_VISIBLE_DEVICES: '-1' },
      });
      child.on('error', (error) => console.error('[MARINeX] Could not start backend:', error.message));
      child.unref();
      for (let attempt = 0; attempt < 30; attempt++) {
        await new Promise((done) => setTimeout(done, 500));
        if (await health()) { healthyUntil = Date.now() + 3000; console.log('[MARINeX] Backend is ready.'); return true; }
      }
      console.error('[MARINeX] Backend did not become ready. Check its configuration and dependencies.');
      return false;
    })().finally(() => { pending = undefined; });
    pending.then((ok) => { if (!ok) retryAfter = Date.now() + 10000; });
    return pending;
  };
  return {
    name: 'marinex-local-backend',
    configureServer(server) {
      void ensureBackend();
      server.middlewares.use('/api', (req, res, next) => {
        void ensureBackend().then((ok) => {
          if (ok) return next();
          res.writeHead(503, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ detail: 'MARINeX backend could not start. Check the frontend terminal for details.' }));
        });
      });
    },
  };
}

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '');
  const backendTarget = env.MARINEX_BACKEND_PROXY || 'http://127.0.0.1:8000';
  return {
  plugins: [react(), localBackend(backendTarget)],
  optimizeDeps: {
    exclude: ['maplibre-gl'],
  },
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    proxy: {
      '/api': {
        target: backendTarget,
        changeOrigin: true,
        proxyTimeout: 95000,
        configure: (proxy) => {
          proxy.on('error', (_error, _request, response) => {
            if ('writeHead' in response && !response.headersSent) {
              response.writeHead(503, { 'Content-Type': 'application/json' });
              response.end(JSON.stringify({ detail: 'MARINeX backend is unavailable. Start the local backend and try again.' }));
            }
          });
        },
      },
    },
  },
  preview: {
    host: '127.0.0.1',
    port: 4173,
    strictPort: true,
  },
  };
});
