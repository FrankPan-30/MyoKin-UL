const { app, BrowserWindow, dialog, Menu, net, protocol, session } = require('electron');
const fs = require('node:fs/promises');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { createSerialSelection } = require('./serial-selection.cjs');
const { createBluetoothSelection } = require('./bluetooth-selection.cjs');

const scheme = 'imurender';
const origin = scheme + '://app';
const dist = path.resolve(__dirname, '..', 'dist');
const types = { '.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript', '.svg': 'image/svg+xml' };
const policy = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; object-src 'none'; frame-src 'none'; base-uri 'none'";
const isLocal = (url) => typeof url === 'string' && (url === origin || url.startsWith(origin + '/'));
const serialTrace = (stage, details) => {
  if (process.env.IMU_SERIAL_DIAGNOSTICS !== '1') return;
  void fs.appendFile(path.resolve(__dirname, '..', 'verification', 'serial-permissions.jsonl'),
    JSON.stringify({ stage, ...details }) + '\n').catch(() => {});
};
if (process.env.IMU_SERIAL_DIAGNOSTICS === '1') {
  app.commandLine.appendSwitch('enable-logging', 'file');
  app.commandLine.appendSwitch('log-file', path.resolve(__dirname, '..', 'verification', 'serial-chromium.log'));
  app.commandLine.appendSwitch('vmodule', 'serial*=2');
}
protocol.registerSchemesAsPrivileged([{ scheme, privileges: { standard: true, secure: true, supportFetchAPI: true } }]);

async function serve(request) {
  try {
    const url = new URL(request.url);
    if (url.host !== 'app') return new Response(null, { status: 404 });
    const file = path.resolve(dist, '.' + (url.pathname === '/' ? '/index.html' : decodeURIComponent(url.pathname)));
    const relative = path.relative(dist, file);
    if (!relative || relative === '..' || relative.startsWith('..' + path.sep) || path.isAbsolute(relative)) return new Response(null, { status: 404 });
    const asset = await net.fetch(pathToFileURL(file).href);
    const headers = new Headers(asset.headers);
    headers.set('Content-Security-Policy', policy);
    const mime = types[path.extname(file)];
    if (mime) headers.set('Content-Type', mime);
    return new Response(asset.body, { status: asset.status, headers });
  } catch {
    return new Response(null, { status: 404 });
  }
}

function setupSerial(ses) {
  const selected = createSerialSelection();
  ses.setPermissionCheckHandler((contents, permission, requestingOrigin, details) => {
    const allowed = ['serial', 'bluetooth'].includes(permission) && isLocal(requestingOrigin) && isLocal(contents?.getURL()) && details.isMainFrame !== false;
    serialTrace('check', { permission, requestingOrigin, frame: details.isMainFrame, allowed });
    return allowed;
  });
  ses.setPermissionRequestHandler((contents, permission, callback, details) => {
    const allowed = ['serial', 'bluetooth'].includes(permission) && isLocal(contents?.getURL()) && isLocal(details.requestingUrl) && details.isMainFrame;
    serialTrace('request', { permission, requestingUrl: details.requestingUrl, frame: details.isMainFrame, allowed });
    callback(allowed);
  });
  ses.setDevicePermissionHandler((details) => {
    const allowed = details.deviceType === 'serial' && isLocal(details.origin) && selected.has(details.device);
    serialTrace('device', { type: details.deviceType, origin: details.origin, device: details.device, allowed });
    return allowed;
  });

  ses.on('select-serial-port', async (event, ports, contents, callback) => {
    event.preventDefault();
    if (!isLocal(contents.getURL()) || !ports.length) { callback(''); return; }
    const parent = BrowserWindow.fromWebContents(contents);
    if (!parent) { callback(''); return; }
    try {
      const labels = ports.map((port) => [port.portName, port.displayName].filter(Boolean).join(' · ') || port.portId);
      const selection = await dialog.showMessageBox(parent, {
        type: 'question',
        title: 'Select ESP32 serial port',
        message: 'Choose the ESP32 COM port',
        detail: 'IMU Render Lab opens the selected port at 921600 baud.',
        buttons: [...labels, 'Cancel'],
        defaultId: 0,
        cancelId: labels.length,
        noLink: true,
      });
      const port = ports[selection.response];
      serialTrace('selected', { port });
      if (port) selected.add(port);
      callback(port?.portId ?? '');
    } catch { callback(''); }
  });
}

app.whenReady().then(async () => {
  const verification = process.env.IMU_LAB_SMOKE === '1';
  if (!verification) Menu.setApplicationMenu(null);
  protocol.handle(scheme, serve);
  setupSerial(session.defaultSession);
  const window = new BrowserWindow({
    width: 1536, height: 1000, minWidth: 680, minHeight: 600, show: !verification,
    backgroundColor: '#f3f6fb', title: 'IMU Render Lab · BME3201',
    webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false, backgroundThrottling: false },
  });
  window.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  const bluetooth = createBluetoothSelection(options => dialog.showMessageBox(window, options));
  window.webContents.on('select-bluetooth-device', (event, devices, callback) => {
    event.preventDefault();
    if (!isLocal(window.webContents.getURL())) { callback(''); return; }
    serialTrace('bluetooth-discovered', { devices });
    bluetooth.update(devices, callback);
  });
  window.on('closed', () => bluetooth.cancel());
  window.webContents.on('will-navigate', (event, url) => { if (!isLocal(url)) event.preventDefault(); });
  const errors = [];
  window.webContents.on('console-message', (event) => {
    if (event.level === 'error') errors.push(event.message);
  });
  await window.loadURL(origin);
  if (verification) {
    await new Promise((resolve) => setTimeout(resolve, 2750));
    const result = await window.webContents.executeJavaScript(`({
      title: document.querySelector('h1')?.textContent,
      canvas: Boolean(document.querySelector('canvas')),
      serial: 'serial' in navigator, secure: isSecureContext,
      bluetooth: 'bluetooth' in navigator,
      indexedDB: typeof indexedDB,
      fallback: document.querySelector('.scene-fallback')?.textContent ?? null
    })`);
    process.stdout.write(JSON.stringify({ electron: process.versions.electron, ...result, errors }) + '\n');
    if (process.env.IMU_LAB_SMOKE_IMAGE) {
      await fs.writeFile(process.env.IMU_LAB_SMOKE_IMAGE, (await window.capturePage()).toPNG());
    }
    app.exit(result.title && result.canvas && result.serial && result.secure && !result.fallback && !errors.length ? 0 : 1);
  }
}).catch((error) => {
  console.error(error);
  app.exit(1);
});
app.on('window-all-closed', () => app.quit());
