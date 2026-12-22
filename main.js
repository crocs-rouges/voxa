const { app, BrowserWindow, Tray, Menu, ipcMain, shell, nativeImage } = require('electron');
const path = require('path'), fs = require('fs'), os = require('os'), cp = require('child_process'), http = require('http');
if (!app.requestSingleInstanceLock()) { app.quit(); return; }
let win, tray, quitting = false, whisperProc = null, gpuPaused = false;
const procs = new Map(); let pid = 0;

function postWhisper(endpoint, body = {}) {
  return new Promise(resolve => {
    const data = JSON.stringify(body);
    const req = http.request({ hostname: '127.0.0.1', port: 8787, path: endpoint, method: 'POST', timeout: 2000, headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(data) } }, res => {
      res.resume(); res.on('end', () => resolve(true));
    });
    req.on('error', () => resolve(false));
    req.on('timeout', () => { req.destroy(); resolve(false); });
    req.write(data); req.end();
  });
}

function startLocalWhisper() {
  const py = path.join(__dirname, '.venv', 'Scripts', 'python.exe');
  const srv = path.join(__dirname, 'local_whisper_server.py');
  if (!fs.existsSync(py) || !fs.existsSync(srv)) return;
  whisperProc = cp.spawn(py, [srv], { cwd: __dirname, windowsHide: true });
  whisperProc.on('exit', () => { whisperProc = null; });
}

function buildTrayMenu() {
  return Menu.buildFromTemplate([
    { label: 'Open Voxa', click: show },
    { type: 'separator' },
    { label: 'Libérer VRAM (Décharger Whisper)', click: () => { postWhisper('/unload'); } },
    { label: 'Mode Jeu (Pause GPU → CPU)', type: 'checkbox', checked: gpuPaused, click: item => { gpuPaused = item.checked; postWhisper('/pause-gpu', { pause: gpuPaused }); } },
    { type: 'separator' },
    { label: 'Quit', click: () => { quitting = true; app.quit(); } }
  ]);
}

function killTree(proc) {
  if (!proc || !proc.pid) return;
  try {
    if (process.platform === 'win32') {
      cp.spawnSync('taskkill', ['/PID', String(proc.pid), '/T', '/F'], { windowsHide: true, timeout: 1500 });
    } else {
      proc.kill('SIGKILL');
    }
  } catch {}
}

let cleanedUp = false;
function cleanupChildren() {
  if (cleanedUp) return;
  cleanedUp = true;
  if (whisperProc) { killTree(whisperProc); whisperProc = null; }
  for (const p of procs.values()) { killTree(p); }
  procs.clear();
  if (tray) { try { tray.destroy(); } catch {} tray = null; }
}

function show() { if (!win) return; win.show(); win.focus(); }
app.on('second-instance', show);

app.whenReady().then(() => {
  startLocalWhisper();
  const startHidden = process.argv.includes('--hidden');
  win = new BrowserWindow({
    width: 1040, height: 720, minWidth: 380, minHeight: 560, title: 'Voxa', autoHideMenuBar: true,
    show: !startHidden,
    icon: path.join(__dirname, 'tray.png'),
    webPreferences: { preload: path.join(__dirname, 'preload.js'), contextIsolation: false, nodeIntegration: false, sandbox: false }
  });
  win.setMenu(null);
  win.loadFile(path.join(__dirname, 'index.html'));
  win.on('close', e => { if (!quitting) { e.preventDefault(); win.hide(); } });
  // Windows shutdown / logoff: allow immediate exit and kill all child processes
  win.on('session-end', () => {
    quitting = true;
    cleanupChildren();
    app.exit(0);
  });
  tray = new Tray(nativeImage.createFromPath(path.join(__dirname, 'tray.png')));
  tray.setToolTip('Voxa — hold your talk key to dictate');
  tray.setContextMenu(buildTrayMenu());
  tray.on('click', show);
});

app.on('before-quit', () => {
  quitting = true;
  cleanupChildren();
});
app.on('will-quit', cleanupChildren);
process.on('SIGTERM', () => { quitting = true; cleanupChildren(); app.exit(0); });
process.on('SIGINT', () => { quitting = true; cleanupChildren(); app.exit(0); });
app.on('window-all-closed', () => {});

const norm = p => p.replace(/^~/, os.homedir());
ipcMain.handle('fs.readFile', async (_, p, enc) => { const b = await fs.promises.readFile(norm(p)); return enc ? b.toString('utf8') : new Uint8Array(b); });
ipcMain.handle('fs.writeFile', async (_, p, d, enc) => { await fs.promises.writeFile(norm(p), typeof d === 'string' ? d : Buffer.from(d), enc || undefined); return true; });
ipcMain.handle('fs.stat', async (_, p) => { const s = await fs.promises.stat(norm(p)); return { size: s.size, mtimeMs: s.mtimeMs }; });
ipcMain.handle('fs.mkdir', async (_, p, o) => { await fs.promises.mkdir(norm(p), o); return true; });
ipcMain.handle('fs.rm', async (_, p, o) => { await fs.promises.rm(norm(p), { force: true, ...(o || {}) }); return true; });
ipcMain.handle('os.platform', () => process.platform === 'win32' ? 'win32' : process.platform);
ipcMain.handle('os.homedir', () => os.homedir());
ipcMain.handle('shell.openPath', async (_, p) => { const r = await shell.openPath(norm(p)); if (r) throw new Error(r); return true; });
ipcMain.handle('win.show', () => { show(); return true; });
ipcMain.handle('exec', (_, cmd, o) => new Promise(res => {
  cp.exec(cmd, { timeout: (o && o.timeout) || 60000, windowsHide: true, maxBuffer: 64 * 1024 * 1024 }, (err, stdout, stderr) => {
    res({ stdout: stdout || '', stderr: stderr || '', code: err ? (typeof err.code === 'number' ? err.code : 1) : 0 });
  });
}));
ipcMain.handle('spawn', (e, cmd, args) => {
  const id = ++pid, wc = e.sender;
  const p = cp.spawn(cmd, args || [], { windowsHide: true });
  procs.set(id, p);
  const send = (ch, v) => { if (!wc.isDestroyed()) wc.send('proc', id, ch, v); };
  p.stdout.setEncoding('utf8'); p.stderr.setEncoding('utf8');
  p.stdout.on('data', c => send('stdout', c)); p.stderr.on('data', c => send('stderr', c));
  p.on('error', er => send('error', er.message));
  p.on('exit', c => { procs.delete(id); send('exit', c); });
  return id;
});
ipcMain.handle('proc.write', (_, id, d) => { const p = procs.get(id); if (p && p.stdin.writable) p.stdin.write(d); return true; });
ipcMain.handle('proc.kill', (_, id) => { const p = procs.get(id); if (p) { try { p.kill(); } catch {} } return true; });
