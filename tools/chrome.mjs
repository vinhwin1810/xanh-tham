// Chrome running in the background with the real GPU, to play and photograph the game automatically. No packages to install (Node 22+).
//
//   node chrome.mjs start                          open background Chrome
//   node chrome.mjs go URL [--wait ms] [--shot f]  open a page, print console errors
//   node chrome.mjs eval "code | file.js" [--shot f]   run JS in the page (await and return work)
//   node chrome.mjs fps [seconds]                  count frames in real time
//   node chrome.mjs stop                           close Chrome
//
// Screen size: --size 1280x720 (default). As a phone: --size 390x844 --touch --dpr 3 (a 3x screen)
// As an iPhone (no smooth filtering of 32-bit float textures): go URL --iphone    Run JS before the page opens: go URL --init file.js
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const PORT = +(process.env.CDP_PORT || 9333), DIR = path.join(os.tmpdir(), `game-chrome-${PORT}`), PID = path.join(DIR, 'pid');
const args = process.argv.slice(2), opt = {}, pos = [];
for (let i = 0; i < args.length; i++) { if (args[i] === '--touch' || args[i] === '--iphone') opt[args[i].slice(2)] = true; else if (args[i].startsWith('--')) opt[args[i].slice(2)] = args[++i]; else pos.push(args[i]); }
const [cmd, arg] = pos, sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const alive = () => fetch(`http://127.0.0.1:${PORT}/json/version`).then((r) => r.ok, () => false);

function findChrome() {
  const cache = path.join(os.homedir(), 'Library/Caches/ms-playwright'), found = [];
  if (fs.existsSync(cache)) for (const d of fs.readdirSync(cache).filter((d) => /^chromium-\d+$/.test(d)).sort((a, b) => b.split('-')[1] - a.split('-')[1]))
    for (const s of fs.readdirSync(path.join(cache, d))) { const p = path.join(cache, d, s); if (!fs.statSync(p).isDirectory()) continue; for (const a of fs.readdirSync(p).filter((f) => f.endsWith('.app'))) { const m = path.join(p, a, 'Contents/MacOS'); found.push(path.join(m, fs.readdirSync(m)[0])); } }
  found.push('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome');
  const exe = process.env.CHROME || found.find((f) => fs.existsSync(f)); if (!exe) throw new Error('Chrome not found. Set CHROME=/path/to/it.'); return exe;
}

if (cmd === 'start') {
  if (await alive()) { console.log(`Chrome is already open on port ${PORT}`); process.exit(); }
  fs.mkdirSync(DIR, { recursive: true });
  const p = spawn(findChrome(), ['--headless=new', `--remote-debugging-port=${PORT}`, `--user-data-dir=${path.join(DIR, 'profile')}`, '--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist', '--autoplay-policy=no-user-gesture-required', '--no-first-run', '--mute-audio', 'about:blank'], { detached: true, stdio: 'ignore' });
  fs.writeFileSync(PID, String(p.pid)); p.unref();
  for (let i = 0; i < 40 && !(await alive()); i++) await sleep(250);
  console.log((await alive()) ? `running, pid ${p.pid}, port ${PORT}` : 'could NOT open Chrome'); process.exit();
}
if (cmd === 'stop') { // closes only the Chrome that this file opened
  if (fs.existsSync(PID)) { try { process.kill(+fs.readFileSync(PID, 'utf8')); console.log('closed'); } catch { console.log('Chrome had already quit'); } fs.rmSync(PID); } else console.log('nothing to close'); process.exit();
}
if (!['go', 'eval', 'fps'].includes(cmd)) { console.log('Commands: start | go URL | eval CODE | fps [seconds] | stop'); process.exit(1); }

if (!(await alive())) { console.log('Chrome is not open. Run: node chrome.mjs start'); process.exit(1); }
const tab = (await (await fetch(`http://127.0.0.1:${PORT}/json`)).json()).find((t) => t.type === 'page'), ws = new WebSocket(tab.webSocketDebuggerUrl);
await new Promise((r) => { ws.onopen = r; });
let id = 0; const wait = {}, logs = [];
ws.onmessage = (e) => {
  const m = JSON.parse(e.data); if (m.id) { wait[m.id]?.(m); delete wait[m.id]; return; }
  if (m.method === 'Runtime.exceptionThrown') logs.push('ERROR ' + (m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text));
  if (m.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(m.params.type)) logs.push(m.params.type + ' ' + m.params.args.map((a) => a.value ?? a.description).join(' '));
};
const send = (method, params = {}) => new Promise((r) => { wait[++id] = r; ws.send(JSON.stringify({ id, method, params })); });
const run = async (code) => { const r = (await send('Runtime.evaluate', { expression: `(async()=>{${code}\n})()`, awaitPromise: true, returnByValue: true, userGesture: true })).result; if (r.exceptionDetails) { process.exitCode = 1; return 'ERROR ' + (r.exceptionDetails.exception?.description || r.exceptionDetails.text); } return r.result.value; };

const [w, h] = (opt.size || '1280x720').split('x').map(Number);
await send('Runtime.enable'); logs.length = 0; await send('Page.enable'); // drop old log lines that are played back, keep only new ones
await send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: +(opt.dpr || 1), mobile: !!opt.touch });
await send('Emulation.setTouchEmulationEnabled', { enabled: !!opt.touch, maxTouchPoints: 5 });
const init = (opt.init ? fs.readFileSync(opt.init, 'utf8') : '') + (opt.iphone ? `;{ const P = WebGL2RenderingContext.prototype, g = P.getExtension, l = P.getSupportedExtensions, no = ['OES_texture_float_linear']; P.getExtension = function (n) { return no.includes(n) ? null : g.call(this, n); }; P.getSupportedExtensions = function () { return l.call(this).filter((x) => !no.includes(x)); }; }` : '');
if (init) await send('Page.addScriptToEvaluateOnNewDocument', { source: init });
if (cmd === 'go') { const r = await send('Page.navigate', { url: arg }); if (r.result?.errorText) { console.log('could NOT open:', r.result.errorText); process.exitCode = 1; } await sleep(+(opt.wait || 4000)); }
if (cmd === 'eval') console.log(JSON.stringify(await run(fs.existsSync(arg) ? fs.readFileSync(arg, 'utf8') : arg)));
if (cmd === 'fps') console.log(JSON.stringify(await run(`const t=[],end=performance.now()+${+(arg || 20) * 1000};let last=0;
  await new Promise(r=>{const f=(n)=>{if(last)t.push(n-last);last=n;n>end?r():requestAnimationFrame(f)};requestAnimationFrame(f)});
  const s=[...t].sort((a,b)=>a-b),q=(p)=>+s[Math.min(s.length-1,Math.floor(s.length*p))].toFixed(1);
  return {fps:+(1000*t.length/t.reduce((a,b)=>a+b,0)).toFixed(1),p50:q(.5),p95:q(.95),p99:q(.99),max:q(1),framesOver25ms:t.filter(x=>x>25).length,size:innerWidth+'x'+innerHeight}`)));
if (opt.shot) { const r = await send('Page.captureScreenshot', { format: opt.shot.endsWith('.png') ? 'png' : 'jpeg', ...(opt.shot.endsWith('.png') ? {} : { quality: 88 }) }); fs.writeFileSync(opt.shot, Buffer.from(r.result.data, 'base64')); console.log('picture:', opt.shot); }
for (const l of logs.slice(0, 15)) console.log(l.slice(0, 2000));
if (cmd === 'go') console.log(logs.length ? `${logs.length} errors/warnings` : 'console is clean');
process.exit();
