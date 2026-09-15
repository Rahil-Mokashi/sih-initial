const { spawn } = require('child_process');
const fs = require('fs');

const EDGE = 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const PORT = 9444;
const USER_DATA_DIR = 'D:\\sih26143-oil-spill-attribution\\scratch_shots\\edge_profile_detect';

fs.mkdirSync(USER_DATA_DIR, { recursive: true });
function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

async function cdpSend(ws, id, method, params = {}) {
  return new Promise((resolve, reject) => {
    const handler = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id === id) {
        ws.removeEventListener('message', handler);
        if (msg.error) reject(new Error(JSON.stringify(msg.error)));
        else resolve(msg.result);
      }
    };
    ws.addEventListener('message', handler);
    ws.send(JSON.stringify({ id, method, params }));
  });
}

async function main() {
  const edge = spawn(EDGE, [
    '--headless=new', '--disable-gpu', `--remote-debugging-port=${PORT}`,
    `--user-data-dir=${USER_DATA_DIR}`, '--no-first-run', '--window-size=1600,2400',
  ], { stdio: 'ignore' });
  await sleep(4000);

  const newTabRes = await fetch(`http://127.0.0.1:${PORT}/json/new?http://localhost:3000/`, { method: 'PUT' });
  const tab = await newTabRes.json();
  const ws = new WebSocket(tab.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
  let msgId = 1;
  const send = (method, params) => cdpSend(ws, msgId++, method, params);
  await send('Page.enable');
  await send('Runtime.enable');

  let loaded = false;
  for (let i = 0; i < 20; i++) {
    const r = await send('Runtime.evaluate', { expression: 'document.body.innerText.includes("SANCO SEA")' });
    if (r.result && r.result.value === true) { loaded = true; break; }
    await sleep(1000);
  }
  console.log('loaded:', loaded);

  const click = await send('Runtime.evaluate', {
    expression: `
      (function() {
        const links = Array.from(document.querySelectorAll('button, a, div, span'));
        const el = links.find(x => x.textContent.trim() === 'Detection' && x.children.length <= 2);
        if (!el) return 'NOT_FOUND';
        el.click();
        return 'CLICKED: ' + el.tagName;
      })()
    `,
  });
  console.log('detection click:', click.result.value);
  await sleep(2000);

  const shot = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: true });
  fs.writeFileSync('D:\\sih26143-oil-spill-attribution\\scratch_shots\\react_detection_tab.png', Buffer.from(shot.data, 'base64'));
  console.log('screenshot saved');

  ws.close();
  edge.kill();
}
main().catch(e => { console.error('FATAL', e); process.exit(1); });
