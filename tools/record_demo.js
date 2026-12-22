// Records a real, unedited interaction with VisionTrust (Playwright video, semantic selectors).
const { chromium } = require(process.env.PLAYWRIGHT_CORE || 'playwright-core');
const fs = require('fs');
const path = require('path');
(async () => {
  const rawDir = path.resolve(__dirname, '..', 'demo', 'raw');
  fs.mkdirSync(rawDir, { recursive: true });
  const browser = await chromium.launch({ executablePath: process.env.EDGE_PATH || 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe', headless: true });
  const ctx = await browser.newContext({ viewport: { width: 1600, height: 1000 }, recordVideo: { dir: rawDir, size: { width: 1600, height: 1000 } } });
  const page = await ctx.newPage();
  const T0 = Date.now();
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const at = async (sec, lead = 0) => { const target = T0 + sec * 1000 - lead; const d = target - Date.now(); if (d > 0) await sleep(d); };
  const announce = (name, sec) => console.log(`${((Date.now() - T0) / 1000).toFixed(2)}s (target ${sec}s) ${name}`);
  async function moveTo(sel) {
    const box = await page.locator(sel).first().boundingBox();
    if (!box) throw new Error('no bounding box for ' + sel);
    await page.mouse.move(box.x + box.width * 0.55, box.y + box.height * 0.5, { steps: 18 });
    return box;
  }
  async function clickAt(sel, sec, label) {
    await at(sec, 0.45);
    await moveTo(sel);
    await at(sec, 0);
    await page.locator(sel).first().click();
    announce(label || sel, sec);
  }
  async function injectCursor() {
    await page.evaluate(() => {
      if (document.getElementById('__cursor')) return;
      const style = document.createElement('style');
      style.textContent = '#__cursor{position:fixed;width:18px;height:18px;border-radius:50%;background:#ffb55b;border:2px solid #fff9ea;box-shadow:0 2px 12px rgba(0,0,0,.5);z-index:2147483647;pointer-events:none;transform:translate(-7px,-7px);transition:width .08s,height .08s;left:800px;top:500px}.click-ripple{position:fixed;width:14px;height:14px;border:2px solid #ffbf66;border-radius:50%;pointer-events:none;z-index:2147483646;animation:ripple .42s ease-out forwards}@keyframes ripple{to{width:60px;height:60px;margin-left:-23px;margin-top:-23px;opacity:0}}';
      document.head.appendChild(style);
      const c = document.createElement('div'); c.id = '__cursor'; document.body.appendChild(c);
      document.addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; });
      document.addEventListener('mousedown', e => {
        c.style.width = '14px'; c.style.height = '14px';
        const r = document.createElement('div'); r.className = 'click-ripple'; r.style.left = (e.clientX - 7) + 'px'; r.style.top = (e.clientY - 7) + 'px';
        document.body.appendChild(r); setTimeout(() => r.remove(), 500);
      });
      document.addEventListener('mouseup', () => { c.style.width = '18px'; c.style.height = '18px'; });
    });
  }

  // 0–1.9s: branded intro card (real HTML, served by the same product)
  await page.goto('http://127.0.0.1:7799/demo_intro.html', { waitUntil: 'load' });
  await at(1.9);
  await page.goto('http://127.0.0.1:7799/', { waitUntil: 'networkidle' });
  await page.waitForFunction(() => document.querySelector('#sideStatus').textContent === '已就绪');
  await injectCursor();
  await page.mouse.move(790, 520); await sleep(200);
  await page.mouse.move(1140, 533, { steps: 20 });
  await at(4.4);
  await page.mouse.move(700, 520, { steps: 16 });
  // 7.9s: one-click demo task
  await clickAt('#demoBtn', 7.95, 'click 一键载入演示');
  await at(11.0);
  await page.mouse.move(640, 520, { steps: 18 });
  await at(14.6);
  // 15.2s: run visual inference
  await clickAt('#runBtn', 15.25, 'click 运行推理');
  await page.waitForSelector('#resultContent:not(.hidden)', { timeout: 20000 });
  await at(17.0);
  await page.evaluate(() => window.scrollTo({ top: 292, behavior: 'smooth' }));
  await at(18.1);
  await page.mouse.move(980, 350, { steps: 18 });
  await at(23.8);
  // 24.2s: verify the consistent claim
  await clickAt('#verifyBtn', 24.25, 'click 核验声明 #1');
  await page.waitForSelector('#verifyResult:not(.hidden)');
  await at(26.2);
  await page.mouse.move(1320, 520, { steps: 14 });
  await at(32.4);
  // 32.9s: switch to conflicting claim
  await at(32.9, 0.25); await page.locator('#editClaimBtn').click(); announce('click 修改声明', 32.9);
  await clickAt('#claimPresets .preset.conflict', 33.35, 'click 偷换类别');
  await clickAt('#verifyBtn', 33.95, 'click 核验声明 #2');
  await page.waitForSelector('#verifyResult:not(.hidden)');
  await at(38.2);
  // 38.55s: switch to out-of-scope claim
  await at(38.55, 0.2); await page.locator('#editClaimBtn').click(); announce('click 修改声明', 38.55);
  await clickAt('#claimPresets .preset.scope', 39.0, 'click 越界诊断');
  await clickAt('#verifyBtn', 39.6, 'click 核验声明 #3');
  await page.waitForSelector('#verifyResult:not(.hidden)');
  await at(44.1);
  // 44.4s: method evolution map
  await clickAt('[data-view="method"]', 44.4, 'click 方法演进图谱');
  await at(46.4);
  await page.mouse.move(1190, 430, { steps: 22 });
  await at(48.0);
  await page.mouse.move(860, 560, { steps: 22 });
  await at(53.4);
  const video = page.video();
  await ctx.close();
  const dest = path.join(rawDir, 'visiontrust_raw.webm');
  await video.saveAs(dest);
  await browser.close();
  console.log('VIDEO ' + dest);
  console.log('elapsed ' + ((Date.now() - T0) / 1000).toFixed(2));
})();
