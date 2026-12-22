const { chromium } = require(process.env.PLAYWRIGHT_CORE || 'playwright-core');
const fs = require('fs');
const path = require('path');
(async () => {
  const target = path.resolve(__dirname, '..', 'docs', 'assets');
  fs.mkdirSync(target, { recursive: true });
  const browser = await chromium.launch({ executablePath: process.env.EDGE_PATH || 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe', headless: true });
  const page = await browser.newPage({ viewport: { width: 1600, height: 1000 }, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', e => errors.push('pageerror: ' + e.message));
  page.on('console', m => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
  await page.goto('http://127.0.0.1:7799/', { waitUntil: 'networkidle' });
  await page.waitForFunction(() => document.querySelector('#sideStatus').textContent === '已就绪');
  await page.click('#demoBtn');
  await page.waitForTimeout(2500);
  await page.click('#runBtn');
  await page.waitForSelector('#resultContent:not(.hidden)');
  await page.waitForTimeout(2800);
  await page.evaluate(() => window.scrollTo(0, 292));
  await page.waitForTimeout(400);
  await page.screenshot({ path: path.join(target, 'ui-workbench.png') });
  const topInfo = await page.evaluate(() => ({ title: document.title, pred: document.querySelector('.pred-name').textContent, conf: document.querySelector('.conf-ring b').textContent }));
  await page.click('#verifyBtn');
  await page.waitForSelector('#verifyResult:not(.hidden)');
  await page.waitForTimeout(2900);
  await page.evaluate(() => window.scrollTo(0, 292));
  await page.waitForTimeout(300);
  await page.screenshot({ path: path.join(target, 'ui-supported.png') });
  await page.click('#editClaimBtn');
  await page.click('#claimPresets .preset.scope');
  await page.click('#verifyBtn');
  await page.waitForSelector('#verifyResult:not(.hidden)');
  await page.waitForTimeout(2900);
  await page.evaluate(() => window.scrollTo(0, 292));
  await page.waitForTimeout(300);
  await page.screenshot({ path: path.join(target, 'ui-blocked.png') });
  // upload via the real file input with a real dataset image
  const img = await page.request.get('http://127.0.0.1:7799/img?id=4');
  const temp = path.resolve(__dirname, '..', 'shots', 'upload_test.png');
  fs.mkdirSync(path.dirname(temp), { recursive: true });
  fs.writeFileSync(temp, await img.body());
  await page.reload({ waitUntil: 'networkidle' });
  await page.waitForFunction(() => document.querySelector('#sideStatus').textContent === '已就绪');
  await page.setInputFiles('#fileInput', temp);
  await page.waitForSelector('.query-item');
  const qcount = await page.locator('.query-item').count();
  // manual support via gallery: choose 3 classes x 5 using gallery tiles after opening drawer
  await page.click('#galleryDrawer summary');
  for (let c = 0; c < 3; c++) {
    for (let k = 0; k < 5; k++) await page.locator('#gallery .tile').nth(c * 8 + k).click();
  }
  await page.waitForTimeout(250);
  await page.click('#runBtn');
  await page.waitForSelector('#resultContent:not(.hidden)');
  await page.waitForTimeout(1000);
  const uploadResult = await page.locator('.pred-name').textContent();
  console.log(JSON.stringify({ topInfo, qcount, uploadResult, errors }, null, 2));
  await browser.close();
})();
