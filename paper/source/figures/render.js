const { chromium } = require(process.env.PLAYWRIGHT_CORE || 'playwright-core');
const path = require('path');
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.EDGE_PATH || 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe', headless: true });
  const ctx = await browser.newContext({ viewport: { width: 1600, height: 1000 }, deviceScaleFactor: 1.5 });
  const page = await ctx.newPage();
  await page.goto('file:///' + path.resolve(__dirname, 'figures.html').replace(/\\/g, '/'), { waitUntil: 'load' });
  for (const id of ['fig1', 'fig2', 'fig3']) {
    await page.evaluate((id) => { document.querySelectorAll('.fig').forEach(e => e.style.display = 'none'); document.getElementById(id).style.display = 'block'; }, id);
    await page.waitForTimeout(200);
    await page.locator('#' + id).screenshot({ path: path.join(__dirname, id + '.png') });
    const box = await page.locator('#' + id).boundingBox();
    console.log(id, box.width, box.height);
  }
  await browser.close();
})();
