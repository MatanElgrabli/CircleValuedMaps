/* Take the snapshots of the live figures that the paper uses: node snapshots.js
   Needs Playwright with Chromium. Writes transparent PNGs to ../paper/figures. */
const path = require('path');
const { chromium } = require('playwright');
const OUT = path.join(__dirname, '..', 'paper', 'figures');
const shots = [
  // [file, canvas, buttons to press first]
  ['duality-sigma.png', 'calcv', ['[data-cb="S"]', '[data-cv="fd"]']],
  ['duality-relaxed.png', 'calcv', ['[data-cb="R"]', '[data-cv="fd"]']],
  ['duality-space.png', 'calcv', ['[data-cb="S"]', '[data-cv="space"]']],
  ['klein3d-winding.png', 'klein3cv', ['#fig-klein [data-kp="w"]']],
  ['klein3d-vortices.png', 'klein3cv', ['#fig-klein [data-kp="v"]']],
  ['gap3d-a.png', 'gap3cv', ['[data-gp="a"]']],
  ['gap3d-b.png', 'gap3cv', ['[data-gp="b"]']],
];
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1100, height: 900 }, deviceScaleFactor: 3, colorScheme: 'light' });
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.goto('file://' + path.join(__dirname, 'index.html'));
  await page.waitForTimeout(800);
  await page.addStyleTag({ content: '*{background:transparent !important}' });
  for (const [file, id, clicks] of shots) {
    const el = await page.$('#' + id);
    await el.scrollIntoViewIfNeeded();
    for (const c of clicks) await page.click(c);
    await page.waitForTimeout(300);
    await el.screenshot({ path: path.join(OUT, file), omitBackground: true });
    console.log(file);
  }
  await browser.close();
  if (errors.length) { console.error(errors); process.exit(1); }
})();
