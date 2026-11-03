import { chromium } from 'playwright';
import path from 'path';

async function verifyUI() {
  console.log('Launching Chromium for Browser Verification...');
  const browser = await chromium.launch({ headless: true });
  const context = await browser.newContext({
    viewport: { width: 1440, height: 900 }
  });
  const page = await context.newPage();

  const consoleLogs = [];
  page.on('console', msg => consoleLogs.push(`[${msg.type()}] ${msg.text()}`));
  page.on('pageerror', err => consoleLogs.push(`[PAGE ERROR] ${err.message}`));

  console.log('Navigating to http://localhost:5173...');
  await page.goto('http://localhost:5173', { waitUntil: 'networkidle' });

  // 1. Initial State Screenshot
  await page.screenshot({ path: path.join('screenshots', '01_initial_dashboard.png'), fullPage: true });
  console.log('Captured: 01_initial_dashboard.png');

  // 2. Click preset sample "Glioma (T1)"
  console.log('Clicking Glioma preset sample...');
  await page.getByRole('button', { name: /Glioma/i }).first().click();
  await page.waitForTimeout(500);

  // 3. Click "Run Complete Analysis"
  console.log('Clicking Run Complete Analysis...');
  await page.getByRole('button', { name: /Run Complete Analysis/i }).click();

  // Wait for result card to appear
  await page.waitForSelector('text=TUMOR LOCALIZED', { timeout: 20000 });
  await page.screenshot({ path: path.join('screenshots', '02_analysis_result.png'), fullPage: true });
  console.log('Captured: 02_analysis_result.png');

  // 4. Click "VISUAL EXPLANATION & AUDIT" tab
  console.log('Switching to VISUAL EXPLANATION & AUDIT tab...');
  await page.getByRole('button', { name: /VISUAL EXPLANATION/i }).click();
  await page.waitForTimeout(500);

  // 5. Click "Explain (Grad-CAM & Seg)"
  console.log('Clicking Explain (Grad-CAM & Seg)...');
  await page.getByRole('button', { name: /Explain \(Grad-CAM/i }).click();

  // Wait for Grad-CAM overlay image to render
  console.log('Waiting for Grad-CAM image element...');
  await page.waitForSelector('img[alt="Grad-CAM Overlay"]', { timeout: 45000 });
  await page.waitForTimeout(1000);
  await page.screenshot({ path: path.join('screenshots', '03_explain_overlays.png'), fullPage: true });
  console.log('Captured: 03_explain_overlays.png');

  // 6. Test Responsive Mobile View
  await page.setViewportSize({ width: 375, height: 812 });
  await page.screenshot({ path: path.join('screenshots', '04_mobile_viewport.png'), fullPage: true });
  console.log('Captured: 04_mobile_viewport.png');

  await browser.close();

  console.log('Verification completed successfully! Console logs count:', consoleLogs.length);
  const errors = consoleLogs.filter(l => l.includes('error') || l.includes('ERROR'));
  if (errors.length > 0) {
    console.log('Console errors encountered:', errors);
  } else {
    console.log('Zero console errors encountered.');
  }
}

verifyUI().catch(err => {
  console.error('Browser verification failed:', err);
  process.exit(1);
});
