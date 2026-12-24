// Takes the pictures in ../img.   node pictures.mjs [still|rack|batch|share]
// still, rack and batch stand in for the 3D scene: while it loads on slow machines, and where there is no WebGL.
// share.jpg is the card people see when the link is shared, touch-icon.png the icon on a phone's home screen.
import fs from 'fs';
import http from 'http';
import { chromium } from 'playwright';

const SITE = new URL('../', import.meta.url), only = process.argv[2];
const TYPES = { html: 'text/html', css: 'text/css', js: 'text/javascript', svg: 'image/svg+xml', webp: 'image/webp', woff2: 'font/woff2' };
const server = http.createServer((request, response) => {
  const path = request.url.slice(1).split('?')[0], file = new URL(path, SITE);
  if (!file.href.startsWith(SITE.href) || !fs.existsSync(file)) return response.writeHead(404).end();
  response.writeHead(200, { 'content-type': TYPES[path.split('.').at(-1)] ?? 'application/octet-stream' }).end(fs.readFileSync(file));
});
await new Promise((ready) => server.listen(0, ready));
const at = (page) => `http://localhost:${server.address().port}/tools/${page}`, into = (name) => new URL(`../img/${name}`, import.meta.url);
const browser = await chromium.launch({ args: ['--ignore-gpu-blocklist', '--enable-unsafe-swiftshader'] });

// name, shot, size, and the part of the picture that the shot fills: [left, top, right, bottom]
for (const [name, shot, width, height, box] of [
  ['still', 'hero', 2000, 1320, [0.1, 0.055, 0.77, 0.945]],                 // room for the shadow on its right. placePicture in js/page.js counts on these
  ['rack', 'cut', 1900, 980, [0.1, 0.13, 0.96, 0.9]],
  ['batch', 'batch', 1500, 1200, [0.06, 0.1, 0.86, 0.95]],
]) {
  if (only && only !== name) continue;
  const page = await browser.newPage({ viewport: { width, height } });
  page.on('pageerror', (error) => console.log(error.message));
  await page.goto(at('pictures.html'));
  const picture = await page.evaluate(([s, b]) => window.picture(s, b), [shot, box]);
  fs.writeFileSync(into(`${name}.webp`), Buffer.from(picture.split(',')[1], 'base64'));
  await page.close();
}
if (!only || only === 'share') {
  const page = await browser.newPage({ viewport: { width: 1200, height: 900 } });
  await page.goto(at('share.html'), { waitUntil: 'networkidle' });
  await page.evaluate(() => document.fonts.ready);
  fs.writeFileSync(into('share.jpg'), await page.locator('#card').screenshot({ type: 'jpeg', quality: 88 }));
  fs.writeFileSync(into('touch-icon.png'), await page.locator('#icon').screenshot());
}
await browser.close();
server.close();
