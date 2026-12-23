// After `vite build`: glue the script, styles and demo data into one HTML file
// that opens with a double click (browsers block fetch and modules on file://).
import { readFileSync, readdirSync, writeFileSync } from 'node:fs';

const assets = 'dist/assets/';
const read = (ext) => readdirSync(assets).filter((f) => f.endsWith(ext))
  .map((f) => readFileSync(assets + f, 'utf8')).join('\n');

// A "</script" inside the code would end the tag early, so break it up.
const js = read('.js').replace(/<\/(script)/gi, '<\\/$1').replace(/<!--/g, '<\\!--');
const css = read('.css').replace(/<\/(style)/gi, '<\\/$1');
// In JSON every "<" can safely be written as \u003c.
const data = readFileSync('public/demo.json', 'utf8').replace(/</g, '\\u003c');

// Use functions as replacements so "$" in the content is left alone.
const html = readFileSync('dist/index.html', 'utf8')
  .replace(/<script[^>]*src=[^>]*><\/script>/g, () => '')
  .replace(/<link[^>]*rel="stylesheet"[^>]*>/g, () => '')
  .replace('</head>', () => `<style>${css}</style>\n</head>`)
  .replace('</body>', () =>
    `<script type="application/json" id="demo-data">${data}</script>\n<script>${js}</script>\n</body>`);

writeFileSync('dist/zooguard.html', html);
console.log(`dist/zooguard.html written (${(html.length / 1e6).toFixed(2)} MB)`);
