// Build the browser-only site without changing the HTML served by FastAPI.
const fs = require('node:fs');
const path = require('node:path');
const source = path.join(__dirname, '../src/api/static');
const output = path.join(__dirname, '../dist');
const html = fs.readFileSync(path.join(source, 'index.html'), 'utf8');
if (!html.includes('<head>')) throw new Error('Missing showcase document head');
fs.mkdirSync(output, { recursive: true });
for (const file of ['script.js', 'style.css', 'demo_benchmark_index.json']) {
  fs.copyFileSync(path.join(source, file), path.join(output, file));
}
fs.writeFileSync(path.join(output, 'index.html'), html.replace('/favicon.ico', 'data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22%2310b981%22%3E%3Cpath d=%22M12 2L2 7l10 5 10-5zM2 12l10 5 10-5v3l-10 5-10-5z%22/%3E%3C/svg%3E').replace('<head>',
  '<head>\n  <meta name="prism-mode" content="static_showcase" />'));
