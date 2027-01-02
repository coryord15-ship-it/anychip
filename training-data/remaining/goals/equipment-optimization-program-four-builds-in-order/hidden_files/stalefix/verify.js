// Verify stale-card fix: run the SERVED page's own card logic against live /opt/<key> payloads.
// Usage: node verify.js watch-served.html opt-<key>.json [...]
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
function grab(name) {
  const i = html.indexOf('function ' + name + '(');
  if (i < 0) { console.error('MISSING function ' + name + ' in served page'); process.exit(2); }
  // find matching closing brace
  let d = 0, j = html.indexOf('{', i);
  for (let k = j; k < html.length; k++) { if (html[k] === '{') d++; else if (html[k] === '}') { d--; if (!d) return html.slice(i, k + 1); } }
  throw new Error('unbalanced ' + name);
}
const bar = p => '[bar ' + Math.round(p) + '%]';
eval(grab('optCounts'));
eval(grab('optBarHtml'));
eval(grab('optCurrentStep'));
eval(grab('optStatus'));
console.log('served page has optStatus:', html.includes('function optStatus('));
console.log('served page derives rollup status (dst=optStatus(bi)):', html.includes('dst=optStatus(bi)'));
console.log('served page unified branch (let est=dst!==null?dst:):', html.includes('let est=dst!==null?dst:'));
const WORD = { complete: 'DONE', inprogress: 'IN PROGRESS', notstarted: 'NOT STARTED YET', failed: 'FAILED', loading: 'LOADING...' };
for (const f of process.argv.slice(3)) {
  const key = f.replace(/^opt-/, '').replace(/\.json$/, '');
  const d = JSON.parse(fs.readFileSync(f, 'utf8'));
  const items = (d.phases && d.phases.items) || [];
  const c = optCounts(items);
  const st = optStatus(items);
  const step = optCurrentStep(items);
  // consistency assertions
  let ok = true;
  if (c.finished > 0 && st === 'notstarted') ok = false;
  if (c.finished === c.total && c.total > 0 && st !== 'complete') ok = false;
  if (c.finished === 0 && !items.some(i => i.state === 'running') && st !== 'notstarted') ok = false;
  console.log(`${key}: bar="${c.finished} of ${c.total} steps finished (${c.done} done${c.failed ? ', ' + c.failed + ' failed' : ''})" status=${WORD[st]} currentStep="${step}" CONSISTENT=${ok}`);
}
