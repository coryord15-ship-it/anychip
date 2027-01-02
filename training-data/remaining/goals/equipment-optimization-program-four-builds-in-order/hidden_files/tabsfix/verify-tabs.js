// Verify MODEL GRAB + HIPTENSOR tabs: run the SERVED page's own bar/status logic
// against the live /opt/grab and /opt/hiptensor payloads, and check the tab wiring.
// Usage: node verify-tabs.js watch-served-after.html opt-grab.json opt-hiptensor.json
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
function grabFn(name) {
  const i = html.indexOf('function ' + name + '(');
  if (i < 0) { console.error('MISSING function ' + name + ' in served page'); process.exit(2); }
  let d = 0, j = html.indexOf('{', i);
  for (let k = j; k < html.length; k++) { if (html[k] === '{') d++; else if (html[k] === '}') { d--; if (!d) return html.slice(i, k + 1); } }
  throw new Error('unbalanced ' + name);
}
const bar = p => '[bar ' + Math.round(p) + '%]';
eval(grabFn('optCounts'));
eval(grabFn('optBarHtml'));
eval(grabFn('optCurrentStep'));
eval(grabFn('optStatus'));

let fail = 0;
function check(label, cond) { console.log((cond ? 'OK  ' : 'FAIL') + ' ' + label); if (!cond) fail = 1; }

// --- tab wiring in the served bytes ---
check('tab button MODEL GRAB', html.includes('id="tabOptGrab">MODEL GRAB</button>'));
check('tab button HIPTENSOR', html.includes('id="tabOptHiptensor">HIPTENSOR</button>'));
check('page div opt-grab', html.includes('<div id="pageOptGrab" style="display:none"><div id="opt-grab">'));
check('page div opt-hiptensor', html.includes('<div id="pageOptHiptensor" style="display:none"><div id="opt-hiptensor">'));
check('show() display grab', html.includes("getElementById('pageOptGrab').style.display=t=='optgrab'"));
check('show() display hiptensor', html.includes("getElementById('pageOptHiptensor').style.display=t=='opthiptensor'"));
check('show() class grab', html.includes("getElementById('tabOptGrab').className='tab'+(t=='optgrab'"));
check('show() class hiptensor', html.includes("getElementById('tabOptHiptensor').className='tab'+(t=='opthiptensor'"));
check('onclick grab', html.includes("getElementById('tabOptGrab').onclick=()=>show('optgrab')"));
check('onclick hiptensor', html.includes("getElementById('tabOptHiptensor').onclick=()=>show('opthiptensor')"));
check('OPTKEYS has grab+hiptensor', html.includes("'sweep','power','grab','hiptensor']"));
check('OPTLABELS grab', html.includes("grab:'MODEL GRAB'"));
check('OPTLABELS hiptensor', html.includes("hiptensor:'HIPTENSOR'"));
// existing tabs untouched
for (const t of ['tabOptPlan', 'tabOptLlama', 'tabOptHollow', 'tabOptTrunkmix', 'tabOptLib9070', 'tabOptSweep', 'tabOptPower', 'tabJobs', 'tabMon']) {
  check('existing tab still present: ' + t, html.includes('id="' + t + '"'));
}

// --- live phase data through the page's own logic ---
const WORD = { complete: 'DONE', inprogress: 'IN PROGRESS', notstarted: 'NOT STARTED YET', failed: 'FAILED', loading: 'LOADING...' };
for (const f of process.argv.slice(3)) {
  const key = f.replace(/^opt-/, '').replace(/\.json$/, '');
  const d = JSON.parse(fs.readFileSync(f, 'utf8'));
  if (d.error) { console.log('FAIL ' + key + ': route returned error ' + JSON.stringify(d)); fail = 1; continue; }
  const items = (d.phases && d.phases.items) || [];
  const c = optCounts(items);
  const st = optStatus(items);
  const step = optCurrentStep(items);
  console.log(`${key}: items=${items.length} bar="${c.finished} of ${c.total} steps finished (${c.done} done${c.failed ? ', ' + c.failed + ' failed' : ''})" status=${WORD[st]} currentStep="${step}" runs=${(d.runs || []).length}`);
  check(key + ': has items', items.length > 0);
  if (c.finished > 0 && st === 'notstarted') { console.log('FAIL ' + key + ': finished>0 but NOT STARTED'); fail = 1; }
  if (c.finished === c.total && c.total > 0 && st !== 'complete') { console.log('FAIL ' + key + ': all finished but status not DONE'); fail = 1; }
}
process.exit(fail);
