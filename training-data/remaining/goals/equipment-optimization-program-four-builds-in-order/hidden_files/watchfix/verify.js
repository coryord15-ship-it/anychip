const fs=require('fs');
const html=fs.readFileSync('watch-new2.html','utf8');
// pull the real functions out of the served page
function grab(name){let i=html.indexOf('function '+name); let j=html.indexOf('\n', i); return html.slice(i, j);}
eval(html.slice(html.indexOf('function bar'), html.indexOf('function fmtT'))); eval(grab('optCounts')); eval(grab('optBarHtml')); eval(grab('optCurrentStep')); eval(grab('optRollupKey'));
const keys=['llama','hollow','trunkmix','lib9070','sweep','power'];
const data={}; keys.forEach(k=>data[k]=JSON.parse(fs.readFileSync('items-'+k+'.json','utf8')));
const plan=JSON.parse(fs.readFileSync('items-plan.json','utf8'));
console.log('--- OWN-TAB BARS (exact page JS) ---');
keys.concat(['plan']).forEach(k=>{let items=k=='plan'?plan:data[k]; let h=optBarHtml(items); let txt=h.replace(/<[^>]+>/g,''); let m=h.match(/width:([\d.]+)%/); console.log(k+': "'+txt+'" fill='+m[1]+'%');});
console.log('--- ROLLUP CARDS (plan items -> build key, bar, current step) ---');
plan.forEach(it=>{let bk=optRollupKey(it); if(!bk){console.log('(no build) '+it.name.slice(0,50)); return;} let bi=data[bk]; let h=optBarHtml(bi); let txt=h.replace(/<[^>]+>/g,''); let m=h.match(/width:([\d.]+)%/); console.log(it.name.slice(0,12)+' -> '+bk+': "'+txt+'" fill='+m[1]+'% | Current step: '+optCurrentStep(bi));});
