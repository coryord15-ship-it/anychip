const fs=require('fs');
const html=fs.readFileSync('watch-served.html','utf8');
function grab(name){const i=html.indexOf('function '+name+'(');let d=0,j=html.indexOf('{',i);for(let k=j;k<html.length;k++){if(html[k]==='{')d++;else if(html[k]==='}'){d--;if(!d)return html.slice(i,k+1);}}throw new Error(name);}
const bar=p=>'[bar '+Math.round(p)+'%]';
const esc=s=>String(s==null?'':s).replace(/&/g,'&amp;').replace(/</g,'&lt;');
const fmtT=t=>String(t);
eval(grab('optCounts')); eval(grab('optBarHtml')); eval(grab('optCurrentStep')); eval(grab('optStatus')); eval(grab('optRollupKey'));
const OPTLABELS={plan:'OPT PROGRAM',llama:'B8-X2 LLAMA',hollow:'HOLLOW LIBS',trunkmix:'TRUNKMIX',lib9070:'9070 LIBRARY',sweep:'STACK SWEEP',power:'POWER PROFILE'};
let OD={};
for(const k of ['plan','llama','hollow','trunkmix','lib9070','sweep','power']) OD[k]=JSON.parse(fs.readFileSync('opt-'+k+'.json','utf8'));
let el={innerHTML:''};
global.document={getElementById:id=>el};
eval(grab('renderOpt'));
renderOpt('plan');
const out=el.innerHTML;
fs.writeFileSync('rollup-rendered.html',out);
// split into cards by 'Step ' headers
const cards=out.split('<div class="panel"').slice(1);
for(const c of cards){
  const head=(c.match(/Step \d+ - ([^<]+)/)||[])[1]||'';
  if(!/^Build [1-6] /.test(head)) continue;
  const status=(c.match(/DONE|IN PROGRESS|FAILED|NOT STARTED YET|LOADING\.\.\./)||[])[0];
  const barM=(c.match(/(\d+) of (\d+) steps finished/)||[]);
  const step=(c.match(/Current step: ([^<]+)/)||[])[1]||'';
  console.log(`${head.slice(0,60)}... | STATUS=${status} | BAR=${barM[1]} of ${barM[2]} | CURRENT STEP=${step.slice(0,80)}`);
}
