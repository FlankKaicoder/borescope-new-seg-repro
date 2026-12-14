// Windows offline integration check. Use an isolated temporary browser profile.
import {spawn} from 'node:child_process';
import {readFileSync,existsSync,mkdirSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
import {join,resolve} from 'node:path';
import assert from 'node:assert/strict';

const root=resolve(process.argv[2]);
const page=pathToFileURL(join(root,'index.html')).href;
const browser=process.argv[3];
const work=resolve(process.argv[4]);
mkdirSync(work);
const profile=join(work,'browser-profile');
const wait=ms=>new Promise(r=>setTimeout(r,ms));
const child=spawn(browser,['--headless=new','--disable-extensions','--disable-sync','--disable-background-networking',
  '--no-first-run','--disable-default-apps','--disable-component-update','--no-default-browser-check',
  '--disable-gpu','--window-size=1430,970','--user-data-dir='+profile,'--remote-debugging-port=0','about:blank'],
  {windowsHide:true,stdio:'ignore'});
let sock, err=[],pending=new Map(),id=0;
function cdp(method,params={}){
 const ref=++id;
 return new Promise((resolve,reject)=>{
  pending.set(ref,{resolve,reject});sock.send(JSON.stringify({id:ref,method,params}));
 });
}
async function js(expression){
 const r=await cdp('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
 assert(!r.exceptionDetails,r.exceptionDetails?.exception?.description);
 return r.result.value;
}
async function loaded(){
 for(let n=0;n<80;n++){
   if(await js("document.readyState==='complete' && document.getElementById('photo')?.naturalWidth>0"))return;
   await wait(150);
 }
 throw Error('Review page did not load');
}
const timer=setTimeout(()=>{child.kill();process.exit(2)},60000);
try{
 const active=join(profile,'DevToolsActivePort');
 for(let i=0;i<100&&!existsSync(active);i++)await wait(200);
 const port=readFileSync(active,'utf8').split(/\r?\n/)[0];
 const pages=await (await fetch('http://127.0.0.1:'+port+'/json/list')).json();
 sock=new WebSocket(pages.find(x=>x.type==='page').webSocketDebuggerUrl);
 await new Promise(r=>sock.onopen=r);
 sock.onmessage=e=>{
  const m=JSON.parse(e.data);
  if(m.method==='Runtime.exceptionThrown')err.push(m.params.exceptionDetails.text);
  if(m.id && pending.has(m.id)){
   const p=pending.get(m.id);pending.delete(m.id);if(m.error)p.reject(m.error);else p.resolve(m.result);
  }
 };
 await cdp('Runtime.enable');await cdp('Page.enable');await cdp('Page.navigate',{url:page});await loaded();
 assert.deepEqual(await js('[frames.length,keys.size,visible.length,$("details").hidden,$("overlay").children.length]'),[822,1562,70,true,0]);
 assert(await js('document.body.scrollWidth<=innerWidth'));
 assert(await js('$("reviewer").value="ui-verification";$("blind").value="independent";$("reveal").click();$("overlay").children.length>0 && $("blind").readOnly'));
 assert(await js('$("show").click();$("overlay").children.length===0'));
 await js('$("quality").value="Q3";$("difficulty").value="D3";$("action").value="KEEP";$("note").value="unit test";$("save").click()');
 assert.equal(await js("Object.keys(state.records).length"),0);
 await js('$("action").value="EXPERT_PENDING";$("save").click()');
 assert.equal(await js("Object.keys(state.records).length"),1);
 const saved=await js("JSON.stringify(packet())");
 await cdp('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:work});
 const requested=await js('$("export").click();$("status").textContent.match(/B03_decisions_\\S+\\.json/)[0]');
 const filename=join(work,requested);
 for(let n=0;n<40&&!existsSync(filename);n++)await wait(150);
 const downloaded=JSON.parse(readFileSync(filename,'utf8'));
 assert.deepEqual(downloaded.records,JSON.parse(saved).records);
 await js('state.records={};state.observations={};cache()');
 const {root:doc}=await cdp('DOM.getDocument');
 const {nodeId}=await cdp('DOM.querySelector',{nodeId:doc.nodeId,selector:'#upload'});
 await cdp('DOM.setFileInputFiles',{nodeId, files:[filename]});
 for(let n=0;n<40&&!(await js('Object.keys(state.records).length===1'));n++)await wait(150);
 assert.equal(await js("Object.keys(state.records).length"),1);
 await cdp('Page.reload');await wait(500);await loaded();
 assert.equal(await js("Object.keys(state.records).length"),1);
 const pack=JSON.stringify(saved);
 assert(await js('(()=>{const p=JSON.parse('+pack+');merge(structuredClone(p));Object.values(p.records)[0].note="conflict";try{merge(p)}catch{return true}return false})()'));
 assert(await js('(()=>{const p=JSON.parse('+pack+');state.records={};state.observations={};merge(p);return Object.keys(state.records).length===1})()'));
 assert(await js('$("split").value="val";$("batch").value="priority";filter();visible.length===94'));
 assert(await js('$("split").value="train";$("batch").value="pair";filter();$("reveal").click();selectROI(f.rois.findIndex(z=>z.risk));!!r.pair && !$("pcss").disabled'));
 await js('document.querySelectorAll("#panels details").forEach(d=>d.open=true)');await wait(650);
 assert(await js('[...document.querySelectorAll("#panels img")].every(i=>i.complete&&i.naturalWidth>0)'));
 assert.deepEqual(err,[]);
 console.log('PASS offline Chrome UI: blinded initial view, image load, grouped queues, validation, JSON merge/conflict, persistence, download and import file, accessible pairing.');
} finally{
 clearTimeout(timer);
 if(sock?.readyState===1){sock.send(JSON.stringify({id:++id,method:"Browser.close"}));sock.close()}
 else child.kill();
}
