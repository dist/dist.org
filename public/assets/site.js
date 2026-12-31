'use strict';
const one=(sel,el=document)=>el.querySelector(sel);
const all=(sel,el=document)=>Array.from(el.querySelectorAll(sel));
const offline=location.protocol==='file:'||/\/dist\.(net|us|org)\//.test(new URL(document.baseURI).pathname);
if(offline){
  const prefix='../'.repeat(1+Number(document.body.dataset.depth));
  for (const a of all('a[href^="https://dist."]')) {
    const url=new URL(a.href);
    if(/^dist\.(net|org|us)$/.test(url.hostname))a.href=prefix+url.hostname+url.pathname+'index.html'+url.hash;
  }
}
const picker=one('.picker'),menu=one('.hamburger'),sky=one('.ask');
function toggle(btn,open){
 const panel=document.getElementById(btn.getAttribute('aria-controls'));
 btn.setAttribute('aria-expanded',String(open));
 if(btn===menu)panel.classList.toggle('open',open);
 else panel.hidden=!open;
}
const toggles=[picker,menu,sky].filter(Boolean);
for(const btn of toggles) btn.addEventListener('click',()=>{
 const opening=btn.getAttribute('aria-expanded')!=='true';
 for(const other of toggles)toggle(other,other===btn&&opening);
});
document.addEventListener('click',e=>{
 for (const btn of toggles) {
  if(btn.contains(e.target))continue;
  const panel=document.getElementById(btn.getAttribute('aria-controls'));
  if(!panel.contains(e.target)||e.target.closest('a'))toggle(btn,false);
 }
});
document.addEventListener('keydown',e=>{
 if(e.key==='Escape')for (const btn of toggles)if(btn.getAttribute('aria-expanded')==='true'){toggle(btn,false);btn.focus()}
});
if(sky)one('#sky button').onclick=()=>{toggle(sky,false);sky.focus()};
window.matchMedia('(max-width:760px)').addEventListener('change',()=>toggles.forEach(b=>toggle(b,false)));
const landscape=one('video.landscape'), dialog=one('.cinema');
let playScene=!matchMedia('(prefers-reduced-motion:reduce)').matches;
if(landscape){
 const btn=one('.motion');
 const sync=()=>{
  const playing=!landscape.paused;
  btn.classList.toggle('playing',playing);
  btn.title=playing?'Pause background video':'Play background video';btn.setAttribute('aria-label',btn.title);
 };
 function animate(){if(playScene&&!document.hidden&&!dialog.open)landscape.play().catch(sync);else landscape.pause()}
 landscape.addEventListener('play',sync);landscape.addEventListener('pause',sync);
 btn.onclick=()=>{playScene=landscape.paused;animate()};
 document.addEventListener('visibilitychange',animate);
 dialog.addEventListener('close',animate);
 animate();
}
if(dialog){
 const v=one('video',dialog);
 one('[data-film]').onclick=()=>{landscape?.pause();dialog.showModal();v.play().catch(()=>{});};
 dialog.addEventListener('close',()=>{v.pause()});
 dialog.addEventListener('click',e=>{if(e.target===dialog)dialog.close()});
}
const tabs=all('[role=tab]');
function selectTab(t,focus){
 for(const el of tabs){
   const current=t===el;el.tabIndex=current?0:-1;el.setAttribute('aria-selected',String(current));
   document.getElementById(el.getAttribute('aria-controls')).hidden=!current;
 }
 if(focus)t.focus();
}
tabs.forEach((t,i)=>{
 t.onclick=()=>selectTab(t,true);
 t.onkeydown=e=>{
  const next={ArrowLeft:(i+tabs.length-1)%tabs.length,ArrowRight:(i+1)%tabs.length,End:tabs.length-1,Home:0}[e.key];
  if(next!=null){e.preventDefault();selectTab(tabs[next],true)}
 };
});
if(tabs.length){
 if(['#json','#fields'].includes(location.hash))selectTab(tabs[location.hash==='#json'?2:1],false);
 const copy=one('.copy');
 copy.onclick=async()=>{
  try{await navigator.clipboard.writeText(one('code').textContent);copy.textContent='Copied'}
  catch{const r=document.createRange();r.selectNodeContents(one('code'));getSelection().removeAllRanges();getSelection().addRange(r);copy.textContent=document.execCommand('copy')?'Copied':'Text selected'}
  setTimeout(()=>copy.textContent='Copy',2000);
 };
}
