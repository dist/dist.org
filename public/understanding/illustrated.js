'use strict';
const $ = id=>document.getElementById(id);
const motion=matchMedia('(prefers-reduced-motion: reduce)');
const mode=$('switch');
const pothics=$('pothics');
$('signal').onclick=()=>pothics.showModal();
pothics.onclick=e=>{if(e.target===pothics)pothics.close()};
const notices=[
 'The committee has approved a second color. It’s a darker beige.',
 'Please silence your phones. Anyone expecting a call from your brother may leave theirs on vibrate.',
 'The illuminated manuscript is now available in dark mode. Blow out the candle.',
 'Free will is available in the vestry. Please bring two forms of identification.',
 'The stained glass committee regrets that our windows still don’t support tabs.',
 'The pigeon has delivered your message. Please allow six to eight business centuries for a reply.'
];
let n=0;
function toggle(){
 const old=document.body.classList.toggle('old');
 mode.setAttribute('aria-pressed',String(old));
 document.querySelector('.issue').scrollIntoView({block:'start'});
 document.querySelectorAll('.issue img').forEach((img,i)=>img.setAttribute('aria-hidden',String(Boolean(i)!==old)));
 document.querySelector('.cta').href=old?'#parish':'#essay';
 document.querySelector('meta[name=theme-color]').content=old?'#2b140c':'#080b18';
}
document.querySelector('.fresco').setAttribute('aria-hidden','true');
mode.onclick=toggle;
$('restore').onclick=()=>{toggle();mode.focus({preventScroll:true});window.scrollTo(0,0)};
$('again').onclick=()=>{$('notice').textContent=notices[++n%notices.length]};
const slider=$('cinema'), frames=[...document.querySelectorAll('.scene')];
let at=0,clock=0,playing=false,touch,opener;
const markers=frames.map((_,i)=>{
 const dot=document.createElement('button');dot.setAttribute('aria-label','Go to slide '+(i+1));dot.onclick=()=>show(i,false);$('marks').append(dot);return dot
});
function show(i,play){
 clearTimeout(clock);at=Math.max(0,Math.min(frames.length-1,i));playing=play;
 frames.forEach((f,k)=>{f.hidden=k!==at;markers[k].classList.toggle('seen',k<=at);markers[k].setAttribute('aria-current',String(k===at))});
 $('counter').textContent='0'+(at+1)+' / 09';
 $('prev').disabled=at===0;$('next').disabled=at===frames.length-1;
 $('run').textContent=playing?'Pause':at===frames.length-1?'Replay':'Play';
 if(playing){let delay=Math.max(3900,frames[at].textContent.split(/\s+/).length*340+1150);clock=setTimeout(()=>at===frames.length-1?show(at,false):show(at+1,true),delay)}
}
const pause=()=>show(!playing&&at===frames.length-1?0:at,!playing);
for(const b of document.querySelectorAll('[data-watch]')) b.onclick=()=>{opener=b;slider.showModal();show(0,!motion.matches);$('close').focus()};
$('close').onclick=()=>slider.close();slider.onclose=()=>{clearTimeout(clock);playing=false;opener?.focus({preventScroll:true})};
$('run').onclick=pause;$('prev').onclick=()=>show(at-1,false);$('next').onclick=()=>show(at+1,false);
slider.onkeydown=e=>{
 if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();show(at+(e.key==='ArrowLeft'?-1:1),false)}
 if(e.key==='Home'||e.key==='End'){e.preventDefault();show(e.key==='Home'?0:8,false)}
};
$('film').addEventListener('touchstart',e=>{touch=e.touches[0]},{passive:true});
$('film').addEventListener('touchend',e=>{if(!touch)return;const dx=e.changedTouches[0].clientX-touch.clientX;const dy=e.changedTouches[0].clientY-touch.clientY;if(Math.abs(dx)>Math.max(45,Math.abs(dy)*1.6))show(at-Math.sign(dx),false);touch=null},{passive:true});
document.addEventListener('visibilitychange',()=>{if(document.hidden&&slider.open&&playing)show(at,false)});
const questions={
 start:['',['Send the bread','send'],['Ask for something first','ask']],
 send:['The bread arrives by tram. The village holds a feast and thanks the bakery in the next town. Do you want them to know who sent it?',['Tell them','credit'],['Let them eat','gift']],
 ask:['The baker asks what to put on the delivery note. The bread is getting cold.',['“Thank us in public.”','debt'],['“No strings attached.”','send']],
 debt:['They decline. You still have every loaf, and the village is still hungry. If the price of dinner is a public thank-you, what are you selling?'],
 credit:['The village sends you a note of thanks. What did you hope would change when they learned your name?'],
 gift:['They eat. Somebody else gets the credit. Would you send another train?']
};
function decide(key,initial=false){
 const box=$('trial'),[text,...answers]=questions[key];box.replaceChildren();
 if(text){const p=document.createElement('p');p.textContent=text;box.append(p)}
 if(!answers.length)answers.push(['Try another choice','start']);
 for(const [label,next] of answers){const b=document.createElement('button');b.textContent=label;b.onclick=()=>decide(next);box.append(b)}
 if(!initial)box.querySelector('button').focus({preventScroll:true});
}
decide('start',true);
