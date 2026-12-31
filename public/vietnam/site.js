'use strict';
const $ = s => document.querySelector(s);
const all = s => [...document.querySelectorAll(s)];
const root = document.documentElement;
const reader = $('#reader'), brief = $('#brief'), form = $('form');
const fields = form.elements;
let vi = false, wing = !['#desk','#port'].includes(location.hash), flow = 0, knocks = 0;
const tr = (en, vn) => vi ? vn : en;
const local = pair => pair[Number(vi)];
const svg = (id, cls='') => '<svg aria-hidden="true" class="'+cls+'"><use href="#'+id+'"/></svg>';
const goods = [
  [['Green coffee','Cà phê nhân'],
   ['A roaster wants a sample before committing to a full lot. Ask for the crop year, processing method and moisture reading.','Nhà rang xay muốn thử mẫu trước khi mua cả lô. Hãy hỏi về niên vụ, phương pháp sơ chế và độ ẩm.'],
   ['Robusta green coffee beans','Cà phê nhân Robusta'],['20 bags × 60 kg','20 bao × 60 kg'],['Đắk Lắk, Vietnam','Đắk Lắk, Việt Nam'],['Seattle, USA','Seattle, Hoa Kỳ'],
   ['Please confirm the crop year, processing method and moisture. Can you send a 300 g sample?','Vui lòng xác nhận niên vụ, cách sơ chế và độ ẩm. Có thể gửi mẫu 300 g không?']],
  [['Furniture','Đồ nội thất'],
   ['A retailer needs woven dining chairs. Compare a finish sample, then check how many chairs fit in each carton.','Một cửa hàng muốn mua ghế ăn đan mây. Hãy so sánh mẫu màu gỗ rồi kiểm tra số ghế trong mỗi thùng.'],
   ['Oak dining chairs with woven seats','Ghế ăn gỗ sồi mặt đan mây'],['120 chairs','120 ghế'],['Ho Chi Minh City, Vietnam','TP. Hồ Chí Minh, Việt Nam'],['Long Beach, USA','Long Beach, Hoa Kỳ'],
   ['Can we review a finish sample? Please include the packed dimensions, weight and number of chairs per carton.','Có thể xem mẫu màu hoàn thiện không? Xin cho biết kích thước, trọng lượng và số ghế mỗi thùng.']],
  [['Raw cotton','Bông nguyên liệu'],
   ['A spinning mill is comparing suppliers. Match the fiber length and strength to the yarn, then agree on bale weights.','Một nhà máy kéo sợi đang so sánh nhà cung cấp. Hãy đối chiếu chiều dài và độ bền xơ với yêu cầu của sợi rồi thống nhất trọng lượng từng kiện.'],
   ['Raw cotton for spinning','Bông nguyên liệu để kéo sợi'],['50 bales','50 kiện'],['Houston, USA','Houston, Hoa Kỳ'],['Hải Phòng, Vietnam','Hải Phòng, Việt Nam'],
   ['Please provide fiber length, strength, net weight per bale and a sample report.','Xin cung cấp chiều dài, độ bền xơ, khối lượng tịnh mỗi kiện và báo cáo mẫu.']],
  [['Machine parts','Linh kiện máy'],
   ['A factory is replacing worn bearings. Check the part number and dimensions against the machine drawing before requesting a price.','Một nhà máy cần thay vòng bi bị mòn. Hãy đối chiếu mã phụ tùng và kích thước với bản vẽ máy trước khi hỏi giá.'],
   ['Steel ball bearings','Vòng bi thép'],['200 units','200 chiếc'],['Osaka, Japan','Osaka, Nhật Bản'],['Đà Nẵng, Vietnam','Đà Nẵng, Việt Nam'],
   ['Confirm the part number, bore, outside diameter and width against the drawing. Quote lead time and packing separately.','Xin đối chiếu mã, đường kính trong, đường kính ngoài và bề rộng với bản vẽ. Ghi riêng thời gian giao hàng và cách đóng gói.']]
];
const story = [
  [['Two forests','Hai khu rừng'],['I’d wanted to come here forever. I still couldn’t tell you why. Then I looked up through the trees and saw the roots of another forest.','Từ lâu tôi đã muốn đến đây mà chẳng biết vì sao. Rồi tôi nhìn lên qua những tán cây và thấy rễ của một khu rừng khác.']],
  [['Against the draft','Ngược chiều gió'],['A violet feather drifted past my nose. I held out my hand. It stopped, waited for me, then took a left.','Một chiếc lông vũ tím lướt qua mũi tôi. Tôi chìa tay ra. Nó dừng lại chờ tôi, rồi rẽ trái.']],
  [['The wrong address','Nhầm địa chỉ'],['Across the bridge, a brass plate read DIST CORP. I’d asked Dad for a quiet place to practice. He’d built me an entire wing.','Bên kia cầu có tấm biển đồng ghi DIST CORP. Tôi chỉ xin bố một chỗ yên tĩnh để tập đàn. Bố xây luôn cho tôi cả một cánh nhà.']],
  [['Special delivery','Kiện hàng đặc biệt'],['My violin had beaten me here. The packing slip said “One wing. Left or right?” I whistled twice. Something in the dark whistled back.','Cây đàn vĩ cầm đã đến trước tôi. Phiếu đóng gói ghi “Một cánh. Trái hay phải?” Tôi huýt sáo hai lần. Từ trong bóng tối có tiếng huýt sáo đáp lại.']]
];
function trade(direction){
  flow = direction;
  all('[data-flow]').forEach(b=>b.setAttribute('aria-pressed',Number(b.dataset.flow)===flow));
  $('.goods').innerHTML = [flow*2,flow*2+1].map(i=>{
    const [name,copy] = goods[i];
    return '<article><div class="print q'+i+'"></div><h3>'+local(name)+'</h3><p>'+local(copy)+'</p><button class="inline" data-sample="'+i+'">'+tr('Use this example','Dùng ví dụ này')+svg('arrow','ne')+'</button></article>';
  }).join('');
}
all('[data-flow]').forEach(el=>el.onclick=()=>trade(Number(el.dataset.flow)));
$('.goods').onclick=e=>{
  const btn=e.target.closest('[data-sample]');
  if(btn) showBrief(Number(btn.dataset.sample));
};
function menu(open){
  $('#menu').setAttribute('aria-expanded',open);
  $('#nav').classList.toggle('open',open);
}
$('#menu').onclick=()=>menu(!$('#nav').classList.contains('open'));
document.addEventListener('click',e=>{if(!e.target.closest('#menu')) menu(false)});
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'&&$('#nav').classList.contains('open')){ menu(false); $('#menu').focus() }
});
function changeScene(on){
  wing=on;
  root.classList.toggle('wing',wing);
  $('#back').hash=wing?'top':'port';
  $('meta[name="theme-color"]').content=wing?'#111229':'#061b28';
  document.title=tr('Vietnam','Việt Nam')+' · '+(wing?tr('Violet’s Wing at Sơn Đoòng','Violet’s Wing tại Sơn Đoòng'):tr('Trade desk','Giao thương'))+' | DIST.org';
  $('#view').setAttribute('aria-label',tr('View artwork','Xem tranh'));
  $('#art img').alt=wing?tr('Violet looks across the forest to an imagined DIST CORP outpost in Sơn Đoòng.','Violet ngắm căn cứ DIST CORP tưởng tượng giữa rừng trong hang Sơn Đoòng.'):tr('Illustration of a container ship at sunset off the Vietnamese coast.','Tranh tàu chở hàng ngoài khơi Việt Nam lúc hoàng hôn.');
}
$('#switch').onclick=()=>{location.hash=wing?'port':'top'};
function followHash(){
  if(location.hash==='#lair'||location.hash==='#desk'){
    changeScene(location.hash==='#lair');
    $(location.hash).scrollIntoView();
  }else if(['','#top','#port'].includes(location.hash)){
    changeScene(location.hash!=='#port');
    window.scrollTo({top:0,behavior:'instant'});
  }
}
window.addEventListener('hashchange',followHash);
function openDialog(d){
  if($('#nav').classList.contains('open')){menu(false);$('#menu').focus()}
  d.showModal(); d.scrollTop=0;
}
all('[data-close]').forEach(el=>el.onclick=()=>el.closest('dialog').close());
all('dialog').forEach(d=>d.onclick=e=>{
  if(e.target!==d) return;
  const r=d.getBoundingClientRect();
  if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)d.close();
});
$('[data-about]').onclick=()=>openDialog($('#about'));
$('#view').onclick=()=>{
  $('#art img').src=wing?'assets/wing.webp':'assets/port.webp';
  openDialog($('#art'));
};
$('#art img').onclick=()=>$('#art').close();
const clock = new Intl.DateTimeFormat('en-GB',{hour:'2-digit',minute:'2-digit',timeZone:'Asia/Ho_Chi_Minh'});
function tick(){
  const now=new Date();
  $('time').textContent=clock.format(now)+' ICT';
  $('time').dateTime=now.toISOString();
}
tick();setInterval(tick,10000);
function secret(){
  $('#knock span').textContent=[
    tr('Whistle','Huýt sáo'),tr('Whistle again','Huýt sáo lần nữa'),tr('Close the door','Đóng cửa')
  ][knocks];
  $('#secret').textContent=[
    tr('Dad taught Violet to whistle twice.','Bố dạy Violet huýt sáo hai lần.'),
    tr('A single note comes back across the river.','Một nốt nhạc vọng lại từ bên kia sông.'),
    tr('“Avengually, you found us.” The wall slides open. Inside, a shipping label hangs from a violin case. Return address? Dad.','“Cuối cùng con cũng tìm ra rồi.” Vách đá mở ra. Một nhãn vận chuyển treo trên hộp đàn. Người gửi? Bố.')
  ][knocks];
}
// A short air whistle and cavern reflections, triggered only by the whistle button.
let caveAudio;
function whistle(reply){
  const Audio=window.AudioContext||window.webkitAudioContext;
  if(!Audio) return;
  caveAudio??=new Audio();
  const ctx=caveAudio;
  ctx.resume().catch(()=>{});
  function call(delay,level){
    const start=ctx.currentTime+delay;
    const tone=ctx.createOscillator(),gain=ctx.createGain();
    tone.frequency.setValueAtTime(1250,start);
    tone.frequency.exponentialRampToValueAtTime(1670,start+.13);
    tone.frequency.exponentialRampToValueAtTime(1530,start+.28);
    gain.gain.setValueAtTime(0,start);
    gain.gain.linearRampToValueAtTime(level,start+.055);
    gain.gain.exponentialRampToValueAtTime(.0001,start+.33);
    tone.connect(gain).connect(ctx.destination);
    tone.start(start);tone.stop(start+.35);
  }
  call(.02,.045);call(.34,.011);call(.58,.004);
  if(reply){call(1,.024);call(1.36,.008)}
}
$('#knock').onclick=()=>{
  knocks=(knocks+1)%3;
  secret();
  if(knocks)whistle(knocks===2);
};
function translate(){
  root.lang=vi?'vi':'en';
  all('[data-vi]').forEach(el=>{
    if(!el.dataset.en)el.dataset.en=el.textContent;
    el.textContent=vi?el.dataset.vi:el.dataset.en;
  });
  $('#language').setAttribute('aria-label',tr('Switch to Vietnamese','Chuyển sang tiếng Anh'));
  $('#menu').setAttribute('aria-label',tr('Menu','Trình đơn'));
  $('header .brand').setAttribute('aria-label',tr('DIST.org home','Trang chủ DIST.org'));
  all('[data-close]').forEach(el=>el.setAttribute('aria-label',tr('Close','Đóng')));
  $('#prev').setAttribute('aria-label',tr('Previous','Trước'));
  $('#next').setAttribute('aria-label',tr('Next','Tiếp theo'));
  changeScene(wing);trade(flow);secret();
}
$('#language').onclick=()=>{vi=!vi;translate()};
translate();followHash();

// All draft data lives in the form and the locally downloaded text file.
let dirty=false;
function clearDraft(){
  form.reset();fields.flow.value=flow; $('output').textContent=''; dirty=false;
}
function showBrief(sample){
  $('output').textContent='';
  if(sample!==undefined){
    if(dirty&&!confirm(tr('Replace the current draft with this example?','Thay nội dung hiện tại bằng ví dụ này?')))return;
    clearDraft();
    fields.flow.value=Math.floor(sample/2);
    ['item','qty','origin','destination','notes'].forEach((k,i)=>fields.namedItem(k).value=local(goods[sample][i+2]));
    dirty=true;
  }else if(!dirty){
    clearDraft();
    fields.namedItem(flow?'destination':'origin').value=tr('Vietnam','Việt Nam');
  }
  openDialog(brief);
}
all('[data-brief]').forEach(el=>el.onclick=()=>showBrief());
$('#clearDraft').onclick=()=>{clearDraft();fields.flow.focus()};
form.oninput=()=>{dirty=true;$('output').textContent=''};
fields.flow.onchange=()=>{
  const a=fields.origin,b=fields.destination;
  [a.value,b.value]=[b.value,a.value];
};
form.onsubmit=e=>{
  e.preventDefault();
  const lines=['DIST CORP · '+$('#briefTitle').textContent,tr('Draft only. No order placed.','Bản nháp. Chưa đặt hàng.'),''];
  for (const el of form.querySelectorAll('input,select,textarea')){
    if(el.value.trim()) lines.push(el.labels[0].querySelector('span').textContent+' — '+(el.tagName==='SELECT'?el.selectedOptions[0].textContent:el.value.trim()));
  }
  const url=URL.createObjectURL(new Blob(['\ufeff'+lines.join('\r\n')+'\r\n'],{type:'text/plain;charset=utf-8'}));
  const link=document.createElement('a');
  link.href=url;link.download='DIST-Vietnam-'+(fields.flow.value==='0'?'export':'import')+'.txt';
  link.click();setTimeout(()=>URL.revokeObjectURL(url),10000);
  $('output').textContent=tr('Text file prepared. Your draft is still here.','Đã tạo tệp văn bản. Bản nháp vẫn còn ở đây.');
};

// The reader uses the same four-frame controls for both illustrated sequences.
let index=0,playing=false,timer,swipe;
function playback(on){
  clearTimeout(timer);
  playing=on;
  $('#run').innerHTML=svg(on?'pause':'play');
  $('#run').setAttribute('aria-label',on?tr('Pause','Tạm dừng'):tr('Play','Phát'));
  if(on) timer=setTimeout(()=>{
    if(index===3) playback(false);
    else frame(index+1,true);
  },9500);
}
function frame(i,autoplay=false){
  index=(i+4)%4;
  const [name,copy]=(wing?story:goods)[index];
  $('#frame div').className='print q'+index+(wing?' story':'');
  $('#episode').textContent=wing?tr('Violet’s field notes','Nhật ký Violet'):index<2?tr('From Vietnam','Xuất từ Việt Nam'):tr('To Vietnam','Nhập vào Việt Nam');
  $('#chapter').textContent=local(name);$('#caption').textContent=local(copy);
  $('#use').innerHTML=(wing?tr('Enter the lair','Vào căn cứ'):tr('Use this example','Dùng ví dụ này'))+svg('arrow',wing?'se':'ne');
  $('#count').textContent='0'+(index+1)+' / 04';
  all('.bars button').forEach((btn,n)=>btn.setAttribute('aria-current',index===n));
  playback(autoplay);
}
all('[data-show]').forEach(btn=>btn.onclick=()=>{
  $('.bars').replaceChildren(...(wing?story:goods).map(([name],n)=>{
    const b=document.createElement('button');
    b.setAttribute('aria-label',local(name));b.onclick=()=>frame(n);
    return b;
  }));
  frame(wing?0:flow*2,!matchMedia('(prefers-reduced-motion:reduce)').matches);
  openDialog(reader);
});
$('#use').onclick=()=>{
  reader.close();
  if(wing) location.hash='lair';
  else showBrief(index);
};
$('#run').onclick=()=>index===3&&!playing?frame(0,true):playback(!playing);
$('#prev').onclick=()=>frame(index-1);
$('#next').onclick=()=>frame(index+1);
reader.onclose=()=>playback(false);
reader.onkeydown=e=>{
  if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();frame(index+(e.key==='ArrowLeft'?-1:1))}
};
document.addEventListener('visibilitychange',()=>{if(document.hidden&&reader.open)playback(false)});
$('#frame').onpointerdown=e=>{swipe=e.clientX;e.target.setPointerCapture(e.pointerId)};
$('#frame').onpointercancel=()=>swipe=null;
$('#frame').onpointerup=e=>{
  if(swipe!=null&&Math.abs(e.clientX-swipe)>42)frame(index+(e.clientX<swipe?1:-1));
  swipe=null;
};
