"use strict";
(() => {
const $=id=>document.getElementById(id);
const all=q=>Array.from(document.querySelectorAll(q));
if(location.protocol==="file:"){
  const data=document.createElement("script");
  data.src="/assets/labs/offline.js";
  document.head.append(data);
  document.addEventListener("click",e=>{
    const link=e.target.closest("a[download]");
    if(!link)return;
    const name=link.href.split("/").pop();
    const encoded=window.localFiles?.[name];
    if(!encoded)return;
    e.preventDefault();
    const el=document.createElement("a");
    el.download=name;
    el.href=URL.createObjectURL(new Blob([Uint8Array.from(atob(encoded),v=>v.charCodeAt(0))]));
    el.click();
    setTimeout(()=>URL.revokeObjectURL(el.href),15000);
  });
}
const sites=$("sites"), menu=$("menuBtn");
function openPanel(which){
  $("domains").hidden=which!==sites;
  $("navigation").classList.toggle("open",which===menu);
  for(const b of [sites,menu]) b.setAttribute("aria-expanded",String(b===which));
}
for(const b of [sites,menu]) b.onclick=()=>openPanel(b.getAttribute("aria-expanded")==="false"?b:null);
document.addEventListener("click",e=>{if(!e.target.closest("#sites,#menuBtn"))openPanel(null)});
document.addEventListener("keydown",e=>{
  if(e.key==="Escape")for(const b of [sites,menu])if(b.getAttribute("aria-expanded")==="true"){b.focus();openPanel(null)}
});
matchMedia("(max-width:800px)").addEventListener("change",()=>openPanel(null));
if(location.protocol==="file:"||location.pathname.includes("/dist.org/")){
  const corp=document.querySelector('#domains a[href="https://dist.us/"]');
  if(corp)corp.href="../dist.us/index.html";
}
function activate(group,key){
  for(const b of all("[data-"+group+"]")) b.setAttribute("aria-pressed",String(b.dataset[group]===key));
}
function art(file){
  $("artwork").src="/assets/labs/"+file;
  activate("art",file);
}
$("enlarge").onclick=()=>{art("lake.webp");$("gallery").showModal()};
$("exit").onclick=()=>$("gallery").close();
for(const b of all("[data-art]")) b.onclick=()=>art(b.dataset.art);
const plans={
 lake:{
  grow:["Grow for local kitchens","Ask schools what they buy most often. Use the upper glass floors for those crops, with automated watering and daylight sensors. Weigh what reaches each kitchen.","food"],
  make:["Build the growing racks","Invite a local shop to build a modular rack with replaceable joints. Record the dimensions, repair time and cost of each part.","materials"],
  recover:["Bring the trays back","Give kitchens a return point for reusable trays. Check each one for damage and count how many make another trip before they need replacing.","materials"]},
 dry:{
  grow:["Make every litre count","Start with the vegetables residents want most. Compare shade screens on the growing decks and record water use for each harvest.","water"],
  make:["Build adjustable shade","Work with local fabricators to make exterior shade panels in standard sizes. Compare cooling demand before and after installation.","energy"],
  recover:["Keep the frames in use","Sort retired shade panels by frame size. Set aside straight rails for the workshop and catalogue the rest for local recyclers.","materials"]},
 cold:{
  grow:["Plan a winter harvest","Ask neighborhood markets which greens are hardest to source in winter. Compare lighting schedules and record the electricity used for each delivery.","energy"],
  make:["Design for winter repairs","Build removable window inserts in a neighborhood workshop. Compare how long it takes to replace a single panel on different frames.","energy"],
  recover:["Reclaim the old fittings","Take returned shelving apart at the repair desk. Log brackets, fasteners and rails that the next workshop can use. Weigh the metal sent for recycling.","materials"]}
};
let deck="grow";
const localNotes=new Map();
function showNotes(){
  $("added").hidden=!localNotes.size;
  $("notes").replaceChildren(...Array.from(localNotes.values(),note=>{
    const li=document.createElement("li");li.textContent=note;return li;
  }));
}
$("clear").onclick=()=>{localNotes.clear();showNotes()};
function plan(){
  const [need,proposal,topic]=plans[$("region").value][deck];
  $("need").textContent=need;
  $("proposal").textContent=proposal;
  $("study").textContent=DISTBit.question(topic,17769+69272*$("region").selectedIndex+deck.length*144548);
  activate("deck",deck);
  for(const el of all(".deck")) el.classList.toggle("chosen",el.id==="tower-"+deck);
}
for(const b of all("[data-deck]")) b.onclick=()=>{deck=b.dataset.deck;plan()};
$("region").onchange=plan;
$("save").onclick=()=>{
  const name=$("place").value.trim()||"Local lab";
  const rows=Object.entries(plans[$("region").value]).map(([k,[title,p]])=>k.toUpperCase()+"   /   "+title+"\n"+p);
  const text=["DIST LABS   /   "+name,"Concept brief for "+$("region").selectedOptions[0].textContent,...rows,
    "FIRST QUESTION  /  "+deck.toUpperCase()+"\n"+$("study").textContent,
    ...localNotes.values(),"Draft generated locally. Review with residents before planning a test.",
    "Record local demand, time, cost, inputs, outputs and what came back. Share the results with another lab."].join("\n\n");
  const a=document.createElement("a");
  a.download="DIST-local-brief.txt"; a.href=URL.createObjectURL(new Blob([text],{type:"text/plain;charset=utf-8"}));
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),15000);
};
const catalog={
 route:["Describe a local need in English","Can you repair our water pump?","38 of 40 synthetic test requests matched the intended team. Check the suggestion before assigning work."],
 material:["Describe a material in English","Clear glass jars from the cafe","46 of 48 synthetic examples matched. Two went to review. This model reads a description and cannot verify the material or its recyclability."],
 question:["Choose a topic for a new question","","Drafts in English from four themes and a limited vocabulary. Review the question for local relevance."],
};
const names={grow:"Growing team",make:"Fabrication team",repair:"Repair desk",recover:"Materials recovery",research:"Research team",review:"Needs human review",
 paper:"Paper and cardboard",wood:"Wood",textile:"Textile",metal:"Metal",glass:"Glass",plastic:"Plastic"};
let current="route";
let candidate=null;
function run(){
  const gen=current==="question",value=gen?$("topic").value:$("prompt").value.trim();
  const start=performance.now();
  const response=DISTBit[current](value);
  $("speed").textContent=(performance.now()-start).toFixed(2)+" ms";
  $("result").textContent=gen?response:names[response.label];
  $("attach").hidden=!!response.review;
  candidate={deck:gen?({food:"grow",water:"grow",energy:"make",materials:"recover"})[value]:
      current==="material"?"recover":({grow:"grow",make:"make",recover:"recover",repair:"make",research:deck})[response.label],
    text:gen?"Research idea — "+response:(current==="material"?"Material":"Request")+" — "+value+" → "+names[response.label]};
  $("snippet").textContent="import { "+current+" } from './"+current+".mjs'\n\nconst result = "+current+"("+JSON.stringify(value)+")\nconsole.log(result)";
}
$("attach").onclick=()=>{
  if(!candidate?.deck)return;
  localNotes.set(current,candidate.text);
  deck=candidate.deck;plan();showNotes();
  $("added").scrollIntoView({block:"center"});
  $("clear").focus({preventScroll:true});
};
$("prompt").oninput=()=>{$("attach").hidden=true};
function setModel(name){
  current=name;
  const [instruction,example,limit]=catalog[name],gen=name==="question";
  activate("model",name);
  $("moduleName").textContent=name+".mjs";
  $("moduleDownload").href="/assets/labs/"+name+".mjs";
  $("prompt").hidden=$("prompt").disabled=gen;
  $("prompt").value=example;
  $("topic").hidden=!gen;
  $("instruction").textContent=instruction;
  $("instruction").htmlFor=gen?"topic":"prompt";
  $("limits").textContent=limit;
  run();
}
$("runForm").onsubmit=e=>{e.preventDefault();run()};
$("topic").onchange=run;
for(const btn of all("[data-model]"))btn.onclick=()=>setModel(btn.dataset.model);
$("copy").onclick=async()=>{
  const b=$("copy"), label=b.firstChild;
  try{await navigator.clipboard.writeText($("snippet").textContent);label.textContent="Copied "}
  catch{
    const range=document.createRange();range.selectNodeContents($("snippet"));
    const selection=getSelection();selection.removeAllRanges();selection.addRange(range);
    label.textContent=document.execCommand("copy")?"Copied ":"Text selected ";
  }
  setTimeout(()=>label.textContent="Copy code ",1800);
};
plan();setModel("route");
})();
