'use strict';
(()=>{
 const button=document.getElementById('dc-toggle'),nav=document.getElementById('dc-nav'),sites=document.getElementById('dc-sites')
 const show=open=>{
   button.setAttribute('aria-expanded',String(open))
   button.setAttribute('aria-label',open?'Close menu':'Open menu')
   nav.classList.toggle('dc-visible',open)
   if(!open)sites.open=false
 }
 button.addEventListener('click',()=>show(!nav.classList.contains('dc-visible')))
 document.addEventListener('click',e=>{
   if(button.contains(e.target))return
   if(!sites.contains(e.target))sites.open=false
   if(!nav.contains(e.target)||e.target.closest('a'))show(false)
 })
 document.addEventListener('focusin',e=>{
   if(e.target===document.body||e.target===document.documentElement)return
   if(!sites.contains(e.target))sites.open=false
   if(!e.target.closest('.dc-head'))show(false)
 })
 document.addEventListener('keydown',e=>{
   if(e.key!=='Escape')return
   if(sites.open){sites.open=false;sites.querySelector('summary').focus()}
   else if(nav.classList.contains('dc-visible')){show(false);button.focus()}
 })
 matchMedia('(max-width:850px)').addEventListener('change',()=>show(false))
 document.documentElement.classList.add('dc-js')
 const legacy=()=>{
   if(document.body.classList.contains('dc-net-home')&&/^#(canvas|touch|gestures|joy|trainer|change|peppering)-film$/.test(location.hash)){
    location.replace('/the/'+location.hash)
   }
 }
 legacy()
 window.addEventListener('hashchange',legacy)
})();
