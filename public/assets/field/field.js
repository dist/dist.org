'use strict';
(()=>{
 const $=s=>document.querySelector(s), all=s=>[...document.querySelectorAll(s)]
 const toggle=$('#field-toggle'),menu=$('#field-menu')
 function nav(show){
   toggle.setAttribute('aria-expanded',String(show))
   toggle.setAttribute('aria-label',show?'Close menu':'Open menu')
   menu.classList.toggle('open',show)
 }
 toggle.addEventListener('click',()=>nav(!menu.classList.contains('open')))
 document.addEventListener('click',e=>{if(!toggle.contains(e.target))nav(false)})
 document.addEventListener('keydown',e=>{if(e.key==='Escape'&&menu.classList.contains('open')){nav(false);toggle.focus()}})
 document.addEventListener('focusin',e=>{if(!e.target.closest('.field-nav'))nav(false)})
 matchMedia('(max-width: 980px)').addEventListener('change',()=>nav(false))
 document.documentElement.classList.add('enhanced')
 const slides=all('.feature')
 if(slides.length){
   let i=0
   $('.slide-tools').hidden=false
   for(const b of all('[data-step]'))b.addEventListener('click',()=>{
     slides[i].hidden=true
     i=(i+Number(b.dataset.step)+slides.length)%slides.length
     slides[i].hidden=false
     $('#slide-no').textContent=('0'+(i+1)).slice(-2)
     $('.meter b').style.width=(i+1)*100/slides.length+'%'
   })
 }
 const search=$('#lookup'),category=$('#category')
 if(search){
   const normalize=s=>s.toLowerCase().replace(/[^a-z0-9]+/g,' ').trim()
   const entries=all('.entry').map(el=>({el,keys:normalize([el.textContent,el.dataset.keywords,el.closest('.shelf').querySelector('h2').textContent].join(' '))}))
   function update(){
     const terms=normalize(search.value).split(' ')
     let count=0
     for(const {el,keys} of entries){
       el.hidden=(category.value&&el.closest('.shelf').id!==category.value)||!terms.every(t=>keys.includes(t))
       if(!el.hidden)count++
     }
     for(const shelf of all('.shelf'))shelf.hidden=!shelf.querySelector('.entry:not([hidden])')
     $('#matches').textContent=count?count+(count===1?' project':' projects'):'No matches. Try a shorter search or clear the filters.'
   }
   function clear(){search.value=category.value='';update()}
   $('#reset-search').onclick=()=>{clear();search.focus()}
   search.oninput=category.onchange=update
   window.addEventListener('hashchange',()=>{if(location.hash){clear();document.getElementById(location.hash.slice(1))?.scrollIntoView()}})
   $('#filters').hidden=false
   update()
 }
})();
