'use strict';
(()=>{
 const $=s=>document.querySelector(s), all=s=>[...document.querySelectorAll(s)]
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
