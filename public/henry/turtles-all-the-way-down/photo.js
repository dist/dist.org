'use strict';
(() => {
  const panel = document.querySelector('#captions');
  const show = document.querySelector('#verdict');
  const next = document.querySelector('#next-frame');
  const reset = document.querySelector('#again-frame');
  const step = document.querySelector('#step');
  const stages = [
    ['First look','Read a caption',null],
    ['Caption 1','Read another','#caption-a'],
    ['Caption 2','What changed?','#caption-b'],
    ['Look again','Keep reading','#caption-c']
  ];
  let at = 0;
  function render(index) {
    at = index;
    const [label, action, content] = stages[at];
    step.textContent = label;
    next.textContent = action;
    reset.hidden = !at;
    if (content) show.replaceChildren(document.querySelector(content).content.cloneNode(true));
    else show.replaceChildren();
  }
  next.addEventListener('click', () => {
    if (at < stages.length-1) render(at+1);
    else {
      const stack = document.getElementById('stack');
      stack.tabIndex = -1;
      stack.focus({preventScroll:true});
      stack.scrollIntoView({block:'start'});
    }
  });
  reset.addEventListener('click', () => {
    render(0);
    next.focus({preventScroll:true});
  });
  panel.hidden = false;
})();
