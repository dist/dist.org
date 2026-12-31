// Leave the whole illustrated story readable if scripting is unavailable.
(() => {
  const book = document.querySelector('.book');
  const leaves = [...book.querySelectorAll('.story-leaf')];
  const back = book.querySelectorAll('[data-prev]');
  const forward = book.querySelectorAll('[data-next]');
  const position = book.querySelector('.page-number');
  let page = 0;
  function show(index) {
    page = index;
    leaves.forEach((leaf, i) => { leaf.hidden = i !== page; });
    position.textContent = (page + 1) + ' / ' + leaves.length;
    forward.forEach(button => {
      button.firstChild.nodeValue = page === leaves.length - 1 ? 'Read again ' : 'Next page ';
    });
    back.forEach(button => {
      if (page === 0 && button === document.activeElement) {
        button.parentElement.querySelector('[data-next]').focus({preventScroll:true});
      }
      button.disabled = page === 0;
    });
  }
  function turn(to) {
    show(to);
    const top = book.getBoundingClientRect().top;
    if (top < -1 || top > 90) book.scrollIntoView({block:'start',behavior:'instant'});
  }
  book.classList.add('paged');
  book.querySelectorAll('.turn,.book-bottom').forEach(row => row.hidden = false);
  back.forEach(button => button.addEventListener('click', () => turn(page - 1)));
  forward.forEach(button => button.addEventListener('click', () => turn((page + 1) % leaves.length)));
  book.addEventListener('keydown', event => {
    if (event.altKey || event.metaKey || event.ctrlKey) return;
    if (event.key === 'ArrowLeft' && page > 0) turn(page - 1);
    else if (event.key === 'ArrowRight' && page < leaves.length - 1) turn(page + 1);
    else return;
    event.preventDefault();
  });
  show(0);
})();
