'use strict';
const bench = document.querySelector('.bench');
const sides = bench.querySelectorAll('button');
sides.forEach((button, index) => button.addEventListener('click', () => {
  bench.classList.toggle('opposite', index === 1);
  sides.forEach(side => side.setAttribute('aria-pressed', String(side === button)));
  document.querySelector('#view').textContent = index === 1
    ? 'The son’s left is the end without the knot.'
    : 'The father’s left is the end with the knot.';
}));
