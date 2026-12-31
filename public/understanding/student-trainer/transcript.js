'use strict';
const video = document.querySelector('video');
const lines = [...document.querySelectorAll('[data-seconds]')];
const screenBox = document.querySelector('#watch');
const statusLine = document.querySelector('#video-status');
let active;
function follow() {
  const current = lines.filter(b => Number(b.dataset.seconds) <= video.currentTime).pop();
  if (current === active) return;
  active?.removeAttribute('aria-current');
  current?.setAttribute('aria-current', 'true');
  active = current;
}
for (const line of lines) line.addEventListener('click', () => {
  video.currentTime = Number(line.dataset.seconds);
  video.play().catch(() => { statusLine.textContent = 'Use the play button to continue.'; });
  const box = screenBox.getBoundingClientRect();
  if (box.top < 0 || box.bottom > innerHeight) screenBox.scrollIntoView({block:'center'});
});
video.addEventListener('play', () => { statusLine.textContent = ''; });
video.addEventListener('timeupdate', follow);
video.addEventListener('ended', () => { active?.removeAttribute('aria-current'); active = null; });
