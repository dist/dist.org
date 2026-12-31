'use strict';
(() => {
  const bridge = document.querySelector('#golden-bridge');
  const images = [...bridge.querySelectorAll('.bridge-views img')];
  const choices = [...bridge.querySelectorAll('[data-view]')];
  const language = bridge.querySelector('#bridge-language');
  const expand = bridge.querySelector('#bridge-expand');
  const large = document.querySelector('#art img');
  const title = document.querySelector('title');
  const views = ['#golden-bridge','#golden-hour'];
  const en = images.map(image => image.alt);
  const vn = ['Hai bàn tay khổng lồ nâng đỡ Cầu Vàng trên rừng cây. Du khách che ô bước trên mặt cầu ướt mưa.',
    'Ánh nắng tràn qua núi, nhuộm vàng cây cầu giữa hai bàn tay khổng lồ.'];
  const active = () => views.includes(location.hash);
  function display(gold) {
    const vi = document.documentElement.lang === 'vi';
    bridge.classList.toggle('gold', gold);
    images.forEach((image,i) => {
      const selected = i === Number(gold);
      image.alt = (vi ? vn : en)[i];
      image.setAttribute('aria-hidden', String(!selected));
      choices[i].setAttribute('aria-pressed', String(selected));
    });
    if (active()) title.textContent = vi ? 'Đôi tay giữa trời · Cầu Vàng | DIST.org' : 'Hands in the Sky · Golden Bridge | DIST.org';
    language.setAttribute('aria-label', vi ? 'Chuyển sang tiếng Anh' : 'Switch to Vietnamese');
    expand.setAttribute('aria-label',vi ? 'Xem toàn bộ tranh' : 'View full illustration');
    bridge.querySelector('.bridge-choices').setAttribute('aria-label',vi ? 'Chọn khung cảnh' : 'Choose a view');
  }
  function sync() {
    display(location.hash === '#golden-hour');
    if (active()) images.forEach(image => { image.loading = 'eager'; });
  }
  choices.forEach((choice,i) => {
    choice.addEventListener('click', () => {
      history.replaceState(history.state, '', views[i]);
      display(Boolean(i));
    });
  });
  const mainLanguage = document.querySelector('#language');
  language.addEventListener('click', () => mainLanguage.click());
  mainLanguage.addEventListener('click', () => display(bridge.classList.contains('gold')));
  expand.addEventListener('click', () => {
    const image = images[Number(bridge.classList.contains('gold'))];
    const oldAlt = large.alt;
    large.src = image.src;
    large.alt = image.alt;
    large.closest('dialog').addEventListener('close', () => { large.alt = oldAlt; }, {once:true});
    large.closest('dialog').showModal();
  });
  window.addEventListener('hashchange',sync);
  sync();
})();
