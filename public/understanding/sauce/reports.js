'use strict';
(() => {
  const toggle = document.getElementById('reports');
  const notes = document.querySelectorAll('.astra');
  toggle.hidden = false;
  toggle.addEventListener('click', () => {
    const hide = !notes[0].hidden;
    notes.forEach(note => { note.hidden = hide; });
    toggle.textContent = hide ? 'Show Astra’s reflections' : 'Hide Astra’s reflections';
  });
})();
