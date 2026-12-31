'use strict';

(() => {
  const byId = id => document.getElementById(id);
  const energy = value => value.toLocaleString('en-US') + ' MWh';
  const capacity = byId('capacity');
  const outage = byId('outage');
  function grid() {
    const each = Number(capacity.value);
    const online = outage.checked ? 3 : 4;
    const available = online * each;
    const balance = available - 36;
    const unit = each + ' MW';

    byId('mw').value = unit;
    capacity.setAttribute('aria-valuetext', unit);
    document.querySelectorAll('.plant-mw').forEach(t => t.textContent = unit);
    byId('north-label').textContent = 'North · ' + (outage.checked ? 'Offline' : unit);
    byId('supply').textContent = available + ' MW';
    byId('supply-ring').setAttribute('stroke-dasharray', Math.min(100, available / 36 * 100) + ' 100');
    byId('grid').classList.toggle('offline', outage.checked);
    byId('grid').classList.toggle('short', balance < 0);
    const lead = online + ' plants can supply ' + available + ' MW. ';
    byId('grid-result').textContent = lead + (
      balance > 0 ? 'All four towns have power, with ' + balance + ' MW in reserve.' :
      balance === 0 ? 'All four towns have power, with no reserve left.' :
      'The towns need ' + -balance + ' MW more. Raise each plant to 12 MW or bring the north plant back.'
    );
  }

  const inputs = ['build', 'upkeep', 'trips'].map(byId);
  function ledger() {
    const [build, upkeep, trips] = inputs.map(input => {
      const amount = Number(input.value);
      const unit = energy(amount);
      byId(input.id + '-value').value = unit;
      input.setAttribute('aria-valuetext', unit);
      return amount;
    });

    const cost = build + 20 * upkeep;
    const saved = 20 * trips;
    const net = saved - cost;
    const max = Math.max(cost, saved);
    byId('net').textContent = energy(Math.abs(net));
    byId('direction').textContent = net > 0 ? 'less energy over 20 years' :
      net < 0 ? 'more energy over 20 years' : 'difference over 20 years';
    byId('balance').classList.toggle('short', net < 0);
    byId('payback').textContent = trips <= upkeep ?
      'Annual savings never cover the extra construction.' :
      net < 0 ? 'The four factories do not break even within 20 years.' :
      'The four factories break even in year ' + Math.ceil(build / (trips - upkeep)) + '.';
    byId('cost').textContent = energy(cost);
    byId('savings').textContent = energy(saved);
    byId('cost-bar').style.width = (100 * cost / max) + '%';
    byId('saved-bar').style.width = (100 * saved / max) + '%';
  }

  capacity.addEventListener('input', grid);
  outage.addEventListener('change', grid);
  inputs.forEach(input => input.addEventListener('input', ledger));
  byId('reset').addEventListener('click', () => {
    inputs.forEach(input => input.value = input.defaultValue);
    ledger();
  });
  function refresh() { grid(); ledger(); }
  refresh();
  window.addEventListener('pageshow', refresh);
  document.querySelectorAll('.interactive, #reset').forEach(el => el.hidden = false);
})();
