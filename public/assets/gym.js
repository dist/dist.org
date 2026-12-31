'use strict';
(() => {
  const members = document.getElementById('members');
  const threshold = document.getElementById('break-even');
  const currency = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 });
  const costs = 96000, perMember = 60;
  function estimate() {
    const n = members.valueAsNumber;
    const net = n * perMember;
    const balance = net - costs;
    document.getElementById('count').textContent = n.toLocaleString('en-US');
    document.getElementById('dues').textContent = currency.format(net);
    document.getElementById('result').textContent = balance === 0 ? 'Break-even' :
      currency.format(Math.abs(balance)) + (balance > 0 ? ' left over' : ' shortfall');
    document.getElementById('outlook').textContent = balance < 0 ?
      'The site would need more funding or fewer future slots. Keep confirmed visits free.' :
      'Dog care stays free. This estimate covers monthly operations only.';
  }
  members.addEventListener('input', estimate);
  threshold.addEventListener('click', () => {
    members.value = costs / perMember;
    estimate();
    members.focus();
  });
  estimate();
  document.getElementById('controls').hidden = threshold.hidden = false;
})();
