const statusDot = document.getElementById('statusDot');
const connectMsg = document.getElementById('connectMsg');
const logPanel = document.getElementById('log');

document.getElementById('connectBtn').addEventListener('click', async () => {
  const ip = document.getElementById('ip').value.trim();
  const port = document.getElementById('port').value.trim() || '14560';
  connectMsg.textContent = 'connecting...';
  try {
    const res = await fetch('/api/connect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ target_ip: ip, port }),
    });
    const data = await res.json();
    connectMsg.textContent = data.ok ? `connected (system ${data.target_system})` : `error: ${data.error}`;
  } catch (e) {
    connectMsg.textContent = `error: ${e}`;
  }
});

document.querySelectorAll('button[data-attack]').forEach((btn) => {
  btn.addEventListener('click', async () => {
    const attack = btn.dataset.attack;
    const action = btn.dataset.action;
    await fetch(`/api/attack/${attack}/${action}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    });
  });
});

async function poll() {
  try {
    const res = await fetch('/api/status');
    const data = await res.json();
    statusDot.classList.toggle('on', data.connected);

    for (const name of ['jamming', 'spoofing', 'network']) {
      const el = document.getElementById(`state-${name}`);
      const running = data.attacks[name]?.running;
      el.textContent = running ? 'ACTIVE' : 'IDLE';
      el.classList.toggle('active', running);
      el.classList.toggle('idle', !running);
    }

    logPanel.innerHTML = data.log
      .map((e) => `<div>[${new Date(e.ts * 1000).toLocaleTimeString()}] ${e.msg}</div>`)
      .join('');
    logPanel.scrollTop = logPanel.scrollHeight;
  } catch (e) {
    // target/server unreachable; keep polling
  }
}

setInterval(poll, 1000);
poll();
