const statusDot = document.getElementById('statusDot');
const connText = document.getElementById('connText');
const logPanel = document.getElementById('log');
const missionSelect = document.getElementById('missionSelect');
const resultPanel = document.getElementById('resultPanel');
const launchBtn = document.getElementById('launchBtn');

async function loadMissions() {
  const res = await fetch('/api/missions');
  const missions = await res.json();
  missionSelect.innerHTML = missions.map((m) => `<option value="${m}">${m}</option>`).join('');
}

const bridgeDot = document.getElementById('bridgeDot');
const bridgeMsg = document.getElementById('bridgeMsg');
const openBridgeBtn = document.getElementById('openBridgeBtn');

async function loadNetworkInfo() {
  const res = await fetch('/api/network-info');
  const info = await res.json();
  document.getElementById('lanIp').textContent = info.lan_ip || '(could not detect -- use ifconfig)';
  document.getElementById('attackerPort').textContent = info.attacker_port;
  document.getElementById('setupCmd').textContent = info.setup_command;
  bridgeDot.classList.toggle('on', info.bridge_open);
  bridgeMsg.textContent = info.bridge_open ? 'bridge is open' : 'bridge not open yet';
}

openBridgeBtn.addEventListener('click', async () => {
  openBridgeBtn.disabled = true;
  bridgeMsg.textContent = 'opening...';
  try {
    const res = await fetch('/api/network/open-bridge', { method: 'POST' });
    const data = await res.json();
    if (data.ok) {
      bridgeDot.classList.add('on');
      bridgeMsg.textContent = data.already_open ? 'already open' : 'opened';
    } else {
      bridgeMsg.textContent = `error: ${data.error}`;
    }
  } catch (e) {
    bridgeMsg.textContent = `error: ${e}`;
  }
  openBridgeBtn.disabled = false;
});

launchBtn.addEventListener('click', async () => {
  const mission = missionSelect.value;
  if (!mission) {
    alert('No mission selected');
    return;
  }
  const res = await fetch('/api/mission/start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mission }),
  });
  const data = await res.json();
  if (!data.ok) alert(`Could not start: ${data.error}`);
});

document.getElementById('stopBtn').addEventListener('click', async () => {
  await fetch('/api/mission/stop', { method: 'POST' });
});

async function poll() {
  try {
    const res = await fetch('/api/status');
    const data = await res.json();

    statusDot.classList.toggle('on', data.running);
    connText.textContent = data.running ? `flying: ${data.mission}` : 'idle';
    launchBtn.disabled = data.running;

    if (data.last_timeline) {
      resultPanel.style.display = 'block';
      resultPanel.innerHTML = `<b>Last flight:</b> mission_completed=${data.last_timeline.mission_completed}, ` +
        `total_elapsed_s=${(data.last_timeline.total_elapsed_s || 0).toFixed(1)}`;
    }

    logPanel.innerHTML = data.log
      .map((e) => `<div>[${new Date(e.ts * 1000).toLocaleTimeString()}] ${e.msg}</div>`)
      .join('');
    logPanel.scrollTop = logPanel.scrollHeight;
  } catch (e) {
    connText.textContent = 'dashboard server unreachable';
  }
}

loadMissions();
loadNetworkInfo();
setInterval(poll, 1000);
poll();
