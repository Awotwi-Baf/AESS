const statusDot = document.getElementById('statusDot');
const connText = document.getElementById('connText');
const logPanel = document.getElementById('log');
const missionSelect = document.getElementById('missionSelect');
const resultPanel = document.getElementById('resultPanel');

async function loadMissions() {
  const res = await fetch('/api/missions');
  const missions = await res.json();
  missionSelect.innerHTML = missions.map((m) => `<option value="${m}">${m}</option>`).join('');
}

document.querySelectorAll('.scenario-card').forEach((btn) => {
  btn.addEventListener('click', async () => {
    const scenario = btn.dataset.scenario;
    const mission = missionSelect.value;
    if (!mission) {
      alert('No mission selected');
      return;
    }
    const res = await fetch('/api/scenario/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scenario, mission, duration: 20 }),
    });
    const data = await res.json();
    if (!data.ok) alert(`Could not start: ${data.error}`);
  });
});

document.getElementById('stopBtn').addEventListener('click', async () => {
  await fetch('/api/scenario/stop', { method: 'POST' });
});

async function poll() {
  try {
    const res = await fetch('/api/status');
    const data = await res.json();

    statusDot.classList.toggle('on', data.running);
    connText.textContent = data.running
      ? `running: ${data.scenarios[data.scenario]} (${data.mission})`
      : 'idle';

    document.querySelectorAll('.scenario-card').forEach((btn) => {
      btn.disabled = data.running;
    });

    if (data.last_timeline) {
      resultPanel.style.display = 'block';
      resultPanel.innerHTML = `<b>Last flight:</b> scenario=${data.last_timeline.scenario}, ` +
        `mission_completed=${data.last_timeline.mission_completed}, ` +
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
setInterval(poll, 1000);
poll();
