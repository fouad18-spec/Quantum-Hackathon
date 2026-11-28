'use strict';

const { decisionTime, touchdownTime, sensorModels, oracle, evaluate, run, flight } = MissionModel;
const element = id => document.getElementById(id);
const seedInput = element('seed');
const visibilityInput = element('visibility');
const timeline = element('timeline');
const launch = element('launch');
const sites = ['West', 'East'];
const panels = [
  { key: 'classical', color: '#ffcd88' },
  { key: 'quantum', color: '#8aecd5' },
].map(panel => ({ ...panel, context: element(`${panel.key}-view`).getContext('2d'),
  status: element(`${panel.key}-status`), telemetry: element(`${panel.key}-telemetry`) }));
const stars = Array.from({ length: 102 }, (_, i) => [(i * 133.73) % 800, (i * i * 17.83) % 345, i % 11 === 0 ? 1.6 : 0.75]);
const terrainProfile = [
  [-8800, 40], [-8300, 370], [-7200, 570], [-6600, 225], [-5900, 340], [-4900, 95], [-4000, 220],
  [-3200, 410], [-2500, 120], [-1770, 55], [-1500, 0], [-1000, 0], [-750, 55], [-340, 200],
  [0, 310], [440, 195], [780, 70], [1000, 0], [1500, 0], [1840, 85], [2500, 300], [3250, 515], [4300, 250],
];

let visibility;
let comparisons;
let mission;
let seed = 1;
let time = 0;
let animation = 0;
let previousFrame;

function fillText(context, text, x, y, color = '#a9b8d0', font = '15px Consolas, monospace') {
  context.fillStyle = color;
  context.font = font;
  context.fillText(text, x, y);
}

function drawCraft(context, x, y, color, flying, thrust) {
  context.save();
  context.translate(x, y);
  if (flying) {
    const plume = 12 + 10 * thrust + 3 * Math.sin(time * 19);
    const gradient = context.createLinearGradient(0, 6, 0, plume + 8);
    gradient.addColorStop(0, '#ffebaf');
    gradient.addColorStop(0.25, '#ff976b');
    gradient.addColorStop(1, '#ff426000');
    context.fillStyle = gradient;
    context.beginPath();
    context.moveTo(-6, 8);
    context.quadraticCurveTo(-5, 16, 0, plume + 8);
    context.quadraticCurveTo(5, 16, 6, 8);
    context.fill();
  }
  context.strokeStyle = color;
  context.fillStyle = '#18273e';
  context.lineWidth = 2;
  context.beginPath();
  context.moveTo(-12, 9);
  context.lineTo(-13, -5);
  context.lineTo(-8, -12);
  context.lineTo(8, -12);
  context.lineTo(13, -5);
  context.lineTo(12, 9);
  context.closePath();
  context.fill();
  context.stroke();
  context.beginPath();
  context.moveTo(-10, 8);
  context.lineTo(-19, 17);
  context.lineTo(-23, 17);
  context.moveTo(10, 8);
  context.lineTo(19, 17);
  context.lineTo(23, 17);
  context.stroke();
  context.fillStyle = color;
  context.fillRect(-5, -6, 10, 4);
  context.restore();
}

function drawScene(context, color, decision) {
  const committed = time >= decisionTime;
  const finished = time >= touchdownTime;
  const viewProgress = Math.min(1, Math.max(0, (time - 60) / 65));
  const zoom = viewProgress * viewProgress * (3 - 2 * viewProgress);
  const minX = -7620 + zoom * 4400;
  const maxX = 2600 + zoom * 420;
  const maxY = 13400 - zoom * 10300;
  const ground = 369;
  const mapX = x => 34 + (x - minX) * 732 / (maxX - minX);
  const mapY = y => ground - y * 331 / maxY;
  const sky = context.createLinearGradient(0, 0, 0, ground);
  sky.addColorStop(0, '#070b19');
  sky.addColorStop(1, '#202d48');
  context.fillStyle = sky;
  context.fillRect(0, 0, 800, 440);
  context.fillStyle = '#adc3e971';
  for (const [x, y, radius] of stars) context.fillRect(x, y, radius, radius);

  const gridStep = zoom > 0.68 ? 1000 : 4000;
  for (let altitude = gridStep; altitude < maxY; altitude += gridStep) {
    const y = mapY(altitude);
    context.fillStyle = '#8da8d222';
    context.fillRect(34, y, 732, 1);
    fillText(context, `${altitude / 1000} km`, 16, y - 7, '#9aaeca');
  }
  context.beginPath();
  terrainProfile.forEach(([x, y], index) => context[index === 0 ? 'moveTo' : 'lineTo'](mapX(x), mapY(y)));
  context.lineTo(840, 440);
  context.lineTo(-40, 440);
  context.closePath();
  const surface = context.createLinearGradient(0, 320, 0, 440);
  surface.addColorStop(0, '#51617b');
  surface.addColorStop(1, '#192236');
  context.fillStyle = surface;
  context.fill();
  context.strokeStyle = '#697c9b';
  context.lineWidth = 1;
  context.stroke();

  for (const [site, label] of sites.entries()) {
    const x = mapX(site === 0 ? -1250 : 1250);
    const selected = committed && site === decision.site;
    const marker = finished ? (mission.terrain.safe[site] ? '#91efb5' : '#ffaaa8') : selected ? color : '#a9b8d0';
    context.fillStyle = marker;
    context.fillRect(x - 18, ground - 2, 36, 3);
    context.textAlign = 'center';
    fillText(context, label.toUpperCase(), x, ground + 25, marker, 'bold 18px Consolas, monospace');
    if (finished) fillText(context, `${mission.terrain.slopes[site].toFixed(1)}° slope`, x, ground + 47, marker);
    context.textAlign = 'left';
  }

  const firstVisible = Math.max(0, decisionTime * zoom - 24);
  function path(site, start, end, stroke, dashed) {
    context.strokeStyle = stroke;
    context.lineWidth = dashed ? 1.5 : 2.5;
    context.setLineDash(dashed ? [6, 7] : []);
    context.beginPath();
    for (let index = 0; index <= 80; index++) {
      const point = flight(start + (end - start) * index / 80, site);
      context[index === 0 ? 'moveTo' : 'lineTo'](mapX(point.x), mapY(point.altitude));
    }
    context.stroke();
    context.setLineDash([]);
  }
  path(0, firstVisible, decisionTime, '#b2c5e780', true);
  path(0, decisionTime, touchdownTime, '#b2c5e780', true);
  path(1, decisionTime, touchdownTime, '#b2c5e780', true);
  path(decision.site, Math.min(time, firstVisible), time, color, false);
  const checkpoint = flight(decisionTime, 0);
  const gateX = mapX(checkpoint.x);
  const gateY = mapY(checkpoint.altitude);
  context.strokeStyle = '#c0cde6';
  context.strokeRect(gateX - 4, gateY - 4, 8, 8);
  fillText(context, 'SENSOR CHECKPOINT', gateX + 12, gateY - 7);

  const state = flight(time, decision.site);
  drawCraft(context, mapX(state.x), mapY(state.altitude) - 17, color, !finished, state.thrust);
  return state;
}

function render() {
  const committed = time >= decisionTime;
  const finished = time >= touchdownTime;
  const phase = finished ? 'Touchdown' : committed ? 'Divert & land' : 'Powered approach';
  const wholeSeconds = Math.floor(time);
  element('phase').textContent = phase;
  element('clock').textContent = `T+ ${String(Math.floor(wholeSeconds / 60)).padStart(2, '0')}:${String(wholeSeconds % 60).padStart(2, '0')}`;
  timeline.value = time;
  launch.textContent = animation ? 'Pause' : finished ? 'Replay' : time > 0 ? 'Resume' : 'Launch';

  for (const [index, panel] of panels.entries()) {
    const decision = mission.decisions[index];
    const state = drawScene(panel.context, panel.color, decision);
    const safe = mission.terrain.safe[decision.site];
    const status = finished ? safe ? 'Safe touchdown' : 'Slope limit exceeded'
      : committed ? `Diverting ${sites[decision.site].toLowerCase()}` : 'Approaching';
    if (panel.status.textContent !== status) {
      panel.status.textContent = status;
      panel.status.className = `status${finished ? safe ? ' safe' : ' unsafe' : ''}`;
    }
    const readout = committed
      ? `Readout ${decision.bits.join(' ')} · ${Math.round(decision.safeProbability * 100)}% posterior site safety`
      : 'Sensing begins at 2.2 km';
    const altitude = state.altitude >= 1000 ? `${(state.altitude / 1000).toFixed(2)} km` : `${Math.round(state.altitude)} m`;
    panel.telemetry.replaceChildren(
      `${altitude} altitude · ${Math.abs(state.vy).toFixed(1)} m/s descent · ${finished ? '0.0' : state.thrust.toFixed(1)} m/s² thrust`,
      document.createElement('br'), readout);
  }
}

function stop() {
  cancelAnimationFrame(animation);
  animation = 0;
  previousFrame = undefined;
}

function animate(timestamp) {
  if (previousFrame !== undefined) {
    time = Math.min(touchdownTime, time + (timestamp - previousFrame) / 1000 * parseInt(element('speed').value, 10));
  }
  previousFrame = timestamp;
  if (time < touchdownTime) animation = requestAnimationFrame(animate);
  else stop();
  render();
}

function loadMission(newSeed, description = '') {
  stop();
  time = 0;
  seed = newSeed;
  seedInput.value = seed;
  mission = run(seed, visibility, comparisons);
  element('scenario').textContent = description || `Seed ${seed} · One shared terrain, two sampled sensor readouts`;
  render();
}

function refreshExperiment() {
  visibility = Number(visibilityInput.value) / 100;
  comparisons = Object.fromEntries(Object.entries(sensorModels).map(([key, model]) => [key, evaluate(visibility, model)]));
  for (const [key, result] of Object.entries(comparisons)) element(`${key}-rate`).textContent = `${(result.expected * 100).toFixed(1)}%`;
  element('oracle-rate').textContent = `${(oracle * 100).toFixed(1)}%`;
  element('visibility-value').value = `${visibilityInput.value}%`;
  const gap = (comparisons.quantum.expected - comparisons.classical.expected) * 100;
  const difference = Math.abs(gap) < 0.05 ? '0.0' : `${gap > 0 ? '+' : '−'}${Math.abs(gap).toFixed(1)}`;
  element('comparison').textContent = `Quantum minus classical: ${difference} percentage points across the modeled terrain. The sequential probe case spends four times the sensing time.`;
  loadMission(seed);
}

launch.addEventListener('click', () => {
  if (animation) stop();
  else {
    if (time >= touchdownTime) time = 0;
    animation = requestAnimationFrame(animate);
  }
  render();
});
element('restart').addEventListener('click', () => { stop(); time = 0; render(); });
timeline.addEventListener('input', () => { stop(); time = Number(timeline.value); render(); });
element('seed-form').addEventListener('submit', event => { event.preventDefault(); loadMission(Number(seedInput.value)); });
element('next').addEventListener('click', () => loadMission((seed + 1) >>> 0));
element('split').addEventListener('click', () => {
  for (let offset = 1; offset <= 10000; offset++) {
    const candidate = (seed + offset) >>> 0;
    const trial = run(candidate, visibility, comparisons);
    const [classical, quantum] = trial.decisions;
    if (trial.terrain.safe[classical.site] === trial.terrain.safe[quantum.site]) continue;
    loadMission(candidate, `Seed ${candidate} · Selected because the two touchdown outcomes differ`);
    return;
  }
  element('scenario').textContent = `Seed ${seed} · No different outcomes found in the next 10,000 seeds at this visibility.`;
});
visibilityInput.addEventListener('input', refreshExperiment);
refreshExperiment();
