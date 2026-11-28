'use strict';

// Run with Node.js from the repository root: node spaceship/ring-run.js [seed]
// Model-based simulation of three independent debris fronts in an ice ring.
require('./mission-model.js');
const { evaluate, run, sensorModels } = globalThis.MissionModel;

const minimumClearance = 1.2;
const fronts = [
  { name: 'Outer rift', distance: 24, phaseScale: 0.28, meanClearance: 1.32 },
  { name: 'Shear wall', distance: 51, phaseScale: 0.34, meanClearance: 1.12 },
  { name: 'Inner breach', distance: 79, phaseScale: 0.31, meanClearance: 1.26 },
].map(front => ({
  ...front,
  cases: Array.from({ length: 61 }, (_, i) => (i - 30) / 30).flatMap(contrast =>
    [-0.5, 0, 0.5].map(offset => {
      const base = front.meanClearance + offset;
      const clearance = [Math.max(0, base - 1.5 * contrast), Math.max(0, base + 1.5 * contrast)];
      return {
        phase: front.phaseScale * contrast,
        clearance,
        safe: clearance.map(value => value >= minimumClearance),
      };
    })),
}));

function experiment(visibility) {
  const gates = fronts.map(front => ({
    ...Object.fromEntries(Object.entries(sensorModels).map(([key, model]) =>
      [key, evaluate(visibility, model, front.cases)])),
    oracle: front.cases.filter(terrain => terrain.safe.some(Boolean)).length / front.cases.length,
  }));
  const completion = Object.fromEntries(Object.keys(sensorModels).map(key =>
    [key, gates.reduce((rate, gate) => rate * gate[key].expected, 1)]));
  completion.oracle = gates.reduce((rate, gate) => rate * gate.oracle, 1);
  return { visibility, gates, completion };
}

function replay(seed, study) {
  const alive = [true, true];
  const gates = fronts.map((front, index) => {
    const frontSeed = (seed + Math.imul(index + 1, 0x9E3779B9)) >>> 0;
    const sample = run(frontSeed, study.visibility, study.gates[index], front.cases);
    const decisions = sample.decisions.map((decision, craft) => {
      if (!alive[craft]) return null;
      alive[craft] = sample.terrain.safe[decision.site];
      return { ...decision, cleared: alive[craft] };
    });
    return { ...sample.terrain, decisions };
  });
  return { seed, gates, completed: alive };
}

function showcase(study) {
  for (let seed = 0; seed < 10000; seed++) {
    const sample = replay(seed, study);
    const [outer, shear, inner] = sample.gates;
    if (outer.decisions.every(decision => decision.cleared) &&
        !shear.decisions[0].cleared && shear.decisions[1].cleared &&
        inner.decisions[1]?.cleared) return sample;
  }
  throw new Error('No showcase replay found');
}

if (require.main === module) {
  if (process.argv[2] === '--cases') {
    console.log(JSON.stringify(fronts));
    process.exit(0);
  }
  const ideal = experiment(1);
  const low = experiment(0.8);
  const seed = process.argv[2] === undefined ? null : Number(process.argv[2]);
  if (seed !== null && (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff)) {
    throw new Error('Seed must be an unsigned 32-bit integer');
  }
  console.log(JSON.stringify({
    minimumClearance,
    fronts: fronts.map(({ name, distance }) => ({ name, distance })),
    ideal: ideal.completion,
    low: low.completion,
    replay: seed === null ? showcase(ideal) : replay(seed, ideal),
  }, null, 2));
}

module.exports = { experiment, replay, showcase };
