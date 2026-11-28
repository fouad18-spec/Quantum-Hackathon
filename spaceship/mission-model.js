(function (root) {
  'use strict';

  const decisionTime = 95;
  const touchdownTime = 175;
  const gravity = 1.62;
  const slopeLimit = 12;
  const sensorModels = {
    classical: { groups: 8, probesPerGroup: 1, windows: 1 },
    quantum: { groups: 2, probesPerGroup: 4, windows: 1 },
    sequential: { groups: 2, probesPerGroup: 1, windows: 4 },
  };

  const terrainCases = Array.from({ length: 41 }, (_, i) => (i - 20) / 20)
    .flatMap(contrast => [-3, 0, 3].map(offset => {
      const slopes = [12 + offset + 7 * contrast, 12 + offset - 7 * contrast];
      return { phase: 0.34 * contrast, slopes, safe: slopes.map(slope => slope <= slopeLimit) };
    }));

  function positiveProbability(phase, visibility, model) {
    const n = model.probesPerGroup * model.windows;
    return (1 + visibility ** n * Math.sin(n * phase)) / 2;
  }

  function countLikelihoods(trials, probability) {
    let distribution = [1];
    for (let trial = 0; trial < trials; trial++) {
      distribution = Array.from({ length: distribution.length + 1 }, (_, count) =>
        (distribution[count] ?? 0) * (1 - probability) + (distribution[count - 1] ?? 0) * probability);
    }
    return distribution;
  }

  function evaluate(visibility, model, cases = terrainCases) {
    const likelihoods = cases.map(terrain =>
      countLikelihoods(model.groups, positiveProbability(terrain.phase, visibility, model)));
    let expected = 0;
    const policy = Array.from({ length: model.groups + 1 }, (_, count) => {
      const safeWeight = [0, 0];
      let evidence = 0;
      for (const [i, terrain] of cases.entries()) {
        const weight = likelihoods[i][count];
        evidence += weight;
        safeWeight[0] += weight * terrain.safe[0];
        safeWeight[1] += weight * terrain.safe[1];
      }
      const site = safeWeight[0] >= safeWeight[1] - 1e-12 ? 0 : 1;
      expected += safeWeight[site] / cases.length;
      return { site, safeProbability: evidence ? safeWeight[site] / evidence : 0 };
    });
    return { expected, policy };
  }

  function randomFromSeed(seed) {
    let state = seed >>> 0;
    return () => {
      state = (state + 0x6D2B79F5) >>> 0;
      let value = Math.imul(state ^ (state >>> 15), state | 1);
      value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
      return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
    };
  }

  function run(seed, visibility, comparisons, cases = terrainCases) {
    const terrain = cases[Math.floor(randomFromSeed(seed)() * cases.length)];
    const decisions = ['classical', 'quantum'].map((key, index) => {
      const model = sensorModels[key];
      const random = randomFromSeed(seed ^ (index === 0 ? 0x8965C131 : 0xBA37D3C9));
      const probability = positiveProbability(terrain.phase, visibility, model);
      const bits = Array.from({ length: model.groups }, () => Number(random() < probability));
      const count = bits.reduce((sum, bit) => sum + bit, 0);
      return { ...comparisons[key].policy[count], bits };
    });
    return { terrain, decisions };
  }

  function segment(time, duration, start, end, initialSpeed, finalSpeed) {
    const u = time / duration;
    const c = 3 * (end - start) - duration * (2 * initialSpeed + finalSpeed);
    const d = 2 * (start - end) + duration * (initialSpeed + finalSpeed);
    return {
      position: start + initialSpeed * time + u * u * (c + u * d),
      speed: initialSpeed + u * (2 * c + 3 * u * d) / duration,
      acceleration: (2 * c + 6 * u * d) / duration ** 2,
    };
  }

  function flight(time, site) {
    const approaching = time < decisionTime;
    const duration = approaching ? decisionTime : touchdownTime - decisionTime;
    const elapsed = approaching ? time : time - decisionTime;
    const x = approaching ? segment(elapsed, duration, -6400, 0, 125, 0)
      : segment(elapsed, duration, 0, site === 0 ? -1250 : 1250, 0, 0);
    const y = approaching ? segment(elapsed, duration, 12000, 2200, -155, -38)
      : segment(elapsed, duration, 2200, 0, -38, -1.5);
    const thrust = Math.hypot(x.acceleration, y.acceleration + gravity);
    return { x: x.position, altitude: Math.max(0, y.position), vx: x.speed, vy: y.speed, thrust };
  }

  const oracle = terrainCases.filter(terrain => terrain.safe.some(Boolean)).length / terrainCases.length;
  root.MissionModel = { decisionTime, touchdownTime, slopeLimit, sensorModels, oracle, evaluate, run, flight };
})(globalThis);
