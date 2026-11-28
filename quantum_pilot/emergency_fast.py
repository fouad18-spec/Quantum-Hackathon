"""Faster counterfactual generation for quantum_pilot/emergency.py.

Two changes, same physics and same results:
1. Reuse one LunarLander environment per worker instead of gym.make() for every flight
   (reset(seed=...) fully regenerates the terrain and RNG, so outcomes are unchanged).
2. Fly cases in parallel across CPU cores.

Drop-in use inside emergency.py:
    from .emergency_fast import generate_cases_fast
    x, y, traces = generate_cases_fast(d['x'], indices, seeds)   # instead of generate_cases(d, indices, seeds)
"""
import os
from concurrent.futures import ProcessPoolExecutor

import gymnasium as gym
import numpy as np

from .emergency import reset_to_state, lateral_action

_ENV = None


def _env():
    global _ENV
    if _ENV is None:
        _ENV = gym.make('LunarLander-v3')
    return _ENV


def simulate_reuse(state, schedule, seed=7000, burn_frames=8, delay=6, horizon=300):
    """Same logic as emergency.simulate, without rebuilding the environment."""
    env = _env()
    obs = reset_to_state(env, state, seed)
    reward_sum = 0.; burns = 0; max_height = float(obs[1]); reward = 0.
    for t in range(horizon):
        begin = 0 if schedule == 0 else delay
        burn = begin <= t < begin + burn_frames
        action = lateral_action(obs, burn)
        if obs[6] and obs[7]: action = 0
        burns += action == 2
        obs, reward, terminated, truncated, _ = env.step(action)
        reward_sum += float(reward); max_height = max(max_height, float(obs[1]))
        if terminated or truncated: break
    else:
        terminated = False; truncated = True
    landed = bool(terminated and reward == 100)
    return {'landed': landed, 'outcome': 'landed' if landed else ('failure' if terminated else 'timeout'),
            'reward': reward_sum, 'steps': t + 1, 'main_engine_fires': burns,
            'final_state': obs.tolist(), 'max_height': max_height}


def _case(args):
    state, seed = args
    return [simulate_reuse(state, a, int(seed)) for a in (0, 1)]


def generate_cases_fast(x, indices, seeds, workers=None):
    """Equivalent to emergency.generate_cases(d, indices, seeds); x = d['x']."""
    states = np.zeros((len(indices), 8))
    states[:, [1, 3]] = np.asarray(x)[indices][:, [1, 3]]
    jobs = list(zip(states, seeds))
    workers = workers or min(8, os.cpu_count() or 1)
    if workers == 1:
        records = [_case(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers) as pool:
            records = list(pool.map(_case, jobs, chunksize=max(1, len(jobs)//(4*workers))))
    landed = np.array([[r['landed'] for r in row] for row in records], dtype=bool)
    return states, landed, records
