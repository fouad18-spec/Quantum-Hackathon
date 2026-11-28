"""Live emergency demo: each sensor system takes ONE real (randomly sampled) measurement,
commits to burn-now or burn-later, and the lander is then flown in LunarLander physics.

Unlike `emergency confirm` (exact expected rates), this shows what actually happens flight
by flight, like a deployed device. Reads the frozen repo files; never writes over them.

    python -m quantum_pilot.live_demo                 # 256 frozen test emergencies, measurement seed 1
    python -m quantum_pilot.live_demo --runs 20       # repeat with 20 measurement seeds, show the spread
"""
import argparse
from pathlib import Path

import numpy as np

try:
    from .emergency_fast import simulate_reuse as fly
except ImportError:  # pragma: no cover
    from .emergency import simulate as fly

ROOT = Path('results_sensor/emergency')


def load(path=ROOT / 'dataset_confirmation.npz'):
    v = np.load(path)
    return v['states'], v['seeds'], v['quantum_probabilities'], v['product_probabilities']


def outcome_table(states, seeds):
    """Fly both programs once per emergency (512 flights); every live run reuses this table."""
    return np.array([[fly(s, a, int(sd))['landed'] for a in (0, 1)] for s, sd in zip(states, seeds)])


def run(table, qp, pp, measurement_seed, verbose=True):
    rng = np.random.default_rng(measurement_seed)
    n = len(table)
    # One shot each: outcome 0 = burn now, 1 = burn later (probabilities never reach the controller).
    qd = (rng.random(n) >= qp[:, 0] / qp.sum(1)).astype(int)
    cd = (rng.random(n) >= pp[:, 0] / pp.sum(1)).astype(int)
    q = table[np.arange(n), qd]; c = table[np.arange(n), cd]
    if verbose:
        diff = np.flatnonzero(qd != cd)
        print(f'\n{n} emergencies, measurement seed {measurement_seed}')
        print(f'  entangled (GHZ) sensors : {q.sum():3d} safe landings ({q.mean():.1%})')
        print(f'  independent sensors     : {c.sum():3d} safe landings ({c.mean():.1%})')
        print(f'  the two systems chose differently in {len(diff)} emergencies:')
        print(f'    only quantum landed {int((q & ~c)[diff].sum())}, only classical landed {int((c & ~q)[diff].sum())}, same outcome {int((q == c)[diff].sum())}')
    return q.mean(), c.mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', type=int, default=1)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--data', default=str(ROOT / 'dataset_confirmation.npz'))
    a = p.parse_args()
    states, seeds, qp, pp = load(a.data)
    table = outcome_table(states, seeds)
    res = np.array([run(table, qp, pp, a.seed + r, verbose=a.runs <= 3) for r in range(a.runs)])
    gap = 100 * (res[:, 0] - res[:, 1])
    print(f'\nOver {a.runs} measurement seed(s): quantum {res[:,0].mean():.2%}, classical {res[:,1].mean():.2%}, '
          f'gap {gap.mean():+.2f} pts (min {gap.min():+.2f}, max {gap.max():+.2f}); quantum ahead in {(gap > 0).sum()}/{a.runs} runs, tied in {(gap == 0).sum()}.')
    print('Expected (exact) values from the frozen confirmation: quantum 85.94%, classical 84.01%, gap +1.92 pts.')


if __name__ == '__main__':
    main()
