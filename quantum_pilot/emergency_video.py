"""Side-by-side video of one frozen emergency case: Program A (burn now) vs Program B (burn later).

Both panels are real LunarLander-v3 flights from the same saved start state and seed.
The caption shows how often each sensing system picks the program that lands
(exact values from the frozen confirmation). Reads repo files only; writes one .mp4.

    python -m quantum_pilot.emergency_video                 # case 81 (a "must burn now" case)
    python -m quantum_pilot.emergency_video --case 5 --out demo.mp4
    python -m quantum_pilot.emergency_video --list          # cases where the two programs differ
"""
import argparse
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .emergency import reset_to_state, lateral_action

ROOT = Path('results_sensor/emergency')


def fly_frames(state, schedule, seed, burn_frames=8, delay=6, horizon=300):
    env = gym.make('LunarLander-v3', render_mode='rgb_array')
    obs = reset_to_state(env, state, seed); frames = []; reward = 0.; terminated = False
    for t in range(horizon):
        begin = 0 if schedule == 0 else delay
        action = lateral_action(obs, begin <= t < begin + burn_frames)
        if obs[6] and obs[7]: action = 0
        obs, reward, terminated, truncated, _ = env.step(action)
        frames.append(env.render())
        if terminated or truncated: break
    env.close()
    return frames, bool(terminated and reward == 100)


def font(size, bold=False):
    for path in ['C:/Windows/Fonts/segoeuib.ttf' if bold else 'C:/Windows/Fonts/segoeui.ttf',
                 '/System/Library/Fonts/Supplemental/Arial Bold.ttf' if bold else '/System/Library/Fonts/Supplemental/Arial.ttf',
                 f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf"]:
        if Path(path).exists(): return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--case', type=int, default=81)
    p.add_argument('--out', default=None)
    p.add_argument('--list', action='store_true')
    a = p.parse_args()
    v = np.load(ROOT / 'dataset_confirmation.npz')
    y, qp, pp = v['success'], v['quantum_probabilities'], v['product_probabilities']
    q_ok = (qp * y).sum(1) / qp.sum(1); c_ok = (pp * y).sum(1) / pp.sum(1)
    if a.list:
        for i in np.flatnonzero(y[:, 0] != y[:, 1]):
            print(f"case {i:3d}: lands only with {'A (now)' if y[i,0] else 'B (later)'}  quantum right {q_ok[i]:.0%}  classical right {c_ok[i]:.0%}")
        return
    i = a.case; state = v['states'][i]; seed = int(v['seeds'][i])
    runs = [fly_frames(state, s, seed) for s in (0, 1)]
    big, small = font(18, True), font(15)
    out = Path(a.out or f'emergency_demo_case{i}.mp4')
    n = max(len(f) for f, _ in runs) + 40
    names = ['PROGRAM A: BURN NOW', 'PROGRAM B: BURN 6 FRAMES LATER']
    with imageio.get_writer(out, fps=30, codec='libx264', macro_block_size=1, quality=7) as w:
        for t in range(n):
            panels = []
            for k, (frames, landed) in enumerate(runs):
                panel = Image.new('RGB', (600, 500), (12, 18, 36)); panel.paste(Image.fromarray(frames[min(t, len(frames) - 1)]), (0, 70))
                d = ImageDraw.Draw(panel); d.text((16, 10), names[k], font=big, fill='#7fe3d0' if k == 0 else '#fcb969')
                status = 'descending...' if t < len(frames) - 1 else ('LANDED SAFELY' if landed else 'CRASHED')
                d.text((16, 40), status, font=big, fill='white' if status == 'descending...' else ('#6ee26e' if landed else '#ff6b6b'))
                panels.append(np.asarray(panel))
            bar = Image.new('RGB', (1200, 70), (24, 30, 52)); d = ImageDraw.Draw(bar)
            d.text((16, 8), f'Frozen test case {i}: height {state[1]:.3f}, descent rate {state[3]:.3f}. Only one program can be chosen.', font=small, fill='white')
            d.text((16, 36), f'Chance of choosing the landing program:  entangled (GHZ) sensors {q_ok[i]:.0%}   |   best independent sensors {c_ok[i]:.0%}', font=small, fill='#ffe08a')
            full = Image.new('RGB', (1200, 570)); full.paste(Image.fromarray(np.concatenate(panels, 1)), (0, 0)); full.paste(bar, (0, 500))
            w.append_data(np.asarray(full))
    print(out, ['landed' if l else 'crashed' for _, l in runs])


if __name__ == '__main__':
    main()
