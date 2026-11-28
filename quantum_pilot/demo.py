"""Record genuine paired policy rollouts with readable telemetry."""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .data import transform
from .experiment import load_policy

ACTIONS = ['COAST', 'LEFT ENGINE', 'MAIN ENGINE', 'RIGHT ENGINE']


@torch.no_grad()
def record(seed, qname, selected, root):
    names = [qname, 'mlp']
    policies = [load_policy(root/f'{name}_{selected[name]}.pt') for name in names]
    envs = [gym.make('LunarLander-v3',render_mode='rgb_array') for _ in names]
    obs = [e.reset(seed=seed)[0] for e in envs]
    totals, done, labels, traces = [0.,0.], [False,False], ['READY']*2, [[],[]]
    font_path = Path('C:/Windows/Fonts/consola.ttf')
    font = ImageFont.truetype(str(font_path),20) if font_path.exists() else ImageFont.load_default()
    path = root/f'demo_seed_{seed}.mp4'
    frames = 0
    with imageio.get_writer(path, fps=50, codec='libx264', quality=7, macro_block_size=1) as writer:
        while not all(done):
            panels = []
            for i,(env,(model,mean,std)) in enumerate(zip(envs,policies)):
                if not done[i]:
                    a = int(model(torch.as_tensor(transform(obs[i][None],mean,std))).argmax(1)[0])
                    obs[i], reward, terminated, truncated, _ = env.step(a)
                    totals[i] += float(reward)
                    traces[i].append({'step':len(traces[i])+1,'action':a,'reward':float(reward),'observation':obs[i].tolist()})
                    done[i] = terminated or truncated
                    labels[i] = ('LANDED' if reward == 100 and terminated else ('FAILURE' if terminated else 'TIMEOUT')) if done[i] else ACTIONS[a]
                frame = env.render()
                panel = Image.new('RGB',(600,480),(10,17,34))
                panel.paste(Image.fromarray(frame),(0,80))
                draw = ImageDraw.Draw(panel)
                draw.text((18,12),f'{"QUANTUM " + qname.upper() if i == 0 else "CLASSICAL MLP"} | seed {seed}',font=font,fill='#60e5d0' if i == 0 else '#fcb969')
                draw.text((18,43),f'{labels[i]:13}  reward {totals[i]:7.1f}',font=font,fill='white')
                panels.append(np.asarray(panel))
            writer.append_data(np.concatenate(panels,axis=1))
            frames += 1
    for env in envs:
        env.close()
    (root/f'demo_seed_{seed}.json').write_text(json.dumps({'seed':seed,'names':names,'rewards':totals,'outcomes':labels,'frames':frames,'traces':traces},indent=2))
    return str(path)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',default='results')
    p.add_argument('--seeds',nargs='*',type=int)
    args=p.parse_args()
    torch.set_num_threads(2)
    root=Path(args.output)
    selected=json.loads((root/'selected.json').read_text())
    qname=json.loads((root/'noise.json').read_text())['model']
    quantum=json.loads((root/f'rollouts_{qname}.json').read_text())['episodes']
    classical=json.loads((root/'rollouts_mlp.json').read_text())['episodes']
    seeds=args.seeds
    if not seeds:
        # First seed in each available category: no search for flattering rewards.
        categories={}
        for q,c in zip(quantum,classical):
            key='both_land' if q['outcome']==c['outcome']=='landed' else ('both_fail' if q['outcome']!='landed' and c['outcome']!='landed' else 'different')
            categories.setdefault(key,q['seed'])
        seeds=list(categories.values())
        (root/'demo_selection.json').write_text(json.dumps({'rule':'First seed per available outcome category in the fixed test order','categories':categories},indent=2))
    for seed in seeds:
        print(record(seed,qname,selected,root),flush=True)


if __name__=='__main__':
    main()
