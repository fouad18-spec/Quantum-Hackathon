import argparse
import copy
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .data import prepare, transform
from .models import make_model

MODELS = ['linear', 'tiny_mlp', 'mlp', 'q1', 'q2', 'q3', 'matched_mlp', 'q4']


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding='utf-8')


@torch.no_grad()
def predict(model, x, shots=None, seed=7000):
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    outputs = []
    for batch in torch.as_tensor(x, device=device).split(512):
        out = model(batch, shots=shots, generator=generator) if shots else model(batch)
        outputs.append(out.cpu())
    return torch.cat(outputs)


def classification(model, x, y, shots=None):
    logits = predict(model, x, shots)
    pred = logits.argmax(1).numpy()
    return {'accuracy': float(accuracy_score(y, pred)), 'macro_f1': float(f1_score(y, pred, average='macro', zero_division=0)),
            'cross_entropy': float(torch.nn.functional.cross_entropy(logits, torch.as_tensor(y))),
            'confusion_matrix': confusion_matrix(y, pred, labels=range(4)).tolist(),
            'per_class': classification_report(y, pred, labels=range(4), output_dict=True, zero_division=0)}, pred


def train(name, seed, d, args, out):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_model(name).to(args.device)
    x = transform(d['x'], d['mean'], d['std'])
    fit = d['fit']
    tx = torch.as_tensor(x[fit], device=args.device)
    ty = torch.as_tensor(d['y'][fit], device=args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best, best_epoch, stale = float('inf'), 0, 0
    history = []
    start = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(fit), device=args.device)
        total = 0.
        for idx in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(tx[idx]), ty[idx])
            loss.backward()
            grad = sum(float(p.grad.detach().square().sum()) for p in model.parameters() if p.grad is not None)**.5
            optimizer.step()
            total += float(loss.detach())*len(idx)
        model.eval()
        vl = predict(model, x[d['val']])
        val_loss = float(torch.nn.functional.cross_entropy(vl, torch.as_tensor(d['y'][d['val']])))
        history.append({'epoch': epoch+1, 'train_loss': total/len(fit), 'val_loss': val_loss, 'last_batch_gradient_norm': grad})
        if val_loss < best - 1e-5:
            best, best_epoch, stale = val_loss, epoch+1, 0
            state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if (epoch+1)%5 == 0 or epoch == 0:
            print(f'{name} seed={seed} epoch={epoch+1} train={total/len(fit):.4f} val={val_loss:.4f}', flush=True)
        if stale >= args.patience:
            break
    elapsed = time.perf_counter()-start
    model.load_state_dict(state)
    # Test is scored after validation checkpoint selection and never controls training.
    metrics, _ = classification(model, x[d['test']], d['y'][d['test']])
    validation, _ = classification(model, x[d['val']], d['y'][d['val']])
    record = {'name': name, 'seed': seed, 'parameters': sum(p.numel() for p in model.parameters()),
              'train_seconds': elapsed, 'best_epoch': best_epoch, 'history': history, 'test': metrics, 'validation': validation}
    torch.save({'name': name, 'seed': seed, 'state_dict': {k:v.cpu() for k,v in state.items()},
                'mean': torch.as_tensor(d['mean']), 'std': torch.as_tensor(d['std'])}, out / f'{name}_{seed}.pt')
    save_json(out / f'{name}_{seed}.json', record)
    return record


def load_policy(path, device='cpu'):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = make_model(checkpoint['name']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, checkpoint['mean'].cpu().numpy(), checkpoint['std'].cpu().numpy()


def bootstrap_ci(values, seed=909, draws=2000):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (draws, len(values)))].mean(1)
    return np.quantile(means, [.025, .975]).tolist()


def wilson_interval(successes, total, z=1.95996398454):
    p=successes/total
    denom=1+z*z/total
    center=(p+z*z/(2*total))/denom
    radius=z*np.sqrt(p*(1-p)/total+z*z/(4*total*total))/denom
    return [max(0.,center-radius), min(1.,center+radius)]


@torch.no_grad()
def rollouts(model, mean, std, seeds, shots=None, measurement_seed=8000):
    import gymnasium as gym
    # Batch policy inference across independent environments. Each environment
    # receives exactly one explicit seed; finished episodes are never reset.
    seeds = list(seeds)
    device = 'cuda' if torch.cuda.is_available() and hasattr(model, 'theta') else 'cpu'
    model = model.to(device)
    rng = torch.Generator(device=device).manual_seed(measurement_seed)
    envs = [gym.make('LunarLander-v3') for _ in seeds]
    obs = [env.reset(seed=int(seed))[0] for env, seed in zip(envs,seeds)]
    active = list(range(len(seeds)))
    rows = [{'seed':int(s), 'reward':0., 'length':0, 'main_fires':0, 'side_fires':0, 'max_abs_tilt':0.} for s in seeds]
    try:
        while active:
            x = torch.as_tensor(transform(np.stack([obs[i] for i in active]), mean, std), device=device)
            logits = model(x, shots=shots, generator=rng) if shots else model(x)
            actions = logits.argmax(1).cpu().tolist()
            remaining = []
            for i, action in zip(active,actions):
                obs[i], reward, terminated, truncated, _ = envs[i].step(action)
                r = rows[i]
                r['reward'] += float(reward)
                r['length'] += 1
                r['main_fires'] += action == 2
                r['side_fires'] += action in (1,3)
                r['max_abs_tilt'] = max(r['max_abs_tilt'], abs(float(obs[i][4])))
                if terminated or truncated:
                    r['outcome'] = 'landed' if terminated and reward == 100 else ('failure' if terminated else 'timeout')
                    r['reward_ge_200'] = r['reward'] >= 200
                else:
                    remaining.append(i)
            active = remaining
    finally:
        for env in envs:
            env.close()
    rewards = [r['reward'] for r in rows]
    return {'episodes': rows, 'mean_reward': float(np.mean(rewards)), 'reward_std': float(np.std(rewards, ddof=1)),
            'reward_ci95': bootstrap_ci(rewards), 'landing_rate': float(np.mean([r['outcome']=='landed' for r in rows])),
            'solved_episode_rate': float(np.mean([r['reward_ge_200'] for r in rows])),
            'landing_ci95': wilson_interval(sum(r['outcome']=='landed' for r in rows),len(rows)),
            'landing_interval_method':'Wilson score 95%', 'environment': 'LunarLander-v3'}


def evaluate(args):
    out = Path(args.output)
    d = np.load('data/prepared.npz')
    x = transform(d['x'][d['test']], d['mean'], d['std'])
    y = d['y'][d['test']]
    selected = {}
    for name in args.models:
        records = [json.loads(p.read_text()) for p in out.glob(f'{name}_*.json')]
        if not records:
            continue
        record = min(records, key=lambda r:r['validation']['cross_entropy'])
        selected[name] = record['seed']
    save_json(out / 'selected.json', selected)
    evaluation = {}
    for name, seed in selected.items():
        model, mean, std = load_policy(out / f'{name}_{seed}.pt')
        result_path = out / f'rollouts_{name}.json'
        if result_path.exists():
            evaluation[name] = json.loads(result_path.read_text())
            if [r['seed'] for r in evaluation[name]['episodes']] != list(range(1000,1000+args.episodes)):
                raise ValueError(f'{result_path} uses another evaluation seed bank. Choose a new output directory.')
            evaluation[name]['landing_ci95']=wilson_interval(sum(r['outcome']=='landed' for r in evaluation[name]['episodes']), args.episodes)
            evaluation[name]['landing_interval_method']='Wilson score 95%'
            if evaluation[name].get('policy_seed',seed)==seed:
                evaluation[name]['policy_seed']=seed
                evaluation[name]['policy_name']=name
                save_json(result_path,evaluation[name])
                continue
        evaluation[name] = rollouts(model, mean, std, range(1000, 1000+args.episodes))
        evaluation[name].update(policy_seed=seed,policy_name=name)
        save_json(result_path, evaluation[name])
        print(name, {k:v for k,v in evaluation[name].items() if k!='episodes'}, flush=True)
    if args.skip_noise or not any(k.startswith('q') for k in selected):
        return
    # Select the final quantum architecture solely by validation cross entropy.
    qname = min([k for k in selected if k.startswith('q')], key=lambda k:json.loads((out/f'{k}_{selected[k]}.json').read_text())['validation']['cross_entropy'])
    model, mean, std = load_policy(out / f'{qname}_{selected[qname]}.pt')
    analytic, reference = classification(model, x, y)
    noise = {'model': qname, 'analytic': analytic, 'shots': {}}
    for shots in [128, 512, 1024]:
        path = out / f'shots_{shots}.json'
        if path.exists():
            cached = json.loads(path.read_text())
            if len(cached['rollouts']['episodes']) != args.episodes:
                raise ValueError(f'{path} uses another episode count. Choose a new output directory.')
            if cached.get('policy_name')==qname and cached.get('policy_seed')==selected[qname]:
                noise['shots'][str(shots)]=cached
                continue
        repetitions = []
        for rep in range(3):
            logits = predict(model, x, shots=shots, seed=7000+rep)
            pred = logits.argmax(1).numpy()
            repetitions.append({'accuracy': float(accuracy_score(y,pred)), 'macro_f1': float(f1_score(y,pred,average='macro',zero_division=0)),
                                'agreement': float(np.mean(pred==reference)), 'measurement_seed':7000+rep})
        result = {'policy_name':qname,'policy_seed':selected[qname], 'classification_repetitions': repetitions,
                  'rollouts': rollouts(model, mean, std, range(1000,1000+args.episodes), shots=shots)}
        noise['shots'][str(shots)] = result
        save_json(path, result)
        print('shots', shots, result['rollouts']['mean_reward'], flush=True)
    save_json(out / 'noise.json', noise)
    paired = {}
    if 'mlp' not in evaluation:
        return
    for name in selected:
        a = np.array([r['reward'] for r in evaluation[name]['episodes']])
        b = np.array([r['reward'] for r in evaluation['mlp']['episodes']])
        paired[name] = {'mean_reward_difference_vs_mlp':float((a-b).mean()), 'paired_episode_ci95': bootstrap_ci(a-b)}
    save_json(out/'paired.json', paired)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare','train','evaluate','all'])
    parser.add_argument('--models', nargs='+', default=MODELS, choices=MODELS)
    parser.add_argument('--seeds', nargs='+', type=int, default=[7,17,27])
    parser.add_argument('--samples', type=int, default=5000)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--patience', type=int, default=7)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=.01)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--output', default='results')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--skip-noise', action='store_true', help='Evaluate analytic rollouts only')
    args = parser.parse_args()
    if args.episodes < 2 or args.samples < 1 or args.epochs < 1 or args.batch_size < 1:
        parser.error('Use at least two evaluation episodes and positive samples, epochs and batch size.')
    torch.set_num_threads(4)
    out = Path(args.output)
    out.mkdir(exist_ok=True, parents=True)
    if args.command in ['prepare','all']:
        print(prepare(samples=args.samples))
    if args.command in ['train','all']:
        config_path = out/'run_config.json'
        if config_path.exists():
            previous=json.loads(config_path.read_text())
            changed=[k for k in ['samples','epochs','patience','batch_size','lr','device'] if previous.get(k)!=getattr(args,k)]
            if changed:
                raise ValueError(f'Existing output uses different settings: {changed}. Choose a new --output directory.')
        manifest=json.loads(Path('data/split_manifest.json').read_text())
        if manifest['samples'] != args.samples:
            raise ValueError('Prepared dataset sample count differs from --samples. Prepare the intended data first.')
        config_models=list(dict.fromkeys((previous.get('models',[]) if config_path.exists() else [])+args.models))
        save_json(out/'run_config.json', {**vars(args), 'models':config_models, 'python': platform.python_version(), 'torch':torch.__version__,
                  'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
        d = np.load('data/prepared.npz')
        for name in args.models:
            for seed in args.seeds:
                if (out/f'{name}_{seed}.json').exists():
                    print('Already trained:', name, seed, flush=True)
                    continue
                train(name, seed, d, args, out)
    if args.command in ['evaluate','all']:
        evaluate(args)


if __name__ == '__main__':
    main()
