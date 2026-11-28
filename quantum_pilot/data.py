import hashlib
import json
from pathlib import Path

import numpy as np

DATASET = 'NathanGavenski/LunarLander-v2'
REVISION = 'dc78c08650a5aae7dc705a7ed5322bf0dcf3eba7'


def prepare(root='data', seed=2026, samples=5000):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    raw = root / 'expert.npz'
    if not raw.exists():
        from datasets import load_dataset
        source_path=root/'source.json'
        revision = json.loads(source_path.read_text())['revision'] if source_path.exists() else REVISION
        ds = load_dataset(DATASET, revision=revision, split='train', cache_dir=str(root / 'hf_cache'))
        arrays = {key: np.asarray(ds[key]) for key in ['obs', 'actions', 'rewards', 'episode_starts']}
        np.savez_compressed(raw, **arrays)
        (root / 'source.json').write_text(json.dumps({'dataset': DATASET, 'revision': revision}, indent=2))
    data = dict(np.load(raw))
    x = data['obs'].astype('float32')
    y = data['actions'].astype('int64').reshape(-1)
    starts = data['episode_starts'].reshape(-1).astype(bool)
    if not starts[0] or x.shape != (len(y), 8) or not np.isfinite(x).all():
        raise ValueError('Invalid expert observations or missing initial episode boundary')
    if not np.isin(y, np.arange(4)).all():
        raise ValueError('Invalid action labels')
    episodes = np.cumsum(starts) - 1
    rng = np.random.default_rng(seed)
    ids = rng.permutation(np.unique(episodes))
    n = len(ids)
    splits = np.split(ids, [int(.8*n), int(.9*n)])
    indices = {name: np.flatnonzero(np.isin(episodes, group)) for name, group in zip(['train', 'val', 'test'], splits)}
    mean = x[indices['train'], :6].mean(0)
    std = np.maximum(x[indices['train'], :6].std(0), 1e-6)
    indices['fit'] = rng.choice(indices['train'], min(samples, len(indices['train'])), replace=False)
    manifest = {'seed': seed, 'samples': len(indices['fit']), 'transitions': len(y), 'episodes': n,
                'sha256': hashlib.sha256(raw.read_bytes()).hexdigest(),
                'episode_ids': {k: v.tolist() for k, v in zip(['train', 'val', 'test'], splits)},
                'class_counts': {k: np.bincount(y[v], minlength=4).tolist() for k, v in indices.items()}}
    np.savez_compressed(root / 'prepared.npz', x=x, y=y, episodes=episodes, mean=mean, std=std, **indices)
    (root / 'split_manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest


def transform(x, mean, std):
    result = np.array(x, dtype=np.float32, copy=True)
    result[..., :6] = np.clip((result[..., :6] - mean) / std, -3, 3)
    return result
