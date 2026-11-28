import numpy as np

from quantum_pilot.data import prepare


def test_whole_episode_split_and_training_only_scaler(tmp_path):
    # Each episode has an unmistakable state; overlapping episode assignments
    # or validation/test influence on the scaler would fail these assertions.
    x=np.repeat(np.arange(20,dtype=np.float32),3)[:,None]*np.ones((1,8),dtype=np.float32)
    x[:,6:]=0
    starts=np.tile([1,0,0],20)
    np.savez(tmp_path/'expert.npz',obs=x,actions=np.arange(60)%4,rewards=np.zeros(60),episode_starts=starts)
    manifest=prepare(tmp_path,samples=10)
    d=np.load(tmp_path/'prepared.npz')
    groups=[set(d['episodes'][d[k]]) for k in ['train','val','test']]
    assert groups[0].isdisjoint(groups[1])
    assert groups[0].isdisjoint(groups[2])
    assert groups[1].isdisjoint(groups[2])
    assert set(d['fit']) <= set(d['train'])
    np.testing.assert_allclose(d['mean'],x[d['train'],:6].mean(0))
    assert manifest['samples']==10
