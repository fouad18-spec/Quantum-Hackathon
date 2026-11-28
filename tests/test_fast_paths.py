"""The optimised code must give the same answers as the original slow paths."""
import numpy as np
import pytest
import torch

from quantum_pilot.models import make_model


def reference_probabilities(model, x):
    """The original, unoptimised 256-amplitude simulation (gate by gate, no fusion)."""
    angles = torch.cat((x[:, :6]*(np.pi/3), x[:, 6:]*np.pi), 1)
    state = torch.zeros(len(x), 256, dtype=torch.complex64); state[:, 0] = 1
    for layer in range(model.layers):
        if layer == 0 or model.reupload:
            for w in range(8): state = model.ry(state, angles[:, w], w)
        for w in range(8):
            state = model.ry(state, model.theta[layer, w, 0], w)
            state = model.rz(state, model.theta[layer, w, 1], w)
        if model.entangle: state = state[:, model.ring]
    return state.abs().square()


@pytest.mark.parametrize('name', ['q1', 'q2', 'q3', 'q4'])
def test_fast_paths_match_reference(name):
    torch.manual_seed(11)
    m = make_model(name)
    with torch.no_grad(): m.theta.copy_(torch.randn_like(m.theta))
    x = torch.randn(64, 8); x[:, 6:] = (torch.rand(64, 2) > .5).float()
    ref = reference_probabilities(m, x)
    np.testing.assert_allclose(m.probabilities(x).detach(), ref.detach(), atol=2e-6)
    np.testing.assert_allclose(m.features(x).detach(), (ref @ m.signs).detach(), atol=3e-6)


def test_fast_path_gradients_match_reference():
    torch.manual_seed(5)
    a = make_model('q4'); b = make_model('q4'); b.load_state_dict(a.state_dict())
    x = torch.randn(16, 8)
    a.features(x).square().sum().backward()
    (reference_probabilities(b, x) @ b.signs).square().sum().backward()
    np.testing.assert_allclose(a.theta.grad, b.theta.grad, atol=1e-5)


def test_emergency_fast_simulation_matches_original():
    pytest.importorskip('Box2D')
    from quantum_pilot.emergency import simulate
    from quantum_pilot.emergency_fast import simulate_reuse
    for h, v, seed in [(.021, -.167, 759308), (.05, -.12, 7000), (.09, -.05, 123)]:
        s = np.array([0, h, 0, v, 0, 0, 0, 0], float)
        for a in (0, 1):
            x, y = simulate(s, a, seed), simulate_reuse(s, a, seed)
            assert (x['landed'], x['outcome'], x['steps']) == (y['landed'], y['outcome'], y['steps'])
            assert x['reward'] == pytest.approx(y['reward'])
