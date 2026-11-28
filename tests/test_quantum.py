import numpy as np
import pytest
import torch

from quantum_pilot.models import QuantumPolicy, make_model, pennylane_features
from quantum_pilot.data import transform


@pytest.mark.parametrize('entangle,reupload', [(False,False),(True,False),(True,True)])
def test_matches_independent_pennylane(entangle, reupload):
    torch.manual_seed(99)
    model = QuantumPolicy(entangle, reupload)
    x = torch.randn(3,8)
    x[:,6:] = torch.tensor([[0,0],[0,1],[1,1]])
    # Nontrivial rotations test the RZ and entangling gate conventions.
    with torch.no_grad():
        model.theta.copy_(torch.randn_like(model.theta))
    expected = pennylane_features(x.numpy(), model.theta.detach().numpy(), entangle, reupload)
    actual = model.features(x)
    np.testing.assert_allclose(actual.detach().numpy(), expected, atol=2e-6)
    np.testing.assert_allclose(model.probabilities(x).sum(1).detach(), 1, atol=2e-6)


def test_gradients_match_finite_difference():
    torch.manual_seed(9)
    model = QuantumPolicy()
    x = torch.randn(2,8)
    value = model.features(x).square().sum()
    value.backward()
    analytic = float(model.theta.grad[0,2,0])
    with torch.no_grad():
        model.theta[0,2,0] += .001
        plus = float(model.features(x).square().sum())
        model.theta[0,2,0] -= .002
        minus = float(model.features(x).square().sum())
    assert analytic == pytest.approx((plus-minus)/.002, abs=3e-4)


def test_shots_converge_and_are_seeded():
    torch.manual_seed(2)
    model = QuantumPolicy()
    x = torch.randn(3,8)
    a = model.features(x, 20000, torch.Generator().manual_seed(1))
    b = model.features(x, 20000, torch.Generator().manual_seed(1))
    assert torch.equal(a,b)
    assert torch.allclose(a,model.features(x),atol=.04)


def test_shared_shots_preserve_commuting_measurement_correlations():
    model=QuantumPolicy()
    p=torch.zeros(1,256)
    p[0,0]=p[0,192]=.5  # |00000000> or |11000000>: Z0 and Z1 agree.
    model.probabilities=lambda x:p
    features=model.features(torch.zeros(1,8),127,torch.Generator().manual_seed(3))
    assert features[0,0] == features[0,1]
    assert features[0,2] == features[0,3] == 1


def test_parameter_counts_and_preprocessing():
    assert sum(p.numel() for p in make_model('q3').parameters()) == 52
    assert sum(p.numel() for p in make_model('tiny_mlp').parameters()) == 56
    x = np.array([[20.]*6+[0.,1.]])
    result = transform(x,np.zeros(6),np.ones(6))
    np.testing.assert_equal(result, [[3.]*6+[0.,1.]])
    assert x[0,0] == 20


def test_eight_readout_refinement_matches_reference():
    torch.manual_seed(4)
    model=make_model('q4')
    x=torch.randn(3,8)
    expected=pennylane_features(x.numpy(),model.theta.detach().numpy(),False,False,8)
    np.testing.assert_allclose(model.features(x).detach(),expected,atol=2e-6)
    assert sum(p.numel() for p in model.parameters())==68
    assert sum(p.numel() for p in make_model('matched_mlp').parameters())==69


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_cuda_forward_and_backward():
    model = QuantumPolicy().cuda()
    loss = model(torch.randn(8,8,device='cuda')).square().mean()
    loss.backward()
    assert torch.isfinite(model.theta.grad).all()
