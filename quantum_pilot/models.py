"""Exact differentiable state-vector simulation, batched on CPU or CUDA.

Qubit 0 is the most significant bit. CNOTs execute sequentially around
the ring. Finite shots sample shared computational-basis measurements,
preserving correlations between commuting Z observables.
"""
import numpy as np
import torch
from torch import nn


class QuantumPolicy(nn.Module):
    def __init__(self, entangle=True, reupload=True, layers=2, readouts=4):
        super().__init__()
        self.entangle, self.reupload, self.layers, self.readouts = entangle, reupload, layers, readouts
        self.theta = nn.Parameter(torch.randn(layers, 8, 2) * .05)
        self.head = nn.Linear(readouts, 4)
        bits = (torch.arange(256)[:, None] >> torch.arange(7, -1, -1)) & 1
        self.register_buffer('signs', (1 - 2*bits[:, :readouts]).float())
        perm = torch.arange(256)
        for control in range(8):
            target = (control + 1) % 8
            p = torch.arange(256)
            p = p ^ (((p >> (7-control)) & 1) << (7-target))
            perm = perm[p]
        self.register_buffer('ring', perm)

    @staticmethod
    def ry(state, angle, wire):
        shape = state.shape
        state = state.reshape(-1, 2**wire, 2, 2**(7-wire))
        a, b = state[:, :, 0], state[:, :, 1]
        c = torch.cos(angle/2).reshape(-1, 1, 1)
        s = torch.sin(angle/2).reshape(-1, 1, 1)
        return torch.stack((c*a-s*b, s*a+c*b), 2).reshape(shape)

    @staticmethod
    def rz(state, angle, wire):
        shape = state.shape
        state = state.reshape(-1, 2**wire, 2, 2**(7-wire))
        phase = torch.exp(.5j*angle)
        return torch.stack((state[:, :, 0]*phase.conj(), state[:, :, 1]*phase), 2).reshape(shape)

    def _angles(self, x):
        return torch.cat((x[:, :6]*(np.pi/3), x[:, 6:]*np.pi), 1)

    def _qubit_states(self, x):
        """Unentangled fast path: each qubit evolves alone, so track 8 two-amplitude
        states instead of one 256-amplitude state. Mathematically identical."""
        enc = self._angles(x)                                    # (B, 8)
        a = torch.ones_like(enc, dtype=torch.complex64)          # amplitude of |0>
        b = torch.zeros_like(enc, dtype=torch.complex64)         # amplitude of |1>
        for layer in range(self.layers):
            ry = self.theta[layer, :, 0]
            if layer == 0 or self.reupload:
                ry = ry + enc                                    # RY(t)RY(e) = RY(t+e)
            c, s = torch.cos(ry/2), torch.sin(ry/2)
            a, b = c*a - s*b, s*a + c*b
            phase = torch.exp(.5j*self.theta[layer, :, 1])
            a, b = a*phase.conj(), b*phase
        return a.abs().square(), b.abs().square()                # P(0), P(1) per qubit

    def probabilities(self, x):
        if not self.entangle:
            p0, p1 = self._qubit_states(x)
            probs = torch.ones(len(x), 1, device=x.device)
            for w in range(8):                                   # qubit 0 = most significant bit
                probs = (probs[:, :, None]*torch.stack((p0[:, w], p1[:, w]), 1)[:, None, :]).reshape(len(x), -1)
            return probs
        angles = self._angles(x)
        n = len(x)
        state = torch.zeros(n, 256, device=x.device, dtype=torch.complex64)
        state[:, 0] = 1
        for layer in range(self.layers):
            encode = layer == 0 or self.reupload
            ry = self.theta[layer, :, 0] + angles if encode else self.theta[layer, :, 0].expand(n, 8)
            c, s = torch.cos(ry/2).to(torch.complex64), torch.sin(ry/2).to(torch.complex64)
            ph = torch.exp(.5j*self.theta[layer, :, 1])           # RZ phases, shared by batch
            # One fused 2x2 unitary U = RZ(t) @ RY(e+t) per wire, applied with a single einsum.
            u = torch.stack((torch.stack((c*ph.conj(), -s*ph.conj()), -1),
                             torch.stack((s*ph, c*ph), -1)), -2)  # (n, 8, 2, 2)
            for wire in range(8):
                v = state.reshape(n, 2**wire, 2, 2**(7-wire))
                state = torch.einsum('bij,bkjl->bkil', u[:, wire], v).reshape(n, 256)
            state = state[:, self.ring]
        return state.abs().square()

    def features(self, x, shots=None, generator=None):
        if shots is None and not self.entangle:
            p0, p1 = self._qubit_states(x)                       # exact <Z> = P(0) - P(1)
            return (p0 - p1)[:, :self.readouts]
        p = self.probabilities(x)
        if shots is None:
            return p @ self.signs
        if shots <= 0:
            raise ValueError('shots must be positive')
        outcomes = torch.multinomial(p, shots, replacement=True, generator=generator)
        return self.signs[outcomes].mean(1)

    def forward(self, x, shots=None, generator=None):
        return self.head(self.features(x, shots, generator))


def make_model(name):
    if name == 'linear':
        return nn.Linear(8, 4)
    if name == 'tiny_mlp':
        return nn.Sequential(nn.Linear(8, 4), nn.Tanh(), nn.Linear(4, 4))
    if name == 'mlp':
        return nn.Sequential(nn.Linear(8, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 4))
    if name == 'matched_mlp':
        return nn.Sequential(nn.Linear(8, 5), nn.Tanh(), nn.Linear(5, 4))
    if name == 'q4':
        return QuantumPolicy(False, False, readouts=8)
    configs = {'q1': (False, False), 'q2': (True, False), 'q3': (True, True)}
    return QuantumPolicy(*configs[name])


def pennylane_circuit(theta, entangle=True, reupload=True, readouts=4):
    import pennylane as qml
    dev = qml.device('default.qubit', wires=8)
    @qml.qnode(dev)
    def circuit(row):
        for layer in range(len(theta)):
            if layer == 0 or reupload:
                for w in range(8):
                    qml.RY(row[w] * (np.pi/3 if w < 6 else np.pi), wires=w)
            for w in range(8):
                qml.RY(theta[layer, w, 0], wires=w)
                qml.RZ(theta[layer, w, 1], wires=w)
            if entangle:
                for w in range(8):
                    qml.CNOT(wires=[w, (w+1)%8])
        return [qml.expval(qml.PauliZ(w)) for w in range(readouts)]
    return circuit


def pennylane_features(x, theta, entangle=True, reupload=True, readouts=4):
    circuit = pennylane_circuit(theta, entangle, reupload, readouts)
    return np.asarray([circuit(row) for row in x])
