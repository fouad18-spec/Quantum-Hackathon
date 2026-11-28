import unittest

import numpy as np

from quantum_pilot import kernel_reflection as reflection
from quantum_pilot import kernel_study as study


class ReflectionTests(unittest.TestCase):
    def test_reflection_reverses_the_lateral_state_and_preserves_vertical_state(self):
        state = np.array([[.2, .7, -.4, -.3, .1, .5, 1, 0]], dtype=np.float32)
        expected = np.array([[-.2, .7, .4, -.3, -.1, -.5, 0, 1]], dtype=np.float32)
        np.testing.assert_array_equal(reflection.reflect(state), expected)
        np.testing.assert_array_equal(reflection.reflect(expected), state)
        np.testing.assert_array_equal(reflection.ACTION_REFLECTION[[0, 1, 2, 3]], [0, 3, 2, 1])

    def test_orbit_kernels_match_explicit_density_projections(self):
        rng = np.random.default_rng(4)
        raw = rng.normal(size=(8, 8)).astype(np.float32)
        states = tuple(study.encode(x, .6, "quantum") for x in (raw, reflection.reflect(raw)))
        high_precision = (x.astype(np.complex128) for x in states)
        densities = tuple(np.einsum("bi,bj->bij", x, x.conj()).reshape(len(x), -1)
                          for x in high_precision)
        even, odd = reflection.orbit_kernels(states, states, "quantum")
        for actual, combination in zip((even, odd), (densities[0] + densities[1],
                                                    densities[0] - densities[1])):
            expected = (combination @ combination.conj().T).real * .25
            np.testing.assert_allclose(actual, expected, atol=1e-6)
        reversed_even, reversed_odd = reflection.orbit_kernels(states[::-1], states, "quantum")
        np.testing.assert_allclose(reversed_even, even, atol=3e-7)
        np.testing.assert_allclose(reversed_odd, -odd, atol=3e-7)

    def test_mirrored_policy_exchanges_action_scores_before_normalization(self):
        rng = np.random.default_rng(9)
        raw = rng.normal(size=(12, 8)).astype(np.float32)
        mean = rng.normal(size=6).astype(np.float32)
        std = np.full(6, 1.2, dtype=np.float32)
        references = tuple(study.encode(reflection.transform(x, mean, std), .6, "quantum")
                           for x in (raw, reflection.reflect(raw)))
        dual = rng.normal(size=(len(raw), 4))
        swapped = dual[:, reflection.ACTION_REFLECTION]
        for method, coefficients in (
            ("score_average", (dual,)),
            ("reflection_kernel", ((dual + swapped) / 2, (dual - swapped) / 2)),
        ):
            policy = reflection.Policy("quantum", method, .6, .03, 0.0, mean, std,
                                       references, coefficients)
            expected = policy.scores(raw)[:, reflection.ACTION_REFLECTION]
            np.testing.assert_allclose(policy.scores(reflection.reflect(raw)), expected, atol=1e-6)
