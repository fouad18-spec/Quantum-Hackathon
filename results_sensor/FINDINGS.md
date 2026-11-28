# Quantum Pilot: rapid falsification results

## Finding

We confirmed a quantum advantage for a **single-exposure vertical-burn action classification task**, under an explicitly constructed quantum-sensor model. We have **not** established a significant advantage over strong classical controllers over a full LunarLander flight. Adding classical memory and learned physics removed most of the initially dramatic flight gap. The larger research goal remains open.

The best classifier uses eight sensing qubits, learns its measurement from public expert examples, and chooses **main engine** or **coast**. An identical classical lateral stabilizer supplies orientation corrections for both spacecraft. The quantum circuit and its compressed simulation were independently checked against an eight-qubit PennyLane implementation.

## Confirmed classification result

On 30,228 burn/coast examples from 100 held-out episodes:

| System | Expected one-exposure action accuracy |
|---|---:|
| Learned entangled-probe quantum classifier | 76.67% |
| Optimal learned joint decoder of independent probes | 70.08% |
| Independent-probe decoder optimized using the confirmation labels (empirical oracle ceiling) | 70.14% |

Quantum improvement over the trained independent-probe decoder: **6.59 percentage points**, with a paired complete-episode bootstrap 95% interval of **[6.35, 6.84] points**. This interval conditions on the trained models and the specified sensor model; it does not include hardware or calibration uncertainty.

The joint decoder of independent probes is allowed a global quantum measurement, so it is stronger than a conventional local sensor followed by arbitrary classical ML for that **fixed probe preparation**. It is not an upper bound over every possible unentangled probe preparation, adaptive multi-time strategy, or controller with historical observations. The oracle row uses confirmation labels deliberately to obtain a conservative empirical ceiling for that observation family; it is not a held-out trained ML result.

## Observation environment and source of the advantage

The two underlying signals are height and vertical velocity. Their sensor response is φ_i = 0.4 atan((s_i−μ_i)/σ_i), with normalization fitted only on training episodes. This saturating transducer is a specified simulation assumption, not a demonstrated spacecraft instrument.

Each channel has four identical weak phase probes. All probes must interact with the signal in one simultaneous exposure. Conventional sensors start with independent equatorial probes. The quantum system prepares a four-probe GHZ state for each channel. A phase φ on each physical sensor becomes a logical phase 4φ for the GHZ group; this improved phase sensitivity is the source of the advantage. Neither policy receives exact height, vertical velocity, state-vector amplitudes, or analytic class probabilities during deployment.

The classifier is trained by forming the two class-conditioned sensor-state ensembles from **1,635 public expert examples**, then diagonalizing their difference to obtain the minimum-error binary measurement. This is supervised quantum state classification with a closed-form optimum for the specified encoding, not a large variational sweep. Deployment uses a physical measurement outcome as the engine decision. Exact probabilities are used only to integrate test accuracy and simulate sampling.

GHZ preparation/uncomputation uses twelve CNOTs in total across the two groups; the trained readout is a two-qubit unitary followed by measurement of those two qubits and a learned outcome-to-action map. No additional ancilla is needed for this binary projective classifier. The dense readout has not yet been optimized into a hardware gate schedule or tested with a full gate-error model. Timing comparisons count sensing exposures, not demonstrated end-to-end hardware latency.

Allowing one ordinary sensor to coherently accumulate four sequential exposures produces the same logical state and removes this particular advantage, at four times the exposure duration. Therefore the short simultaneous observation window is essential. Allowing access to the exact eight classical state variables also removes the intended information constraint.

## Cheap screens and rejected ideas

| Experiment | Quantum result | Strong comparator | Decision |
|---|---:|---:|---|
| Independent 3-signal, one-copy sensing | 54.68% accuracy | 54.67% adaptive local accuracy | Reject: essentially tied |
| Parallel probes: r=3, strength=0.4 | 59.00% | 54.47% optimal independent-probe decoder | Classification gain; full 4-action controller later failed |
| Parallel probes: r=4, strength=0.4 | 61.01% | 55.45% optimal independent-probe decoder | Classification gain; full 4-action controller later failed |
| Parallel probes: r=4, strength=0.6 | 60.70% | 58.68% optimal independent-probe decoder | Classification gain; full 4-action controller later failed |
| Four signals, class-balanced objective | 0.394 macro-F1 | 0.361 macro-F1 | All actions represented; poor flight |
| Eight readouts + same HGB classifier | 64.08% accuracy | 64.10% conventional accuracy | Reject: classical catches up and has higher macro-F1 |
| Vertical burn sub-policy, strength=0.4 | 76.56% | 69.88% optimal independent-probe decoder | Promote strength 0.4 for confirmation |
| Vertical burn sub-policy, strength=0.6 | 77.18% | 73.67% optimal independent-probe decoder | Promote strength 0.4 for confirmation |


The first four-action classifier maximized overall accuracy and largely ignored both orientation-engine labels. Its apparent gain was not enough for a useful pilot: neither it nor the conventional controller landed in the 16-seed flight screen. A subsequent four-signal, class-balanced model represented all four actions but still failed in the 12-seed quantum flight screen. With eight readouts per decision and identical gradient-boosted learners, classification accuracy tied at about 64%, with conventional readout having better macro-F1. We stopped that branch instead of expanding training.

An initial vertical-burn screen looked dramatic: quantum landed in 16/16 episodes while a memoryless independent-probe decoder landed in 1/16. That comparison did **not** survive a stronger temporal baseline and must not be presented as the final result.

## Strong conventional observer falsification

The conventional system observes the same eight independent sensor probes per frame. It uses a 512-particle Bayesian filter, learns vertical dynamics from training trajectories, remembers its previous commands, and applies a gradient-boosted burn/coast classifier to its inferred state distribution. It has the same common lateral stabilizer. Calibration and dynamics use only training episodes, and no true hidden height or vertical velocity is available during flight.

| Fresh paired flight bank | Quantum | Conventional observer |
|---|---:|---:|
| Landing successes / 32 | 31/32 | 30/32 |
| Mean episode reward | 222.68 | 226.95 |

Paired landing exact test: p=1.000. Paired mean reward difference, quantum minus classical: -4.27, with a descriptive 95% bootstrap interval [-28.11, 21.55]. The predefined first look showed no convincing operational advantage, so we did not spend the additional 68 paired flights.

We also screened a damaged-thruster environment: a random normalized vertical-velocity impulse up to ±0.028 on main-engine commands, roughly 60% of nominal thrust impulse. The classical observer was told the exact fault distribution and incorporated it into its dynamics model. Both systems landed in all eight test episodes; mean rewards were 231.67 quantum and 249.01 classical. This did not create the desired classical disadvantage and was rejected without a larger sweep.

## Interpretation and next falsifier

The single-exposure action-classification gain is reproducible and has a quantum sensing explanation. It is **not** a general advantage in learning from the original eight numerical observations, a hardware speedup, or evidence that a quantum pilot outperforms a strong classical state estimator. Smooth dynamics and past observations let the conventional system compensate for weaker individual measurements.

The next plausible regime is a short-horizon emergency decision after loss of state knowledge, where there is physically no time to reconstruct a fresh trajectory. That requires an explicit cold-start/observation-deadline environment and a prior-aware conventional comparator; simply erasing classical memory would not be a sufficient experiment. That regime has now been tested in the emergency-decision follow-up below.

## Reproduction

Run from the workspace using `.venv\Scripts\python.exe -m quantum_pilot.sensor_search COMMAND`.

- `screen`: first independent-sensor falsifier.
- `parallel --copies 4 --strength .4`: entangled-probe screen and independent-probe quantum ceiling.
- `confirm`: original four-action one-exposure confirmation and visibility controls.
- `balanced`, `flight-balanced`, `multishot`: steering-aware follow-up and its rejection.
- `burn`, `burn-flight`: learned vertical sub-policy and its initial flight screen.
- `burn-confirm`, `confirm-flights`: fixed classifier confirmation and strong-controller flight bank.
- `memory`: conventional Bayesian observer initial screen.
- `fault`: damaged-thruster falsifier, with the observer informed of the fault model.

Raw results and model matrices are in this directory; the experiment source is `quantum_pilot/sensor_search.py`. The source dataset revision and original episode IDs remain in `data/source.json` and `data/split_manifest.json`; new sensing partitions are recorded in `split.json`. Classification confirmation for the burn sub-policy uses the original test episode bank, which was not used in prior sensor screens, though it had been used in the earlier ordinary-observation project. No confirmation set is used to train a deployed classifier. Results labeled screening are exploratory.

Tests cover state normalization, optimized-measurement certificates, exact symmetric-subspace compression, analytic binary discrimination limits, and independent physical eight-/ten-qubit PennyLane circuit outputs. Dependencies specific to this search are in `requirements-sensor.txt`.

References: [Public expert data](https://huggingface.co/datasets/NathanGavenski/LunarLander-v2); [LunarLander](https://gymnasium.farama.org/environments/box2d/lunar_lander/); [quantum computational sensing research](https://www.nature.com/articles/s41534-026-01235-w). The sensing environment and flight experiments here are our own proposed tests, not results reported in that paper.


## Emergency-decision follow-up

The cold-start final-burn classification environment now has a frozen operational confirmation: **85.94% versus 84.01% expected safe landings**, difference 1.92 points, 95% episode-cluster interval [0.26, 3.90]. This is a conditional advantage for one irreversible emergency choice, with ideal sensors and limited exposure time. It does not reverse the normal full-flight negative result above. Noise and a test-label oracle weaken the strength of the claim. See [complete experiment and limitations](emergency/FINDINGS.md).
