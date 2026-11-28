# Umbra Run experiment

Umbra Run asks whether simultaneous entangled probes can help a spacecraft make a better route decision when it has time for one scan. It is a **quantum sensing and decision experiment**. A shared controller chooses port or starboard from the sensor readout. Both spacecraft follow the same scripted guidance once a lane is selected.

## From the film to the model

| In the film | In the experiment |
|---|---|
| Three debris walls along a 100 km crossing | Three independent draws, one from each front's 183-case distribution |
| Port and starboard | Two actions. A lane clears if its simulated clearance is at least 1.2 km |
| The two scanners | Eight independent probes or two groups of four entangled probes, with eight probe interactions in one sensing window |
| The numbers in each cockpit | Eight independent binary readings or two binary GHZ parity readings |
| The impact at 51 km | A selected replay, seed 4. The independent readout chose starboard with 0.82 km of clearance. The entangled readout chose port with 2.42 km |
| The end card | Exact probabilities over the whole synthetic distribution and all sensor readouts |

Each front varies a signed clearance contrast between the two lanes and a common clearance offset. The contrast generates a phase shift, an angle imprinted on each probe. The offset can make both lanes safe or both unsafe and is unavailable to the sensors. This is a specified synthetic sensing channel. The flight animation depicts the lane geometry and safety decision. It does not compute a debris collision from orbital dynamics.

## What the quantum sensor changes

A balanced independent probe starts in an equal superposition of its two basis states. In a GHZ group of four, the two coherent components are `|0000⟩` and `|1111⟩`. When the same phase shift φ acts on all four probes simultaneously, their relative phase becomes 4φ. This produces a steeper signal near φ = 0. The group returns one parity bit, so two groups yield two bits.

In the film model, a group with *n* phase interactions has positive-readout probability `[1 + vⁿ sin(nφ)] / 2`, where *v* is the signal visibility retained per interaction. The fourth power is the cost of using four coherent probes. At 80% visibility this term is 0.4096 for a GHZ group of four, compared with 0.8 for one independent probe. Two independent coherent probes that each interact four times in sequence reproduce the two-group readout under this noise model. They use the same eight interactions across four sensing windows. [Background on entangled Ramsey sensing and decoherence](https://arxiv.org/abs/quant-ph/9707014)

The film decoder multiplies each case's prior weight by the likelihood of the observed readout. It picks the lane whose cases carry more total probability of safe passage. The mission score is the probability of clearing all three fronts, so the three per-front success probabilities multiply. The probabilities are exactly enumerated for the stated model. The decoder uses the specified distribution and sensor likelihoods directly, without fitting a model to rollout samples.

## Stronger comparison

The film uses fixed local readouts. The audit gives every layout an ideal joint measurement that directly chooses the lane. This control allows coherent readout even for the independent preparation, isolating the effect of entangling the probes **before** they sense. It uses the port decision effect that projects onto the positive eigenvalues of the difference between the two success-weighted density matrices. The optimal gate score is the always-starboard success probability plus the sum of those positive eigenvalues. Cases where both lanes have the same outcome still contribute to the total mission score. [Holevo–Helstrom measurement, Chapter 3](https://johnwatrous.com/wp-content/uploads/TQI.pdf)

The audit enumerates all 22 ways to split eight probes into balanced independent probes or GHZ groups. For ideal sensing it also searches the eight independent probes' individual populations from five starts. This numerical search reached the same score as balanced preparation. The exact readout is optimal for each evaluated preparation. The population search does not provide a global certificate.

| Visibility per interaction | Independent, joint readout | 4+4, joint readout | Best fixed layout in the audit |
|---|---:|---:|---|
| 100% | 34.32% | 53.11% | 57.92% with 1+7 |
| 90% | 31.07% | 33.09% | 36.14% with 2+3+3 |
| 80% | 28.19% | 23.79% | 28.98% with 1+1+2+2+2 |

Without sensing, the best fixed lane at each front gives 13.49% mission completion. Perfect knowledge of which lanes are safe gives 71.44%. At 80% probe visibility, the best layout's 0.79-point gain falls to 0.05 points if each entangling preparation link retains 95% of the group's coherence. With 90% coherence per link, independent preparation is best among the tested layouts at that visibility. The link penalty is a scalar model for the preparation of groups. It does not include a hardware-specific gate channel, readout errors, timing, or correlated debris.

The results apply to the synthetic phase-to-clearance model, the one-window resource budget, and the specified noise. The layout search covers partitions into GHZ groups and individual probes. Other preparations, sensing channels, classical telemetry, or correlated fronts can change the result. All calculations run on an ordinary computer.

## Reproduce

From the repository root:

```text
node spaceship/ring-run.js 4
python spaceship/ring-audit.py
python spaceship/ring-audit.py --json
```

The audit needs NumPy and uses Node to read the very same debris cases evaluated by the film model. Pass `--node` with an executable path if Node is outside the system path.
