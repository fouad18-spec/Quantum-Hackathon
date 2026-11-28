# Quantum Pilot: Can Eight Qubits Learn to Land a Spacecraft?

Completed experiment report · 8 November 2026 · Q//Horizon 2026

## Abstract

We implemented quantum behavioral cloning for eight-dimensional LunarLander states and four discrete actions. Eight architectures, including two exploratory readout controls added after inspecting the original six-model experiment, were trained on the same 5,000 public expert demonstrations using three initialization seeds. Entire episodes were separated before preprocessing or sampling. The validation-selected quantum policy (Q4) achieved mean test accuracy 78.0% across training seeds. Its selected checkpoint achieved mean reward -217.0 and 26% terminal landing success over 100 fixed LunarLander-v3 seeds. The larger classical MLP achieved 245.3 mean reward and 100% landing success. These are simulated quantum circuits and a v2-to-v3 transfer test; they establish neither hardware speedup nor quantum advantage.

## Research question and prior work

Can a small variational quantum classifier imitate expert landing decisions, and do those predictions produce reliable autonomous control? Cheng et al. motivate offline quantum behavioral cloning [1]. Jerbi et al. establish parameterized quantum policies, with theoretical advantages for specially constructed problems rather than LunarLander [2]. Pérez-Salinas et al. motivate repeated input encoding [3]. McClean et al. motivate caution about trainability in random deep circuits [4]; our shallow model does not by itself demonstrate or disprove a barren plateau. Ross et al. explain why behavioral-cloning errors can compound during closed-loop control [5]. Our experiments test entanglement and re-uploading empirically without assuming either helps.

Amir, Dekusar and Basu report sensitivity to entanglement topology in a CartPole hybrid RL study [9], with linear and cyclic structures more stable in their tested setup. That different task, learning method and model does not predict which circuit will work for offline LunarLander imitation; it motivates our controlled comparison rather than an expected win for a ring circuit.

## Dataset and leakage control

Source: NathanGavenski/LunarLander-v2 [6], revision recorded in `data/source.json`. We verified 383,994 transitions in 1000 episodes. Observations are horizontal/vertical position, horizontal/vertical velocity, angle, angular velocity, and two leg contacts. Labels 0–3 represent coast, left orientation engine, main engine, and right orientation engine.

Episode IDs were reconstructed from `episode_starts`. With split seed 2026, 800 complete episodes were assigned to training, 100 to validation and 100 to test. The exact IDs and class counts are saved in `data/split_manifest.json`. The fit sample class counts (actions 0–3) were [1458, 521, 2526, 495]. All models used the identical sampled training indices; validation and test used every transition in their assigned episodes. Rewards were excluded from model inputs.

Only the first six features were standardized, using all training-episode observations; values were clipped to [-3,3]. Classical policies received these clipped standardized features and unchanged binary contacts. Quantum encodings additionally map continuous inputs by π/3 and contacts by π. No label balancing or augmentation was applied. Majority-action accuracy is 49.8% on the held-out test set.

## Models and optimization

Q1, Q2 and Q3 use eight qubits, two layers of trainable RY then RZ rotations per wire, four Pauli-Z expectation values and a 4→4 linear readout: 32 circuit parameters plus 20 head parameters. Q1 has no entangling gates and a single encoding. Q2 adds sequential ring CNOTs. Q3 repeats the encoding before each layer. All begin in |0⟩⁸. Each entangling layer has eight CNOTs. Q2/Q3 have 16 CNOTs in total; Q3 uses 16 input RY gates, versus eight for Q1/Q2. The ring sequence has shared wires and must not be interpreted as eight simultaneous gates.

The classical controls are an 8→4 linear classifier (36 parameters), an 8→4→4 tanh network (56 parameters), and an 8→64→64→4 tanh network (4,996 parameters). The tiny MLP approximately matches the quantum parameter budget. A parameter count is not a runtime or expressive-capacity equivalence.

After inspecting Q1's missing feature access and the original models' poor control, we added exploratory Q4: the same unentangled two-layer circuit with all eight Z observables and an 8→4 head (68 nominal parameters). Its additional classical control is an 8→5→4 tanh MLP (69 parameters). Q4 changes both readout information and head size, so its result is not a pure entanglement ablation. The original Q1–Q3 comparisons remain intact. Because this refinement was motivated during the study after earlier test results were visible, Q4's results on the reused test sets are exploratory, not a fresh independent confirmation. No further architecture changes were selected using those test results.

All policies use cross-entropy and Adam (learning rate 0.01, batch size 128, maximum 40 epochs, patience seven). Initialization seeds are 7, 17 and 27. Quantum angles start with independent normal noise of standard deviation 0.05. Checkpoints minimize validation cross-entropy; the same criterion selects one training seed per architecture and the final quantum architecture. Test metrics never control training or selection. An equal epoch cap is an equal update budget, not an equal wall-clock budget. No hyperparameter search was performed.

Implementation change from the proposal: training uses a custom exact PyTorch state-vector simulator to batch circuits on the local NVIDIA GPU. PennyLane is the independent reference implementation. All three circuit variants were checked against PennyLane at nontrivial rotations; normalization, finite-difference gradients, finite-shot sampling and CUDA backpropagation were tested. This remains classical simulation of a quantum circuit. Inference uses the stored scaler and deterministic argmax.

![Selected quantum circuit](circuit.png)

The circuit diagram shows the selected architecture at a zero input with learned rotations rounded for display. During inference each encoding angle varies with the spacecraft state; the drawing's zero encoding angles are illustrative only.

## Main results

| Model | Parameters | Accuracy (mean ± SD) | Macro-F1 | Train seconds | v3 reward [95% CI] | Landed | Reward ≥200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linear | 36 | 0.846 ± 0.003 | 0.759 | 2.7 | 245.9 [240.8, 250.6] | 99% | 99% |
| Tiny MLP | 56 | 0.924 ± 0.006 | 0.882 | 4.0 | 233.1 [213.3, 246.6] | 98% | 96% |
| MLP | 4996 | 0.950 ± 0.003 | 0.926 | 4.0 | 245.3 [241.3, 249.3] | 100% | 98% |
| Q1: no CNOT | 52 | 0.716 ± 0.002 | 0.492 | 102.4 | -555.0 [-591.1, -521.8] | 0% | 0% |
| Q2: ring | 52 | 0.664 ± 0.005 | 0.386 | 103.3 | -527.3 [-591.7, -465.8] | 1% | 0% |
| Q3: re-upload | 52 | 0.650 ± 0.004 | 0.375 | 116.6 | -582.2 [-687.7, -496.2] | 0% | 0% |
| Matched MLP | 69 | 0.933 ± 0.005 | 0.897 | 5.5 | 245.5 [241.4, 249.5] | 100% | 99% |
| Q4: 8 readouts | 68 | 0.780 ± 0.004 | 0.632 | 92.5 | -217.0 [-306.4, -132.2] | 26% | 14% |


### Measured findings

- Adding ring CNOTs changed mean held-out macro-F1 by -10.6 percentage points and selected-checkpoint mean rollout reward by +27.7.
- Adding data re-uploading changed mean held-out macro-F1 by -1.1 percentage points and selected-checkpoint mean rollout reward by -54.9.
- The selected quantum policy's mean reward differed from the larger MLP by -462.2; the paired episode interval is [-551.8087538175484, -378.2687608977452]. This interval is conditional on the selected checkpoints.
- The linear baseline achieved 245.9 mean reward with only 36 parameters, versus -217.0 for the selected quantum policy's nominal 68 parameters. Parameter count alone does not establish a useful advantage.
- Exploratory Q4 changed mean macro-F1 by +14.0 points relative to Q1 and achieved 26% landing success. Its 69-parameter classical control achieved 100% landing success and 0.897 macro-F1, versus 0.632 for Q4.

Classification statistics average all three training seeds; the reported rollout score uses the checkpoint selected by validation, not an average across training seeds. Timing includes training and per-epoch validation, but excludes dependency installation, dataset preparation, final testing and rollouts. The run configuration records the GPU, Python and PyTorch versions. Reward confidence intervals are percentile bootstrap intervals from 2,000 resamples of complete environment episodes; landing-rate error bars use 95% Wilson score intervals, which remain informative at zero or 100 observed successes. These describe variation across environment seeds conditional on a selected trained checkpoint, not uncertainty across all possible training runs.

The supplementary training jobs overlapped the end of the original GPU experiments, so elapsed training times are descriptive rather than a controlled isolated throughput benchmark. They must not be interpreted as a hardware-speed comparison.

![Classification](classification.png)

![Autonomous control](rollouts.png)

All eight selected policies use environment seeds 1000–1099. A landing means the environment terminated with its +100 sleeping-body success reward; a return ≥200 is reported separately. Failures include collision and out-of-bounds termination; they are not all labeled crashes. Timeouts are separate in the raw per-episode records. Fuel counts, episode lengths and maximum absolute tilt are also recorded. Paired reward differences versus the larger MLP and episode bootstrap intervals are in `paired.json`.

## Circuit ablations and architectural limitations

![Circuit experiments](ablations.png)

Q1→Q2 isolates adding ring CNOTs; Q2→Q3 isolates repeated encoding at a fixed trainable depth and parameter count. Compare offline means across the three matched initialization seeds and the validation-selected rollout results above. These experiments do not prove a general advantage from entanglement.

A structural limitation is visible before training: with no entanglement and only Z0–Z3 readouts, Q1 cannot use input features on wires 4–7 (angle, angular velocity and leg contacts). Its head never observes those independent wires. Thus Q1→Q2 also changes which input variables can influence the measured features; a gain cannot be attributed purely to entanglement as a computational resource. An eight-observable unentangled readout with an adjusted classical control would be a useful follow-up, but would change the specified parameter budget. The fixed angle map also identifies -π and +π up to global phase for a single RY encoding, losing information at clipped extremes.

The reported 52 parameters (68 in Q4) are nominal trainable tensor entries. The final layer's RZ rotations cannot change these computational-basis probabilities before a CNOT permutation, so those eight angles are unobservable in all variants. Q1 additionally contains unused independent-wire parameters. Zero gradients for such entries are structural, rather than evidence of a barren plateau. Removing redundant rotations would be a sensible future refinement; the current implementation preserves the proposal's specified circuit for controlled comparisons. Q4 is unentangled and can be simulated efficiently as independent single-qubit states; successful behavior from Q4 would still not demonstrate an intrinsically quantum computational advantage.

## Finite-shot measurements

![Shot experiment](shots.png)

The final quantum architecture was selected on validation cross-entropy before evaluating shot budgets. We sampled shared computational-basis outcomes from the exact state probabilities, then averaged its 8 measured Z observables over 128, 512 or 1,024 shots. Shared bitstrings preserve correlations between the commuting measurements. This is finite measurement sampling, not depolarizing noise, gate errors, readout errors or physical hardware execution. Offline scores and action agreement were repeated for three measurement seeds (7000–7002). Each shot budget also received 100 complete rollouts with sampling seed 8000; rollout sampling was not repeated, so its sampling uncertainty is not separately estimated. No noise-aware retraining was performed.

| Shots | Accuracy (3 measurement seeds) | Agreement with analytic actions | Mean rollout reward |
|---|---:|---:|---:|
| 128 | 0.750 | 0.894 | -182.9 |
| 512 | 0.773 | 0.946 | -329.5 |
| 1024 | 0.778 | 0.961 | -261.9 |


## Failure analysis

![Confusion matrices](confusion.png)

The row-normalized confusion matrices identify engine commands confused with coast or other thrust. Expert-state classification and closed-loop reward answer different questions. A small decision error may lead to an unfamiliar state and a long sequence of subsequent mistakes. Different action choices can also be equally useful, so a label mismatch is not automatically a control failure. Recorded videos and trace files provide qualitative examples; aggregate results remain the quantitative evidence. The demo selection rule takes the first seed in each available outcome category rather than maximizing reward.

| Policy | Landed | Failure | Timeout | Mean steps | Main-engine action fraction | Mean maximum tilt (rad) |
|---|---:|---:|---:|---:|---:|---:|
| Q4: 8 readouts | 26 | 74 | 0 | 309 | 56.6% | 0.34 |
| MLP | 100 | 0 | 0 | 391 | 49.3% | 0.17 |


The action fraction averages each episode's main-engine fraction rather than weighting long episodes more heavily. Tilt is the absolute angle reported by the environment and is not wrapped to [-π,π]. These observed failure patterns support a diagnosis of control instability; they do not isolate its cause from limited training data, circuit features and environment transfer. Entangling gates can mix features into parity-like observables and re-uploading changes the circuit's frequency content, but this study does not identify either as the causal reason for a score change.

## Version compatibility and limits

The demonstrations were generated in LunarLander-v2, while autonomous evaluation uses maintained Gymnasium LunarLander-v3 [7]. The eight-input/four-action format is compatible, but matching shapes do not establish identical dynamics. No original PPO checkpoint was supplied or evaluated on v3, and we did not install a legacy v2 simulator. Therefore rollout results are explicitly a transfer test, and poor control cannot be attributed solely to the quantum architecture. Matched-v2 rollouts and expert-v3 reference results remain follow-up validation, not completed experiments.

The training subset is only 5,000 transitions; depth and dataset-size sweeps were optional and are not claimed. Three seeds provide a limited view of optimization variation. Only the validation-selected seed for each model received rollout evaluation. Episode-based holdout reduces temporal leakage but does not guarantee a new expert or a new task distribution. Bootstrap intervals from a fixed test seed bank are descriptive. GPU simulation timing does not forecast quantum hardware latency, and there is no evidence here for quantum speedup, sample efficiency or a competition award. The full judging rubric was not supplied.

## Conclusion

Under the specified data and optimization budget, the selected quantum policy achieved 26% terminal landing success in the v3 transfer test, compared with 100% for the larger classical MLP. These results do not establish a useful quantum advantage. They establish a reproducible implementation and expose why offline action accuracy is insufficient evidence for autonomous control. The additional readout experiment addresses one concrete architectural limitation, while its exploratory status limits claims of confirmation. Removal of redundant gates, alternative feature encodings and expert-labeled recovery states are justified follow-up experiments, rather than achievements claimed by this submission. The outcome does not rule out other quantum architectures or larger training budgets.

## Reproduction and deliverables

See `README.md` for environment setup and commands. Data hash and episode IDs are preserved. Model files include preprocessing parameters; JSON files retain epoch histories, selected checkpoints and every rollout. `summary.csv` contains the comparison table. The five figures and portable HTML report can be opened without a server. The demo command records actual policies with paired seeds and telemetry. AI assistance was used for implementation, literature verification, debugging and report drafting; empirical values were generated by the saved experiment code. No external implementation code was copied.

## References

1. Cheng, Zhang, Shen and Tao. *Quantum Imitation Learning*. https://arxiv.org/abs/2304.02480
2. Jerbi et al. *Parametrized Quantum Policies for Reinforcement Learning*. https://arxiv.org/abs/2103.05577
3. Pérez-Salinas et al. *Data Re-uploading for a Universal Quantum Classifier*. https://arxiv.org/abs/1907.02085
4. McClean et al. *Barren Plateaus in Quantum Neural Network Training Landscapes*. https://arxiv.org/abs/1803.11173
5. Ross, Gordon and Bagnell. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*. https://proceedings.mlr.press/v15/ross11a.html
6. NathanGavenski. *LunarLander-v2 expert demonstrations* (MIT). https://huggingface.co/datasets/NathanGavenski/LunarLander-v2
7. Farama Foundation. *Lunar Lander environment documentation*. https://gymnasium.farama.org/environments/box2d/lunar_lander/
8. PennyLane. *PyTorch interface*. https://docs.pennylane.ai/en/stable/introduction/interfaces/torch.html
9. Amir, Dekusar and Basu. *Effect of Hybrid Model Structure on Reinforcement Learning Performance*. QTML 2025. https://research.ibm.com/publications/effect-of-hybrid-model-structure-on-reinforcement-learning-performance
