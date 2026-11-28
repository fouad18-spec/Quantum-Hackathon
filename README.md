# Can a four-qubit quantum kernel learn to fly a lunar lander?

**Q//Horizon 2026 Quantum Computing Competition.** We built a quantum machine-learning classifier (a four-qubit fidelity kernel) and compared it fairly with a classical Gaussian (RBF) kernel on public expert-pilot data: from 8 lander sensor values, predict which of 4 engines the expert fires next. We then tested what changes the quantum result (entanglement, angle encoding, finite measurement shots), whether better classification means better flying, and where quantum does pay off (one-shot entangled sensing).

Every quantum circuit is exactly simulated on a CPU (4–8 qubits) and checked against PennyLane.

| Deliverable | File |
|---|---|
| Report (4 pages) | [docs/Q-Horizon-Report.pdf](docs/Q-Horizon-Report.pdf) |
| Slides (5-minute talk + Q&A backup) | [docs/Q-Horizon-Slides.pdf](docs/Q-Horizon-Slides.pdf) |
| Speaker script with timings | [docs/Q-Horizon-Speaker-Script.pdf](docs/Q-Horizon-Speaker-Script.pdf) |
| Demo videos | [docs/team/](docs/team/) |

## Results in one table

| Experiment | Quantum | Classical | Takeaway |
|---|---:|---:|---|
| **Main: classify expert actions** (4-qubit kernel vs RBF, test macro-F1, 1,024 training rows) | 66.0% | **76.6%** | Classical wins by 10.6 pts (95% CI 10.05–11.17), same learner and protocol |
| Quantum ablation: remove entanglement (no CZ) | 68.8% | — | Entanglement hurt this feature map (+2.76 pts without it) |
| Same kernel with 1,024 measurement shots per entry | 57.9% | — | Realistic measurement widens the gap |
| Fly 40 LunarLander-v3 flights with each classifier (Mirror Burn) | **37/40** | 32/40 | Classification score did not predict landings |
| Trained 8-qubit variational classifier, 100 flights | 26% | **100%** | Why we chose a fixed kernel and a convex learner |
| Where quantum helps: one-shot emergency burn, entangled vs best independent sensors | **85.94%** | 84.01% | +1.92 pts (95% CI +0.26 to +3.90), but erased by ~1–5% sensor noise |

**Dataset:** [NathanGavenski/LunarLander-v2](https://huggingface.co/datasets/NathanGavenski/LunarLander-v2) (revision `dc78c086`), 383,994 expert transitions from 1,000 flights, split by whole flight into 800/100/100. The prepared data ship in `data/`, so no download is needed.

## Run it

Python 3.13.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-sensor.txt

python -m pytest tests -q                                          # 24 tests, ~45 s
python -m quantum_pilot.kernel_study --out results/recheck.json    # main kernel benchmark, ~1 min
python -m quantum_pilot.kernel_shots --out results/recheck_shots.json
python -m quantum_pilot.kernel_reflection --rollouts --out results/recheck_mirror.json
python -m quantum_pilot.live_demo --runs 200                       # emergency burn, live single-shot replays
python -m quantum_pilot.emergency_video --case 81                  # writes emergency_demo_case81.mp4
node spaceship/ring-run.js 4                                       # Umbra Run model (Node.js)
python spaceship/ring-audit.py
```

**Interactive demo:** open `spaceship/mission-demo.html` in any browser (offline, no install). Press **Launch**, then drag **Per-probe visibility** to see the quantum edge disappear with noise.

To re-run the frozen emergency experiment without overwriting saved results, copy `results_sensor/emergency` to a new folder and run `python -m quantum_pilot.emergency confirm --root <that folder>`. Results reproduce to the last digit on the same machine; across machines, floating-point differences can move a few predictions (under 0.01% of test rows for the kernel study).

## What is where

| Path | Contents |
|---|---|
| `quantum_pilot/models.py`, `experiment.py`, `demo.py` | 8-qubit variational policy, classical baselines, training and flight evaluation |
| `quantum_pilot/kernel_study.py`, `kernel_shots.py`, `kernel_reflection.py` | Quantum fidelity kernel vs RBF, finite-shot audit, Mirror Burn symmetry and closed-loop study |
| `quantum_pilot/emergency.py`, `sensor_search.py`, `live_demo.py` | Emergency final-burn sensing experiment, GHZ sensor maths, live replay |
| `spaceship/` | Selene Descent browser demo, Umbra Run model and audit, study guides |
| `results/`, `results_sensor/` | Frozen results, checkpoints and reports |
| `tests/` | Unit and equivalence tests |

## Team and AI use

- **Andrew Rufail**: Built the original research repository: the 8-qubit variational policy and classical baselines with episode-level splits, the emergency final-burn sensing experiment with GHZ sensors, its frozen confirmation, noise and fairness audits.
- **Youssef**: Designed and ran the four-qubit kernel versus RBF benchmark, the finite-shot audit and the Mirror Burn symmetry and closed-loop study; built the Selene Descent browser demo, the Umbra Run experiment and the demo videos; drafted the first report and talk.
- **Omar**: Evaluated the candidate pilots and chose the spacecraft product; optimised the quantum simulator and emergency pipeline with equivalence tests; added the live single-shot demo and video tool; verified all experiments; managed the repository; assembled the report, slides and clean code repository.

AI tools: OpenAI Codex and Anthropic Claude assisted with code, experiments, verification and writing (details in the report, section 5). The team chose the questions, reviewed every result and is responsible for the content.
