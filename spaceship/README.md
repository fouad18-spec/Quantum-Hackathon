# Spacecraft: LunarLander action classification

## Umbra Run

Three independent debris fronts make up a fictional 100 km planetary-ring crossing. At each front, both controllers choose port or starboard from one sensing window and eight probe interactions. A run ends at the first lane with less than 1.2 km of clearance. The video represents that threshold as a collision. Clearance, phase, and visibility are synthetic.

Run `node spaceship/ring-run.js` from the repository root for exact completion probabilities and the selected film replay. Pass a seed as the first argument to inspect another replay. Each front averages over 183 equally weighted debris configurations and every possible readout. The three front probabilities multiply because the fronts are modeled independently. At ideal visibility, completion is 29.2% for independent probes and 44.8% for entangled probes. At 80% visibility, completion is 25.7% and 23.4%, respectively. The sequential control matches the entangled readout using four sensing windows at each front.

The [technical walkthrough and stronger baseline](UMBRA-EXPERIMENT.md) explain the sensor model and compare all 22 probe groupings under noise.

## Selene Descent interactive demo

Open [mission-demo.html](mission-demo.html) locally in a browser. No server or Python environment is required. The synchronized playbacks begin at 12 km and 155 m/s descent. At T+95 s and 2.2 km altitude, each controller chooses the west or east site. Touchdown is at T+175 s. The playbacks share a cubic guidance profile under constant lunar gravity, and touchdown is classified using the selected site's synthetic slope and a 12° limit. The terrain drawing is schematic and uses vertical exaggeration.

The classical sensing model uses eight independent single-probe measurements. The quantum model uses two four-probe GHZ parity measurements during the same exposure window. For a group with `n` coherent phase interactions, the probability of a positive readout is `(1 + visibility^n × sin(n × phase)) / 2`. Both models use the exact likelihood of the observed count to maximize posterior safe-touchdown probability, with ties resolved west. The sequential control reproduces the GHZ likelihood with four successive interactions per independent probe, using four sensing windows for the same total of eight interactions. This model assumes independent visibility loss per interaction. [Phase sensing background](https://arxiv.org/abs/1102.2318)

The exact rates average over all readouts and 123 equally weighted synthetic terrain cases. At ideal visibility, expected safe touchdowns are 66.1% for independent probes and 76.1% for GHZ or sequential probes. At 80% visibility, the respective one-window rates are 63.2% and 60.9%. Perfect terrain knowledge gives an 86.2% ceiling because some cases have two unsafe sites. The playback samples one shared terrain and separate readouts. **Find different outcomes** selects a replay and the exact rates continue to use the full terrain distribution.

The beacon phase is a synthetic proxy for the difference between site slopes. The browser evaluates idealized measurement probabilities on a classical computer. The demo illustrates a conditional sensing benefit and its sensitivity to coherence. The recorded LunarLander experiments below supply the repository's separate research evidence.

## LunarLander action classifier

An 8-qubit behavioral-cloning classifier chooses one of four discrete thruster actions from eight observed LunarLander state values. Classical controls receive the same observed inputs and episode-separated demonstrations. Learned policies are then evaluated in complete Gymnasium LunarLander-v3 episodes.

## Latest saved result

The exploratory Q4 circuit measures all eight qubits and has68 nominal learned weights. It achieves78.0% mean classification accuracy, with its selected checkpoint reaching26% terminal landing success and mean rewardÃƒÂ¢Ã‹â€ Ã¢â‚¬â„¢217 over100 fixed environment seeds. The69-weight matched MLP reaches100% landing success. This is a v2-demonstrationÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢v3-environment transfer study, not a quantum win.

Read [the full report](../results/REPORT.md), [HTML report](../results/REPORT.html), and [verification record](../docs/VALIDATION.md). Reports distinguish classification accuracy, terminal landing and rewardÃƒÂ¢Ã¢â‚¬Â°Ã‚Â¥200.

## Setup and run

From the repository root, after creating `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m quantum_pilot.experiment evaluate
.\.venv\Scripts\python.exe -m quantum_pilot.demo
.\.venv\Scripts\python.exe -m quantum_pilot.report
```

Saved prepared observations, source revision, episode splits and trained checkpoints are included, allowing evaluation without retraining. To rebuild the data and repeat training:

```powershell
.\.venv\Scripts\python.exe -m quantum_pilot.experiment prepare
.\.venv\Scripts\python.exe -m quantum_pilot.experiment train
.\.venv\Scripts\python.exe -m pytest tests/test_data.py tests/test_quantum.py -q
```

The raw source is [NathanGavenski/LunarLander-v2](https://huggingface.co/datasets/NathanGavenski/LunarLander-v2), pinned in `data/source.json`. Training uses5,000 demonstrations and seeds7,17,27; splits are by complete episode. The source, paths and recorded results are unchanged from the local experiment. The custom PyTorch statevector simulator is independently checked against PennyLane. No physical quantum processor was used.


## Later spacecraft mission/sensor extensions

The later code in `quantum_pilot/sensor_search.py`, `sensor_report.py`, `emergency.py` and `emergency_report.py` is also preserved, together with `results_sensor/`. It studies modified sensing access and an irreversible final-burn scheduling decision in actual LunarLander physics. These are supplementary spacecraft variants, separate from ordinary numerical-observation behavioral cloning and from the ScienceWorld agent project.

The [emergency final-burn report](../results_sensor/emergency/FINDINGS.md) records a conditional1.92-percentage-point expected safe-landing improvement over its independent-sensor control under idealized sensing assumptions. This is not a general quantum-ML advantage or a result for ordinary full-flight control. The [sensor report](../results_sensor/FINDINGS.md) preserves its assumptions, stronger classical memory controls and limitations.

Install `requirements-sensor.txt` only to explore those optional extensions; it adds the convex-optimization solvers they use. The36-test publication check covers the primary three task implementations, not a new rerun of every historical sensor experiment. Existing reports retain their original validation records.
