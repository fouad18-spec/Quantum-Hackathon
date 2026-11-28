"""Publish the frozen emergency experiment, including its failed controls."""
import json
from pathlib import Path


def main():
    root=Path('results_sensor/emergency')
    r=json.loads((root/'confirmation.json').read_text())
    a=json.loads((root/'audit.json').read_text())
    lo,hi=r['comparison']['episode_bootstrap_ci95']
    text=f'''# Emergency final-burn action classifier

The first operationally promising environment is **one irreversible emergency landing decision** in LunarLander-v3: select an immediate final burn or a delayed final burn. The trained eight-qubit sensor classifier improves expected safe landings by **{100*r['comparison']['difference']:.2f} percentage points**, with an episode-cluster bootstrap 95% interval **[{100*lo:.2f}, {100*hi:.2f}] points**, conditional on the trained models and ideal sensing assumptions.

This is a small, conditional advantage. Normal full-flight LunarLander did not show a significant advantage against a classical observer with memory. This experiment changes the mission and sensing access explicitly; it does not establish a general quantum ML advantage on ordinary numerical observations.

## Frozen confirmation

| Decision system | Expected safe landings |
|---|---:|
| Learned entangled-sensor classifier | {r['quantum_expected_landing_rate']:.2%} |
| Optimized independent sensors with optimal learned joint decoder | {r['optimized_independent_probe_expected_landing_rate']:.2%} |
| Always select delayed burn | {r['always_late_landing_rate']:.2%} |
| Always select immediate burn | {r['always_early_landing_rate']:.2%} |
| Perfect-state selection of the better program | {r['perfect_observation_landing_ceiling']:.2%} |

The frozen confirmation contains {r['cases']} states from {r['source_episodes']} source episodes. We integrated the physical measurement outcomes exactly over both actual simulator trajectories per state. These are **expected** landing rates, not counts of sampled successful flights. The deployed choice is a single sampled measurement outcome, never an argmax of inaccessible probabilities.

## What changes in LunarLander

The craft starts in a stabilized, low-altitude vertical approach. Heights and descent rates come from public LunarLander-v2 trajectories, stratified across predefined physical ranges: height 0.005–0.10 and normalized vertical velocity −0.24 to −0.02. Other kinematic coordinates are initialized at zero, and the complete vehicle including legs is relocated consistently in LunarLander-v3 physics.

An emergency computer cold-start occurs immediately before the choice. Both systems know the same starting prior and sensing model; neither has earlier telemetry in this episode. There is one simultaneous sensing window, followed by an irrevocable choice: an eight-frame main-engine pulse starting now, or starting six frames later. Both have the same maximum main-engine fuel budget. Contact handling and a common lateral stabilizer can reduce actual fuel consumption. No subsequent vertical decision is permitted.

This represents a final-burn scheduling problem after a computer restart with a limited observation deadline. It is a proposed simulation scenario, not validated spacecraft hardware or a calibrated lunar descent model. We did not erase one controller's memory while preserving the other's.

## Where quantum helps

There are four phase probes for height and four for descent rate. Every probe interacts once, simultaneously, with phase φ=0.4 atan((s−μ)/σ); calibration uses only the 128 training states. The quantum system entangles each group of four into a GHZ state, giving logical phase 4φ. Its learned binary projective measurement chooses the burn program directly. It requires eight sensing qubits, no readout ancillas, twelve CNOTs for preparation/uncomputation, and a trained two-qubit readout unitary.

Training is supervised, cost-sensitive binary action classification. For every training state, actual simulator rollouts supply both programs' safe-landing targets. The model learns the measurement maximizing expected mission success by diagonalizing the difference of the outcome-weighted sensor ensembles. Cases where both or neither program lands remain included. This is an exact optimum for the fixed quantum encoding, avoiding a variational parameter sweep.

The comparator numerically optimizes all eight independent pure-probe populations and uses the exact globally optimal joint measurement for each evaluated preparation. Allowing this quantum readout makes it stronger than any local measurement followed by classical ML for that same preparation. Preparation optimization is numerical, without a universal global certificate. We do not bound arbitrary adaptive sensing, alternative physical sensors, or unlimited sensing time.

Giving a coherent independent sensor four sequential interactions reproduces the entangled logical state, removing this advantage if four times the exposure duration is allowed. The time budget counts exposures; end-to-end gate and readout latency has not been demonstrated.

## Falsification and limits

Only 16 physical states were needed to establish that both burn schedules can uniquely succeed. We then used 128 training cases, 64 screening cases, and one frozen 256-case confirmation, with no sample-size extension. Training, screening, and confirmation use disjoint source episodes. Source features are public, but the counterfactual outcome labels are newly generated; this is a derived benchmark, not the unchanged public expert-action dataset.

Three numerical restarts of an independent-probe decoder **given confirmation labels** reached {a['test_label_oracles'][0]['landing_rate']:.2%}. This deliberately optimistic, label-leaking diagnostic still trails the quantum point estimate, but its paired interval includes zero. It is not a deployment result or a statistically secure bound over all independent probes.

The full eight-qubit PennyLane circuit agrees with compressed probabilities within {a['physical_eight_qubit_max_probability_error']:.2g}. At 99% visibility per physical probe, the quantum expected landing rate becomes {a['noise_visibility_per_probe']['0.99']['expected_landing_rate']:.2%}, and the gap against ideal independent probes is no longer statistically clear. The noise test attenuates quantum coherence while leaving the comparator ideal. Full gate noise, calibration uncertainty, and multiple independently sampled training sets remain untested.

Earlier, simpler explanations were actively falsified: ordinary numerical features favored classical ML; a four-action sensing classifier failed to fly; multiple measurements erased its classification lead; a classical particle filter removed the dramatic apparent normal-flight advantage; and a damaged-thruster screen tied on landings. See ../FINDINGS.md for these results. The current conditional confidence interval is not a family-wide correction for every exploratory environment considered.

## Reproduce

From the project directory, use `.venv\\Scripts\\python.exe -m quantum_pilot.emergency` with `screen`, `train`, `confirm`, then `audit`. Re-running these regenerates the fixed experiment and overwrites its artifacts. Generate this report with `-m quantum_pilot.emergency_report`. Run the test suite with `-m pytest -q`.

The saved `models.npz` contains calibration, encoding, and both learned measurements. `dataset_screen.npz` and `dataset_confirmation.npz` contain states, simulator seeds, targets, and confirmation probabilities/scores. JSON files record protocols written before labels, source rows, uncertainty, optimization, and complete trajectory outcome summaries. The source revision and public-data provenance remain in ../../data/source.json.
'''
    (root/'FINDINGS.md').write_text(text,encoding='utf-8')
    parent=Path('results_sensor/FINDINGS.md')
    old=parent.read_text(encoding='utf-8')
    marker='## Emergency-decision follow-up'
    if marker in old:old=old.split(marker)[0].rstrip()
    old=old.replace('No result for that proposed regime is claimed here.',
        'That regime has now been tested in the emergency-decision follow-up below.')
    old+=f'''\n\n{marker}\n\nThe cold-start final-burn classification environment now has a frozen operational confirmation: **{r['quantum_expected_landing_rate']:.2%} versus {r['optimized_independent_probe_expected_landing_rate']:.2%} expected safe landings**, difference {100*r['comparison']['difference']:.2f} points, 95% episode-cluster interval [{100*lo:.2f}, {100*hi:.2f}]. This is a conditional advantage for one irreversible emergency choice, with ideal sensors and limited exposure time. It does not reverse the normal full-flight negative result above. Noise and a test-label oracle weaken the strength of the claim. See [complete experiment and limitations](emergency/FINDINGS.md).\n'''
    parent.write_text(old,encoding='utf-8')
    print('Saved emergency/FINDINGS.md and linked parent findings')


if __name__=='__main__':main()
