# Rapid falsification protocol

Goal: find a sensor-limited LunarLander action classification environment with a reproducible quantum advantage over strong conventional systems, then test whether it survives autonomous flight.

1. Preserve the original spacecraft study. Create a new sensing study and new episode partitions within its training episodes. Reserve 100 complete episodes for confirmation; do not inspect these while screening.
2. Start with one inexpensive observation model. Compute the optimal joint quantum action measurement by a small convex program. Compare against supervised, adaptive local sensor measurements in all possible measurement orders with an unrestricted Bayes lookup classifier. Use expected physical one-copy accuracy, not argmax of an inaccessible exact probability vector.
3. Reject a candidate if it fails to beat the strong local baseline by at least 2 percentage points on screening data, or if its apparent gap disappears under a stronger conventional control. Screening confidence intervals are exploratory.
4. Only if needed, test another physically motivated observation resource: simultaneous, weak, parallel sensors with an entangled probe. Account for sensor count, interaction strength, duration and readout. Compare to the optimal joint measurement of the conventional product-probe register, which upper-bounds arbitrary subsequent classical postprocessing for that preparation. Explicitly test whether allowing longer sequential coherent sensing removes the advantage.
5. Promote one candidate to untouched confirmation only after the observation model and model-selection rule are frozen. Require a positive paired complete-episode 95% interval for classification, and separately assess closed-loop rewards on fresh simulator seeds.

Quantum sensor observations are a proposed modification to the environment. They do not represent deployed spacecraft hardware. Parameters must depend on physical state variables and specified sensing interactions, never on the expert action label at inference. Both systems receive the same underlying signals under the stated resource budget. Exact state/probability calculations are permitted internally for simulation and expected-loss optimization, but are never policy observations.

No advantage over unrestricted classical access to the eight numerical state variables is asserted. A simulation demonstrates a conditional resource comparison, not quantum hardware speedup. A learned measurement's circuit depth, preparation, coherence and extra ancillas remain implementation costs.
