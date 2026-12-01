# When a Neural Network Forgets, Is the Memory Erased or Just Rotated?

When a vision network learns new object categories one task at a time, its accuracy on Task 1 collapses to 0%. That collapse looks like erasure. Probing the frozen hidden layers tells a different story.

Across 30 sequential ResNet-18 training runs (2 benchmarks, 5 regimes, 3 random seeds), most of Task 1's knowledge stayed linearly separable inside Layer 4 even when the network scored 0.0% in Class-Incremental evaluation. Under Plain SGD on Split CIFAR-10, a fresh linear probe recovered **86.7%** accuracy from frozen Layer 4 after four intervening tasks (+86.7 points above Class-IL). Under EWC, Class-IL still hit 0.0%, yet the retrained probe reached **92.0%** (+92.0 points). The same split held on the harder 20-class-per-task Split CIFAR-100 benchmark: Plain SGD dropped to 0.0% Class-IL while retaining **56.9%** linear probe accuracy, and EWC retained **64.9%** (compared to 5.0% chance).

![Behavioral forgetting vs hidden surviving memory across Split CIFAR-10 and CIFAR-100](../results/figures/fig1_erased_vs_rotated.png)

## Setup and Mathematical Invariance Hierarchy

We trained a CIFAR-adapted ResNet-18 sequentially across 5 tasks on Split CIFAR-10 (2 classes per task, 25 epochs per task) and Split CIFAR-100 (20 classes per task, 30 epochs per task) across seeds 42, 137, and 2026. Five regimes span the continual-learning spectrum: Plain SGD, diagonal-Fisher EWC, class-balanced Experience Replay (200 images on CIFAR-10; 1,000 on CIFAR-100), Replay + Feature Anchor (DER-style MSE anchor on stored Layer 4 features), and a Joint Offline upper bound retrained on all tasks seen up to Task $t$. All episodic buffers, Fisher matrices, and retrained linear probes used strictly training splits; `tests/test_metrics_cl.py` verified zero test overlap and the exact invariance properties of every geometric metric.

At every task boundary (`T1` through `T5`), we compared Task 1's frozen test representations $X_1^{(1)}$ against $X_1^{(t)}$ through three metrics with progressively stricter symmetries:

1. **Unbiased Linear CKA:** invariant to orthogonal rotations and isotropic scaling.
2. **Orthogonal Procrustes Similarity:** normalized Kendall shape similarity whose angular distance obeys the triangle inequality.
3. **Soft Matching Score ($s_T$):** permutation-invariant across neurons yet strictly rotation-sensitive, solved via exact Birkhoff-von Neumann assignment on centered unit tuning curves.

## Population Stability vs. Single-Neuron Drift

Comparing those three metrics side by side exposed a clean separation between population geometry and individual unit tuning.

![Metric invariance hierarchy across CKA, Orthogonal Procrustes, and Soft Matching](../results/figures/fig2_invariance_hierarchy.png)

On Split CIFAR-100, **Joint Offline** training (our 72.3% Class-IL, 86.5% probe upper bound) maintained strong population similarity at T5 under rotation-invariant metrics (CKA **0.653**, Procrustes **0.679**), yet dropped sharply on rotation-sensitive Soft Matching (**0.412**), sitting almost directly on top of Plain SGD (**0.383**) and EWC (**0.405**). Standard Experience Replay showed the exact same pattern: high probe retention (69.0%) and moderate CKA (0.585) paired with low Soft Matching (0.420).

Adding an explicit Layer 4 feature anchor (**Replay + Feature Anchor**) broke that dissociation. It lifted Soft Matching to **0.603** on CIFAR-100 and **0.591** on CIFAR-10, beating even Joint Offline training on single-unit stability while also leading CKA (0.687) and Procrustes (0.710). Optimal multi-task representations and replay preserve population geometry while allowing single units to rotate freely, echoing representational drift observed in biological cortex.

## Subspace Rotation, Depth, and Honest Trade-Offs

Three additional diagnostics clarified why each method behaves the way it does.

![Depth profile of unit drift, subspace rotation angles, and manifold separability on Split CIFAR-100](../results/figures/fig3_subspace_and_manifolds.png)

- **Why EWC fails Class-IL despite protecting representations:** In Layer 2 (early visual filters), EWC actually achieved the highest single-unit preservation of any method on CIFAR-100 (Soft Matching **0.728** at T5, beating Replay at 0.676 and Joint at 0.545). By Layer 4, however, EWC's top-10 principal subspace still rotated by **54.4 degrees** (close to Plain SGD at 57.5 degrees), leaving the frozen Task-1 readout misaligned with the new-task logits.
- **Manifold separability separates replay from regularization:** Measuring the ratio of inter-class centroid distance to within-class RMS radius across the 20 Task-1 classes on CIFAR-100 showed Plain SGD and EWC collapsing from 1.30 down to ~0.80 by T4. Replay slowed the drop (0.99 at T5), while Replay + Feature Anchor held separability at **1.17**, tracking Joint Offline (1.23) closely.
- **Over-anchoring single units can hurt on simple tasks:** On 2-class Split CIFAR-10, Replay + Feature Anchor produced the highest CKA (0.683), Procrustes (0.730), Soft Matching (0.591), and Probe accuracy (94.6%), yet scored **lower** in Class-IL accuracy (**33.9%**) than unanchored Experience Replay (**43.6%**). Freezing single units too tightly on an initially binary task restricted the plasticity needed to calibrate all 10 class logits later. On richer 20-class Split CIFAR-100, the same anchor helped both Class-IL (18.8% vs 16.9%) and Probe accuracy (71.4% vs 69.0%).
- **Semantic rebound at T5 on Split CIFAR-10:** Because Tasks 2 through 4 contain animals (*bird/cat, deer/dog, frog/horse*) while Task 5 returns to vehicles (*ship/truck*), Plain SGD and EWC both rebounded sharply in Task-1 CKA, Procrustes, and Probe accuracy at T5 when vehicle features became useful again.

## Summary Table at Task 5 (3-Seed Mean, Layer 4)

| Benchmark & Regime | T5 Class-IL | T5 Probe | Hidden Gap | CKA | Procrustes | Soft Matching | Subspace Angle |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CIFAR-10** Plain SGD | 0.0% | 86.7% | +86.7 pts | 0.271 | 0.418 | 0.219 | 72.7 deg |
| **CIFAR-10** EWC (Fisher) | 0.0% | 92.0% | +92.0 pts | 0.456 | 0.574 | 0.239 | 66.3 deg |
| **CIFAR-10** Experience Replay | **43.6%** | 94.2% | +50.5 pts | 0.505 | 0.568 | 0.384 | 68.5 deg |
| **CIFAR-10** Replay + Anchor | 33.9% | 94.6% | +60.7 pts | **0.683** | **0.730** | **0.591** | **65.5 deg** |
| **CIFAR-10** Joint Offline | 95.6% | 99.4% | +3.8 pts | 0.674 | 0.666 | 0.439 | 67.1 deg |
| **CIFAR-100** Plain SGD | 0.0% | 56.9% | +56.9 pts | 0.485 | 0.558 | 0.383 | 57.5 deg |
| **CIFAR-100** EWC (Fisher) | 0.0% | 64.9% | +64.9 pts | 0.549 | 0.624 | 0.405 | 54.4 deg |
| **CIFAR-100** Experience Replay | 16.9% | 69.0% | +52.1 pts | 0.585 | 0.638 | 0.420 | 45.6 deg |
| **CIFAR-100** Replay + Anchor | **18.8%** | **71.4%** | +52.6 pts | **0.687** | **0.710** | **0.603** | **40.9 deg** |
| **CIFAR-100** Joint Offline | 72.3% | 86.5% | +14.3 pts | 0.653 | 0.679 | 0.412 | 39.1 deg |

Measuring forgetting with a single behavioral score hides what changed inside the network. Combining retrained probes with metrics across the invariance hierarchy shows that standard continual learners rarely erase old visual features completely; they rotate the population subspace away from the readout while letting individual neurons drift.
