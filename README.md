# When a Neural Network Forgets, Is the Memory Erased or Just Rotated?

**[Live 30-Second Interactive Demo (GitHub Pages)](https://v1nayh3g.github.io/Forgetting-Erased-or-Rotated/)** | **[HuggingFace Space](https://huggingface.co/spaces/v1nayh3g/forgetting-erased-or-rotated)** | **[Precomputed Dataset](https://huggingface.co/datasets/v1nayh3g/forgetting-erased-or-rotated-results)** | **[Full Write-Up](report/writeup.md)**

When a vision network learns new object categories one task at a time, its accuracy on Task 1 collapses to **0%**. Probing frozen Layer 4 across 30 sequential `ResNet-18` runs (Split CIFAR-10 and Split CIFAR-100, 5 regimes, 3 seeds) shows that **most of Task 1's knowledge was never erased**: it stayed linearly separable (**86.7% to 92.0%** on CIFAR-10; **56.9% to 64.9%** on 20-class CIFAR-100) while rotating 54 to 73 degrees away from the frozen output head.

![Behavioral forgetting vs hidden surviving memory across Split CIFAR-10 and CIFAR-100](results/figures/fig1_erased_vs_rotated.png)

## Three Main Findings (Layer 4 at Task 5, 3-Seed Mean)

| Benchmark & Regime | T5 Class-IL | T5 Probe | Hidden Gap | Unbiased CKA | Procrustes | Soft Matching | Subspace Angle |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CIFAR-10** Plain SGD | 0.0% | 86.7% | +86.7 pts | 0.271 | 0.418 | 0.219 | 72.7 deg |
| **CIFAR-10** EWC (Fisher) | 0.0% | 92.0% | +92.0 pts | 0.456 | 0.574 | 0.239 | 66.3 deg |
| **CIFAR-10** Experience Replay | **43.6%** | 94.2% | +50.5 pts | 0.505 | 0.568 | 0.384 | 68.5 deg |
| **CIFAR-10** Replay + Anchor | 33.9% | **94.6%** | +60.7 pts | **0.683** | **0.730** | **0.591** | **65.5 deg** |
| **CIFAR-10** Joint Offline | 95.6% | 99.4% | +3.8 pts | 0.674 | 0.666 | 0.439 | 67.1 deg |
| **CIFAR-100** Plain SGD | 0.0% | 56.9% | +56.9 pts | 0.485 | 0.558 | 0.383 | 57.5 deg |
| **CIFAR-100** EWC (Fisher) | 0.0% | 64.9% | +64.9 pts | 0.549 | 0.624 | 0.405 | 54.4 deg |
| **CIFAR-100** Experience Replay | 16.9% | 69.0% | +52.1 pts | 0.585 | 0.638 | 0.420 | 45.6 deg |
| **CIFAR-100** Replay + Anchor | **18.8%** | **71.4%** | +52.6 pts | **0.687** | **0.710** | **0.603** | **40.9 deg** |
| **CIFAR-100** Joint Offline | 72.3% | 86.5% | +14.3 pts | 0.653 | 0.679 | 0.412 | 39.1 deg |

1. **Forgetting is mostly readout misalignment:** EWC preserves early Layer 2 units better than every other method (`0.728` Soft Matching on CIFAR-100) and keeps Layer 4 strongly separable (`64.9%` probe), yet still collapses to `0.0%` Class-IL because its Layer 4 subspace rotates `54.4 deg` past the frozen head.
2. **Population geometry stays stable while single neurons drift:** On Split CIFAR-100, **Joint Offline** keeps high rotation-invariant similarity (`CKA 0.653`, `Procrustes 0.679`) while rotation-sensitive **Soft Matching** plunges to `0.412` (near Plain SGD's `0.383`). Only an explicit feature anchor locks single units (`0.603`).
3. **Stability-plasticity trade-off:** Locking single units helped richer 20-class CIFAR-100 (`18.8%` vs `16.9%` Class-IL) but reduced Class-IL accuracy on binary-start CIFAR-10 (`33.9%` vs `43.6%`).

![Metric invariance hierarchy across CKA, Orthogonal Procrustes, and Soft Matching](results/figures/fig2_invariance_hierarchy.png)

## Reproduce Locally

```bash
python tests/test_metrics_cl.py
python src/run_overnight.py
```

Open the interactive visualizer locally:

```bash
python -m http.server 8001
```

Then visit `http://localhost:8001/demo/`.

## Companion Project

This study pairs with [When Does Human-Aligned AI Match a Human Brain?](https://github.com/v1nayh3g/When-Does-Human-Aligned-AI-Match-The-Brain-), which tests representational alignment on 63-channel human EEG (THINGS-EEG2).

## License

Code, figures, and derived metrics are released under the [MIT License](LICENSE).
