# G0 Principle Ablation Report (95% Bootstrap CIs & Paired Tests)

- **Commits:** Prometheus `f258d03`, Hegemon `c6e803d`
- **Evaluation Protocol:** Frozen memory (`learn=False`) on held-out seeds; paired 1,000-resample bootstrap CIs.

## 1. Hidden-Law Lab (Tier-1, 20 Held-Out Worlds, Budget=20)

| Arm | Mean Acc | 95% CI | Mean Budget | Delta vs Full | Delta 95% CI | p-value | Sig? |
| --- | ---: | --- | ---: | ---: | --- | ---: | --- |
| `full` | 93.8% | [89.4%, 98.1%] | 19.6 | baseline | - | - | - |
| `no_epistemic` | 90.6% | [85.6%, 95.6%] | 20.0 | -0.0312 | [-0.0688, +0.0000] | 0.2318 | False |
| `no_memory` | 96.2% | [93.1%, 99.4%] | 20.0 | +0.0250 | [+0.0063, +0.0500] | 0.1329 | True |
| `no_transfer` | 95.6% | [91.9%, 98.8%] | 19.6 | +0.0187 | [+0.0000, +0.0500] | 0.5355 | False |

## 2. Scaled Hidden-Law (Tier-3, 14 Laws, FactoredBayesianBackend, 12 Held-Out Worlds, Budget=60)

| Arm | Mean Acc | 95% CI | Delta vs Full | Delta 95% CI | p-value | Sig? |
| --- | ---: | --- | ---: | --- | ---: | --- |
| `full` | 96.4% | [91.7%, 100.0%] | baseline | - | - | - |
| `no_epistemic` | 94.6% | [89.9%, 98.8%] | -0.0179 | [-0.0714, +0.0238] | 0.6813 | False |
| `no_memory` | 96.4% | [91.1%, 100.0%] | +0.0000 | [-0.0179, +0.0179] | 1.0000 | False |

## 3. Hegemon Multi-Variant Suite (8 Episodes, Micro + 6 Phase-8 Variants, 45t, `learn=False`)

| Arm | Mean Composite | 95% CI | Delta vs Full | Delta 95% CI | p-value | Sig? | Wall (s) |
| --- | ---: | --- | ---: | --- | ---: | --- | ---: |
| `full` | 0.5264 | [0.4492, 0.5784] | baseline | - | - | - | 15.5 |
| `no_hand_rules` | 0.5274 | [0.4741, 0.5800] | +0.0011 | [-0.0755, +0.0779] | 0.5415 | False | 69.9 |
| `no_epistemic` | 0.5262 | [0.4492, 0.5782] | -0.0001 | [-0.0004, +0.0000] | 1.0000 | False | 15.9 |
| `no_vsm` | 0.5264 | [0.4492, 0.5784] | +0.0000 | [+0.0000, +0.0000] | 1.0000 | False | 16.0 |
| `no_memory` | 0.5264 | [0.4492, 0.5784] | +0.0000 | [+0.0000, +0.0000] | 1.0000 | False | 18.5 |
| `no_transfer` | 0.5264 | [0.4492, 0.5784] | +0.0000 | [+0.0000, +0.0000] | 1.0000 | False | 19.5 |
| `no_mcts` | 0.5264 | [0.4492, 0.5784] | +0.0000 | [+0.0000, +0.0000] | 1.0000 | False | 21.7 |
