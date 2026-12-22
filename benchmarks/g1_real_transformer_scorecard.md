# G1 Focused Real Transformer Scorecard — Interactive Unknown-Rule Domains

- **Commits:** Prometheus `f258d03`, Hegemon `c6e803d`
- **Real Transformers Evaluated (ZERO mock heuristics):**
  1. **ARC-AGI-3:** PyTorch Multi-Head Causal Transformer (`nn.TransformerEncoder`) trained via BC on 120 optimal games
  2. **Scaled Hidden-Law (14 Laws):** PyTorch Multi-Head Causal Transformer trained on 240 14-law probe sequences
  3. **Hegemon Unknown-Variant Adaptation:** Pre-trained Entity-Attention Transformer MaskablePPO (`checkpoints/micro_entity_final.zip` on Micro; `checkpoints/classic_entity_transfer.zip` zero-shot on Phase-8 variants)
- **Evaluation Discipline:** All Prometheus arms evaluated with `learn=False` (frozen memory) on unseen seeds; 95% bootstrap CIs & paired sign-flip p-values.

## Headline Summary (In-Distribution vs. Unknown-Rule OOD)

| Domain | Regime | Metric | N | Real Transformer | Prometheus | Paired Diff (95% CI) | p-value |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| `ARC-AGI-3` | `in_distribution_fixed_palette_controls` | win_rate | 30 | 70.0% | **100.0%** | +30.0% [+13.3%, +46.7%] | 0.0050 |
| `ARC-AGI-3` | `ood_unknown_rules_permuted_colors_controls` | win_rate | 30 | 3.3% | **100.0%** | +96.7% [+90.0%, +100.0%] | 0.0010 |
| `Scaled Hidden-Law (14 laws)` | `in_distribution_14laws_noise10` | law_acc | 16 | 75.0% | **97.3%** | +22.3% [+15.6%, +29.0%] | 0.0010 |
| `Scaled Hidden-Law (14 laws)` | `ood_high_noise22_14laws` | law_acc | 16 | 70.1% | **91.1%** | +21.0% [+13.8%, +28.6%] | 0.0010 |
| `Hegemon` | `in_distribution_micro_100t` | h2h_win_rate (comp) | 8 | 75.0% (0.446) | **25.0%** (0.516) | comp [-0.223, +0.364] | 0.6434 |
| `Hegemon` | `ood_7_phase8_variants_80t` | h2h_win_rate (comp) | 28 | 76.8% (0.530) | **23.2%** (0.413) | comp [-0.180, -0.046] | 0.0040 |

## ARC-AGI-3 Per-Family OOD Breakdown (Permuted Colors + Controls)

| Family | Games | Real PyTorch Transformer | Prometheus Active Inference |
| --- | ---: | ---: | ---: |
| `switch_door` | 5 | 0/5 | **5/5** |
| `box_push` | 5 | 0/5 | **5/5** |
| `ice_slide` | 5 | 0/5 | **5/5** |
| `color_cycle_lock` | 5 | 0/5 | **5/5** |
| `teleporter_maze` | 5 | 1/5 | **5/5** |
| `rule_shift_arena` | 5 | 0/5 | **5/5** |

- **ARC-AGI-3 OOD Ablations:** `no_epistemic+no_world_model` = `10.0%`, `no_shift_forgetting` = `83.3%` vs Full Prometheus = `100.0%`.

## Hegemon Zero-Shot Per-Variant Head-to-Head vs. Entity-Attention PPO (`classic_entity_transfer.zip`)

| Unseen Variant | Games | Prometheus Win Rate | Prom Mean Score | PPO Mean Score |
| --- | ---: | ---: | ---: | ---: |
| `earth_park` | 4 | **12.5%** | 811.8 | 816.0 |
| `climate_breakdown` | 4 | **50.0%** | 11.2 | 11.0 |
| `circumnavigation` | 4 | **0.0%** | 11.8 | 19.2 |
| `new_units` | 4 | **25.0%** | 12.0 | 17.0 |
| `tech_tree` | 4 | **0.0%** | 12.5 | 20.5 |
| `singularity` | 4 | **25.0%** | 16.5 | 18.2 |
| `nuclear_armageddon` | 4 | **50.0%** | 15.2 | 17.0 |
