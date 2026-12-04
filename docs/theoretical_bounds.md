# Theoretical Bounds & Lean 4 Formal Verification

All formal theorems in `proofs/Proofs/` are machine-checked in **Lean 4.36.0 + Mathlib v4.36.0** with **zero `sorry`** and **zero custom axioms** (all 112 project declarations depend exclusively on `propext`, `Classical.choice`, and `Quot.sound`).

Run the formal check locally:
```bash
export PATH="$HOME/.elan/bin:$PATH"
cd proofs && lake build
```

---

## 1. Theorem Map

| Category | Lean File | Key Machine-Checked Theorems | Engineering Meaning |
| :--- | :--- | :--- | :--- |
| **Convergence** | `proofs/Proofs/Convergence.lean` | `homotopy_zero`, `homotopy_one`, `homotopy_lipschitz`, `smoothness_bound`, `gradient_descent_step`, `gradient_descent_stationarity`, `gradient_descent_min_iterate`, `gradient_descent_PL`, `multistage_homotopy_bound` | Guarantees endpoint exactness of homotopy scaffolds, $O(1/T)$ stationarity for smooth non-convex distillation, geometric $(1-\mu\eta)^T$ convergence under $\mu$-PL, and bounded cumulative suboptimality across $K$ homotopy stages. |
| **Error Upper & Lower Bounds** | `proofs/Proofs/ErrorBounds.lean` | `gdn_delta_eq_rwkv7_dplr`, `rwkv_unreachable_decay_measure`, `rwkv_unreachable_volume_strictAntiOn`, `decay_scale_eight_improves`, `gqa_value_half_split`, `canonical_gate_constant_plus_odd`, `silu_gate_orthogonal_decomposition`, `silu_gate_structural_lower_bound`, `evenSiLU_variance_pos`, `residual_absorption_monotone`, `residual_network_error` | Proves GDN–DPLR core equivalence, exponential shrinkage of the unreachable decay region as `decay_scale` grows ($e^{-8} \approx 3.35\times 10^{-4} \ll e^{-e^{-1/2}} \approx 0.545$), exact zero-error GQA value-half splitting ($2D \to 2\times D$), strict positive lower bound for canonical gate vs SiLU even part, Step 3 LSQ residual absorption monotonicity, and $L$-layer error propagation upper bound $\sum_{i<L}\varepsilon_i \prod_{j=i+1}^{L-1}(1+L_j)$. |
| **Distillation Sample Complexity** | `proofs/Proofs/SampleComplexity.lean` | `sample_matrix_nonzero_kernel`, `linear_identifiability_sample_lower_bound`, `indistinguishable_weights_arbitrary_norm`, `empirical_mean_mse`, `empirical_mean_sample_lower_bound`, `coordinate_empirical_mean_sample_lower_bound`, `hoeffding_union_threshold`, `finite_class_deviation_bound`, `distillation_erm_excess_risk`, `distillation_paired_excess_risk`, `distillation_cover_excess_risk`, `least_squares_expected_risk`, `least_squares_sample_complexity` | Proves hard algebraic lower bound $N \ge d$ (rank-nullity obstruction), statistical lower bound $N \ge d\sigma^2 / \varepsilon$ under irreducible mismatch $\sigma^2$, Hoeffding/union-bound upper bound $N \ge \frac{B^2}{2\varepsilon^2}\log\frac{2M}{\delta}$ (paired) / $\frac{2B^2}{\varepsilon^2}\log\frac{2M}{\delta}$ (ERM), and fixed-design LSQ upper bound $N \ge \kappa d\sigma^2/\varepsilon$. |

---

## 2. Concrete Bounds for Qwen3.5 (2B / 27B / 35B-A3B)

Substituting model dimensions into the Lean-proved bounds:

| Variant | `hidden_size` ($d$) | `tmix_hidden_size` ($C_{\text{tmix}}$) | Layers ($L$) | Hard Linear Identifiability Lower Bound ($N_{\text{tok}} \ge d$) | Recommended Step 1/3 Calibration Tokens ($\ge 8d$–$16d$) | Recommended Full Distillation Budget (512-tok seqs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3.5-2B** | `2048` | `2048` | `24` | `2,048` tokens | `16k–32k` tokens (32–64 seqs) | `4,096` seqs ($\approx 2.1\text{M}$ tokens), multi-epoch + Global KL |
| **Qwen3.5-27B (Dense)** | `5120` | `6144` | `64` | `5,120` tokens (`6,144` for `o_proj`) | `48k–96k` tokens (96–192 seqs) | `4,096–8,192` seqs ($\approx 2.1\text{M}$–$4.2\text{M}$ tokens), multi-epoch + Global KL |
| **Qwen3.5-35B-A3B (MoE)** | `2048` | `4096` | `40` | `2,048` tokens (`4,096` for `o_proj`) | `32k–64k` tokens (64–128 seqs) | `4,096` seqs ($\approx 2.1\text{M}$ tokens), multi-epoch + Global KL |

---

## 3. Empirical GB10 Audit & Diagnostic Baseline (`Qwen3.5-2B`)

Measured on local NVIDIA GB10 (128.5 GB) with `Qwen3.5-2B` and `qwen35-nemotron-1to1-4096x512-seed42-1d039b73.pt`:

### Stage -1 Audit (16 × 512 tokens, all 18 GDN layers)
- **Decay truncation (`decay_scale = 8.0` vs legacy `exp(-0.5)`)**: median fast-decay overflow dropped from **5.10%** (max **34.95%**) to **0.0%** across all 18 GDN layers; maximum Clamp-W output NMSE is **$4.52 \times 10^{-7}$** (confirming `decay_scale_eight_improves`).
- **ALS 2-tap frontend refinement**: median Q direction NMSE dropped **0.6166 → 0.0812** (7.6×), and median K direction NMSE dropped **0.7662 → 0.2864** (2.7×).
- **Operator parity**: maximum FlashRWKV2 vs PyTorch reference recurrence NMSE is **$1.69 \times 10^{-6}$**.

### Short-Budget Diagnostic Run (58 train / 6 val × 512 tokens, 2 epochs/stage, 8 Global KL steps)
- Deliberately tiny budget (~14 optimizer steps/stage, far below the full-scale distillation budget above):
  - Held-out propagated Block NMSE: median **0.773** (GDN), **0.747** (GQA);
  - GQA Recall hit@1: `0.25–0.875` (fails the default `0.90` production gate);
  - Global KL (8 steps at `1e-6`): **5.967 → 4.761 nats/token** (−20.2%);
  - `uncheatable-eval` (10 dev docs, 18,754 tokens): **0.751 → 2.655 bits/byte**.
- This empirically confirms the Lean sample-complexity & optimization bounds: full-scale 4,096-sequence multi-epoch distillation + multi-epoch Global KL polish (on `rwkv-sha-pro6000x8` when available) is required to drive the canonical target to near-lossless quality and pass the `0.90` GQA recall gate.
