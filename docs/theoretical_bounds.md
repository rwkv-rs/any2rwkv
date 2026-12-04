# Theoretical Bounds & Lean 4 Formal Verification

The proofs are machine-checked in **Lean 4.36.0 + Mathlib v4.36.0** with **zero `sorry`** and **zero custom axioms**. Project declarations depend only on `propext`, `Classical.choice`, and `Quot.sound`. The build prints the dependencies of the main theorems.

Run the formal check locally:
```bash
export PATH="$HOME/.elan/bin:$PATH"
cd proofs && lake build
```

---

## 1. Theorem Map

| Category | Lean File | Key Machine-Checked Theorems | Engineering Meaning |
| :--- | :--- | :--- | :--- |
| **Convergence** | `proofs/Proofs/Convergence.lean` | `homotopy_lipschitz`, `gradient_descent_stationarity`, `gradient_descent_PL`, `multistage_homotopy_bound`, `uniform_homotopy_suboptimality` | $O(1/T)$ gradient stationarity, geometric convergence under $\mu$-PL, and an explicit step-size bound for uniform homotopy stages. |
| **Error bounds** | `proofs/Proofs/ErrorBounds.lean` | `gdn_delta_eq_rwkv7_dplr`, `decay_scale_eight_improves`, `gqa_value_half_split`, `silu_gate_structural_lower_bound`, `residual_absorption_monotone`, `residual_network_error`, `student_prefix_distillation_error`, `static_attention_identity_lower_bound` | Exact recurrence transfer, structural approximation bounds, depth-independent error under student-prefix contraction, and a sharp rank obstruction for static retrieval. |
| **Sample complexity** | `proofs/Proofs/SampleComplexity.lean` | `linear_identifiability_sample_lower_bound`, `le_cam_two_point`, `signed_reveal_minimax_sample_lower_bound`, `bounded_loss_hoeffding`, `distillation_erm_excess_risk`, `ridge_expected_prediction_risk`, `ridge_sample_complexity` | $N\ge d$ for linear identifiability, a minimax lower bound over all estimators, a finite-class ERM bound from bounded losses, and an exact spectral ridge risk. |

### Fixed-design ridge prediction risk

Let $\lambda_i\ge 0$ be eigenvalues of the normalized Gram matrix $X^\top X/N$, and let $r\ge 0$ be the ridge penalty on that normalization. For $\lambda_i+r>0$, the spectral normal equation used by `ridge_expected_prediction_risk` is

$$
(\lambda_i+r)\widehat w_i
=\lambda_i w_i^\star+\sqrt{\lambda_i/N}\,\xi_i.
$$

The projected noise $\xi_i$ has mean zero and second moment $\sigma^2$. Taking the expectation of squared prediction error in this Gram metric gives

$$
\mathbb E\sum_i\lambda_i(\widehat w_i-w_i^\star)^2
=\sum_i\frac{r^2\lambda_i}{(\lambda_i+r)^2}(w_i^\star)^2
+\frac{\sigma^2}{N}d_2,\qquad
d_2=\sum_i\left(\frac{\lambda_i}{\lambda_i+r}\right)^2,\quad
d_{\mathrm{eff}}=\sum_i\frac{\lambda_i}{\lambda_i+r}.
$$

The exact variance budget is equivalent to $N\ge d_2\sigma^2/\varepsilon_{\mathrm{var}}$ by `ridge_variance_budget_iff`. The inequality $d_2\le d_{\mathrm{eff}}\le d$ gives the sufficient budget $N\ge d_{\mathrm{eff}}\sigma^2/\varepsilon_{\mathrm{var}}$. With $r>0$, $d_{\mathrm{eff}}<d$ for $d>0$, and $d_2<d_{\mathrm{eff}}$ if some eigenvalue is positive. Coordinatewise spectral decay strictly decreases $d_{\mathrm{eff}}$ at positive penalty if any eigenvalue decreases strictly. At zero penalty every positive eigenvalue carries weight one.

`ridge_threshold_strictly_smaller` compares the sufficient variance threshold numerically with the existing least-squares parameter-risk threshold $\kappa d\sigma^2/\varepsilon_{\mathrm{var}}$. For $d>0$, $\sigma^2>0$, $\varepsilon_{\mathrm{var}}>0$, and $\kappa\ge 1$, the ridge threshold is strictly smaller if $\kappa>1$ or $r>0$. The total ridge prediction risk includes the squared bias displayed above.

### Minimax lower bound over all estimators

`le_cam_two_point` bounds the larger squared risk under two densities by $(\theta_1-\theta_0)^2/4$ times their overlap $\int\min(p_0,p_1)\,d\mu$. This overlap is $1-\operatorname{TV}(P_0,P_1)$ for probability densities. The proof uses nonnegative extended integrals, so it covers measurable estimators with infinite risk. `finite_product_overlap` lower-bounds product-law overlap by the product of the individual overlaps.

For $N>0$, the explicit one-dimensional family observes zero with probability $1-q$ and the signed amplitude $\pm a$ with probability $q=1/(2N)$, where $a=\sqrt{\sigma^2/[q(1-q)]}$. The means are $\pm qa$ and both variances equal $\sigma^2$. The $N$-observation laws have overlap at least $(1-q)^N\ge 1/2$, giving worst-case squared risk at least $\sigma^2/(4N)$ for every estimator. Taking independent coordinates gives a Boolean hypercube of laws. `signed_reveal_minimax` pairs neighboring vertices and sums the coordinate risk bounds, allowing each estimate to use the entire sample. Uniform squared-error risk at most $\varepsilon>0$ therefore requires $N\ge d\sigma^2/(4\varepsilon)$ over the class of distributions with the prescribed coordinate variance.

### Hoeffding concentration and finite-class ERM

`bounded_loss_hoeffding` applies Mathlib's `hasSubgaussianMGF_of_mem_Icc`, the independent-sum MGF bound, and `HasSubgaussianMGF.measure_ge_le` to both signs of the centered sum. For independent losses in $[0,B]$ with a common mean it gives

$$
P\{|\widehat R(\theta)-R(\theta)|\ge t\}
\le 2\exp(-2Nt^2/B^2).
$$

For a finite class of size $M$, `distillation_erm_excess_risk` derives this tail from the loss hypotheses for each candidate. With $t=\varepsilon/2$ and $N\ge (2B^2/\varepsilon^2)\log(2M/\delta)$, a measurable empirical minimizer has excess risk relative to a population minimizer at most $\varepsilon$ with probability at least $1-\delta$. The paired and cover theorems use their stated comparator-tail hypothesis.

### Student-prefix alignment and static identity retrieval

`residual_network_error` controls teacher-prefix error by $\sum_{i<L}\varepsilon_i\prod_{i<j<L}(1+\operatorname{lip}_j)$. `student_prefix_distillation_error` starts with equal input states and assumes each student-prefix fit satisfies $e_{i+1}\le\alpha e_i+\varepsilon_{\mathrm{local}}$, where $e_i=\|h_S(i)-h_T(i)\|$ and $0\le\alpha<1$. It gives

$$
e_L\le \varepsilon_{\mathrm{local}}\frac{1-\alpha^L}{1-\alpha}
\le \frac{\varepsilon_{\mathrm{local}}}{1-\alpha}.
$$

The ceiling is independent of depth for fixed $\alpha$ and $\varepsilon_{\mathrm{local}}$. The second inequality is strict for $\alpha>0$ and $\varepsilon_{\mathrm{local}}>0$.

For static query and key features $\Phi_Q,\Phi_K\in\mathbb R^{T\times m}$, the product $\Phi_Q\Phi_K^\top$ has rank at most $m$. For $m\le T$, `static_attention_identity_lower_bound` proves $\|I_T-\Phi_Q\Phi_K^\top\|_F^2\ge T-m$ by applying Bessel's inequality to the kernel directions of $\Phi_K^\top$. Choosing both feature matrices as $[I_m;0]$ attains equality. At $m=128$ and $T\in\{256,512,1024\}$ the idealized squared Frobenius floors are $128$, $384$, and $896$. The `evaluate_gqa_recall` probe uses one planted needle and live recurrent controls and reports hit@1. The theorem concerns simultaneous identity retrieval with a single static attention matrix.

### Uniform homotopy schedule

For $K>0$ stages with $\lambda_k=k/K$, `uniform_homotopy_suboptimality` uses the Lipschitz constant $\|\mathrm{target}-\mathrm{source}\|$ of the affine homotopy. If each objective shock is at most $M$ times the change in the interpolated quantity and each stage contracts the perturbed gap by $\rho\in[0,1)$, then

$$
\mathrm{gap}_K\le
\rho^K\mathrm{gap}_0+
\frac{\rho}{1-\rho}\frac{M\|\mathrm{target}-\mathrm{source}\|}{K}.
$$

The second term is $O(1/(K(1-\rho)))$ at fixed $M$ and endpoint distance.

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
- The full-scale budget in the table is a calibration recommendation. Applying the formal risk and convergence bounds to this run would require measuring its loss, spectrum, or contraction parameters.
