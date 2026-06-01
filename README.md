# BioRecipe AI

Physics-Informed Mixture-of-Experts Framework
for Multi-Factor Optimization

---
This repository demonstrates the framework using an NPK / microbial medium optimization case study.

The architecture itself is domain-agnostic and can be adapted to:

The architecture itself is domain-agnostic and can be adapted to:

* fertilizer optimization
* microbial culture optimization
* chemical process tuning
* fermentation parameter search
* multi-factor industrial efficiency prediction


<p align="center">
  <img src="outputs/2_npk_3d_space.png" width="700">
</p>



## Core Design

The model uses two asymmetric expert networks fused by a learned gate:

- **Expert B** (deep, with residual block) — primary predictor, handles complex non-linear nutrient interactions
- **Expert A** (shallow, 2-layer) — structural regulariser, always mixed into the final output to prevent Expert B from overfitting alone

The gate is soft-constrained to `[gate_low, gate_high]` (default `[0.2, 0.8]`) via a per-sample participation loss, ensuring Expert A never drops below a minimum contribution to any prediction. This is the mechanism that controls overfitting — not dropout or weight decay, but a capacity-limited expert that is structurally forced to stay in the loop.


```
Input (N, P, K)
    │
    ├── Gate network  (Linear → LeakyReLU → Linear → Sigmoid / temp)
    │        │
    │     gate ∈ [0.2, 0.8]  ← enforced by participation loss
    │
    ├── Expert A  (Linear → SiLU → Linear)             shallow
    │
    └── Expert B  (Linear → SiLU → ResidualBlock → Linear)  deep
    
Output = gate × Expert_A  +  (1 - gate) × Expert_B  →  Head → Efficiency
```
![Expert Diagnostics](outputs/1_expert_diagnostic.png)


![Expert Opinions](outputs/4_expert_opinions.png)
---

## Loss Schedule

Training uses a 4-stage curriculum to give the gate time to settle before convergence is enforced:

| Stage | Epochs | What happens |
|-------|--------|-------------|
| 1 | 0–300 | Pure fit warm-up. `balance=0.5`, `entropy=+0.2` (explore). `participation` off. |
| 2 | 300–700 | `participation` ramps in. Gate is pushed into `[0.2, 0.8]` per sample. |
| 3 | 700–1000 | `balance` settles to base value. `entropy` neutral. Both experts stable. |
| 4 | 1000+ | `entropy` flips negative (certainty). `economy` activates. Converge. |

`balance` and `participation` are **never set to zero** at any stage. This is intentional — removing them mid-training would let the gate collapse back to Expert B.

---

## Project Structure

```
BioRecipe AI/
├── main.py                        # Entry point
├── requirements.txt
├── config/
│   ├── config.example.yaml        # Template — copy to config.yaml
│   └── config.yaml                # Your local config (git-ignored)
└── src/
    ├── data/
    │   └── loader.py              # Excel loading, scaling, splitting
    ├── experts/
    │   ├── residual_block.py      # ResidualBlock used by Expert B
    │   └── fusion_head.py         # NPKDecoupledModel
    ├── gating/
    │   └── temperature_gate.py    # Gate diagnostics
    ├── losses/
    │   └── total_loss.py          # All loss components + curriculum scheduler
    ├── optimization/
    │   ├── roi_search.py          # Best ROI recipe search
    │   └── global_search.py       # Max efficiency grid search
    ├── analysis/
    │   └── qc_report.py           # OAT sensitivity + Monte Carlo QC
    ├── visualization/
    │   └── plot_contour.py        # All 5 plotting functions
    └── utils/
        └── logger.py              # Timestamped file + console logger
```

## Quickstart

##

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

Requires Python 3.9+. GPU optional but recommended for grid searches.

### 2. Configure

```bash
cp config/config.example.yaml config/config.yaml
```

Edit `config/config.yaml`:

- Set `data.path` to your Excel file
- Set `outputs.figures_dir` and `logging.log_dir` to local directories
- Verify `columns` matches your Excel header names


### 3. Run

```bash
python main.py
```

---

## Outputs

| File | Contents |
|------|----------|
| `1_expert_diagnostic.png` | Gate switching curve + decoupled response + factor attribution |
| `2_npk_3d_space.png` | 4-D efficiency prediction space |
| `3_high_res_landscape.png` | High-res N-P contour with optimal points |
| `4_expert_opinions.png` | Expert branch isolation — why the model made its choice |
| `5_QC_Full_Report.png` | Tornado sensitivity + Monte Carlo production stability |
| `best_model.pt` | Saved model weights |
| `logs/run_YYYYMMDD_HHMMSS.log` | Full timestamped training log |


![Landscape](outputs/3_high_res_landscape.png)

![QC Report](outputs/5_QC_Full_Report.png)


## Key Configuration Parameters

| Parameter | Default | Effect |
|-----------|---------|--------|
| `gate_low` | 0.2 | Minimum Expert A contribution per sample |
| `gate_high` | 0.8 | Maximum Expert A contribution per sample |
| `loss_weights.balance` | 0.1 | Pulls gate mean toward 0.5 — never set to 0 |
| `loss_weights.participation` | 0.2 | Enforces per-sample gate boundary |
| `model.temperature` | 0.5 | Gate sharpness — lower = more decisive |
| `model.h_dim` | 64 | Expert B hidden dimension |

---

## Results (example run)

```
Best R²:        0.9748
Training time:  16.1s  (CUDA)
Global optimum: N=18.84  P=6.80  K=6.50  →  Efficiency=63.65%
Eco-Mode:       N=15.96  P=5.59  K=6.22  →  Efficiency=60.08%  ROI=55.79
Robustness:     87.1 / 100  (P95 ≥ 58.80%)
```
---

## License

MIT License — see [LICENSE](LICENSE) for details.
