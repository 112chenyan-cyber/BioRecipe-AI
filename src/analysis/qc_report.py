"""
src/analysis/qc_report.py
--------------------------
Quality-control report:
  - One-at-a-time (OAT) sensitivity  → Tornado chart
  - Correlated Monte Carlo simulation → Production stability histogram
"""

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")   # non-interactive backend, safe for scripts
import matplotlib.pyplot as plt

from src.utils.logger import get_logger


def quality_control_report(model, scaler_X, best_params: list,
                            device, drift: float = 0.05,
                            n_sim: int = 1000,
                            save_path: str = "5_QC_Full_Report.png"):
    """
    Parameters
    ----------
    best_params : [N, P, K]  raw (unscaled) optimal concentrations
    drift       : fractional perturbation for OAT (+/-) and MC sigma
    n_sim       : number of Monte Carlo samples
    """
    log   = get_logger()
    model.eval()
    names           = ["Nitrogen (N)", "Phosphorus (P)", "Potassium (K)"]
    best_params_arr = np.array(best_params, dtype=float)

    # ── Baseline prediction ────────────────────────────────────────────
    with torch.no_grad():
        base_out = model(
            torch.FloatTensor(scaler_X.transform([best_params])).to(device)
        )
        base_eff = base_out[0].item()

    # ── Part A: OAT sensitivity ────────────────────────────────────────
    col_h      = f"High (+{int(drift * 100)}%)"
    col_l      = f"Low (-{int(drift * 100)}%)"
    oat_results = []

    for i in range(3):
        p_high = best_params_arr.copy()
        p_low  = best_params_arr.copy()

        p_high[i] *= (1 + drift)
        # Guard against zero: ensure the low perturbation is not 0
        p_low[i]   = max(best_params_arr[i] * (1 - drift), 1e-3)

        batch = torch.FloatTensor(
            scaler_X.transform([p_high, p_low])
        ).to(device)
        with torch.no_grad():
            outputs, _, _, _ = model(batch)
            eff_high = outputs[0].item()
            eff_low  = outputs[1].item()

        oat_results.append({
            "Feature":     names[i],
            col_h:         eff_high - base_eff,
            col_l:         eff_low  - base_eff,
            "Sensitivity": abs(eff_high - eff_low),
        })

    # ── Part B: Correlated Monte Carlo ────────────────────────────────
    cov_matrix = np.array([
        [1.0, 0.5, 0.2],
        [0.5, 1.0, 0.2],
        [0.2, 0.2, 1.0],
    ])
    sigma     = drift / 2
    real_cov  = (sigma ** 2) * cov_matrix
    noises    = np.random.multivariate_normal([0, 0, 0], real_cov, size=n_sim)
    perturbed = best_params_arr * (1 + noises)
    # Clamp to non-negative
    perturbed = np.clip(perturbed, 1e-3, None)

    X_mc = torch.FloatTensor(scaler_X.transform(perturbed)).to(device)
    with torch.no_grad():
        preds_mc, _, _, _ = model(X_mc)
        mc_results = preds_mc.cpu().numpy().flatten()

    # ── Visualisation ─────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), dpi=120)

    df_oat = pd.DataFrame(oat_results).sort_values("Sensitivity")
    ax1.barh(df_oat["Feature"], df_oat[col_h], color="#ff7f7f", label="High (+5%)")
    ax1.barh(df_oat["Feature"], df_oat[col_l], color="#7fbfff", label="Low (-5%)")
    ax1.axvline(0, color="black", lw=1.2)
    ax1.set_title("因子敏感度归因 (谁在影响产率?)", fontsize=14)
    ax1.set_xlabel("产率偏移量 (%)", fontsize=12)
    ax1.legend()

    p95_limit = np.percentile(mc_results, 5)
    ax2.hist(mc_results, bins=35, color="mediumseagreen", alpha=0.7, edgecolor="white")
    ax2.axvline(base_eff,  color="red",    linestyle="--",
                label=f"理论最优: {base_eff:.2f}%")
    ax2.axvline(p95_limit, color="orange", lw=2,
                label=f"安全底线 (P95): {p95_limit:.2f}%")
    ax2.set_title("生产稳定性模拟 (大规模生产会怎样?)", fontsize=14)
    ax2.set_xlabel("预测利用率 (%)", fontsize=12)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close("all")   # prevent Figure objects from accumulating in memory

    # ── Console + log report ──────────────────────────────────────────
    print("\n🛡️  配方鲁棒性评估报告:")
    for _, row in df_oat.iterrows():
        status = "🚩 敏感" if row["Sensitivity"] > 2 else "✅ 稳健"
        print(f" -> {row['Feature']}: 波动影响 {row['Sensitivity']:.2f}% | 结论: {status}")
        log.info(f"QC-OAT | {row['Feature']}: Δ={row['Sensitivity']:.2f}% | {status}")

    top_factor    = df_oat.iloc[-1]["Feature"]
    mean_mc       = float(np.mean(mc_results))
    robust_score  = 100 - (base_eff - p95_limit) * 10

    summary = (
        f"QC summary | 最关键因子={top_factor}  "
        f"生产期望={mean_mc:.2f}%  P95={p95_limit:.2f}%  "
        f"稳健性={robust_score:.1f}/100"
    )
    log.info(summary)

    print("\n" + "🛡️ " + "=" * 45)
    print("【工业级质量控制评估报告】")
    print(f" 1. 最关键因子: {top_factor} (影响最大)")
    print(f" 2. 生产期望值: {mean_mc:.2f}%")
    print(f" 3. 风险预警区: 95% 的批次利用率将不低于 {p95_limit:.2f}%")
    print(f" 4. 稳健性评分: {robust_score:.1f} / 100")
    print("=" * 48 + "\n")