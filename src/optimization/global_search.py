"""
src/optimization/global_search.py
----------------------------------
Brute-force grid search for the globally maximum predicted efficiency.
Column names are passed in rather than hard-coded so they stay in sync
with config.yaml.
"""

import numpy as np
import torch


def find_optimal_npk(model, scaler_X, df, prices: dict,
                     device,
                     col_n: str = "N",
                     col_p: str = "P",
                     col_k: str = "K",
                     steps: int = 60,
                     batch_size: int = 4096):
    """
    Scan the full NPK grid and return the point with the highest
    predicted Efficiency together with its cost information.

    Parameters
    ----------
    col_n / col_p / col_k : column names from config.yaml
    batch_size            : inference chunk size to avoid OOM

    Returns
    -------
    best_coords    : list [N, P, K]
    max_efficiency : float
    """
    model.eval()

    n_range = np.linspace(df[col_n].min(), df[col_n].max(), steps)
    p_range = np.linspace(df[col_p].min(), df[col_p].max(), steps)
    k_range = np.linspace(df[col_k].min(), df[col_k].max(), steps)

    N, P, K     = np.meshgrid(n_range, p_range, k_range)
    grid_inputs = np.c_[N.ravel(), P.ravel(), K.ravel()]

    # ── Batched inference ──
    all_preds  = []
    all_gates  = []
    X_all = scaler_X.transform(grid_inputs)
    for start in range(0, len(X_all), batch_size):
        chunk = torch.tensor(
            X_all[start:start + batch_size], dtype=torch.float32
        ).to(device)
        with torch.no_grad():
            preds_c, gate_c, _, _ = model(chunk)
        all_preds.append(preds_c.cpu().numpy())
        all_gates.append(gate_c.cpu().numpy())

    preds  = np.concatenate(all_preds).flatten()
    gate_a = np.concatenate(all_gates).flatten()

    best_eff_idx           = np.argmax(preds)
    best_n, best_p, best_k = grid_inputs[best_eff_idx]
    max_efficiency         = float(preds[best_eff_idx])

    costs = (grid_inputs[:, 0] * prices["N"]
             + grid_inputs[:, 1] * prices["P"]
             + grid_inputs[:, 2] * prices["K"])

    print("\n" + "★" * 35)
    print("🏆  微生物培养基最优配比虚拟筛选结果  🏆")
    print(f"🥇 建议最优 N 浓度: {best_n:.2f}")
    print(f"🥇 建议最优 P 浓度 :  {best_p:.2f}")
    print(f"🥇 建议最优 K 浓度 : {best_k:.2f}")
    print("-" * 35)
    print(f"🚀 预测最高培养利用率: {max_efficiency:.2f}%")
    print(f"🏆 成本={costs[best_eff_idx]:.2f}")
    print("\n" + "★" * 35)

    return [best_n, best_p, best_k], max_efficiency