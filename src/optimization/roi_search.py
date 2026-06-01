"""
src/optimization/roi_search.py
-------------------------------
Find the most cost-effective NPK recipe using ROI = Efficiency / Cost.
Column names are passed in rather than hard-coded so they stay in sync
with config.yaml.
"""

import numpy as np
import torch


def get_economic_recipe(model, scaler_X, df,
                        prices: dict, device,
                        col_n: str = "N",
                        col_p: str = "P",
                        col_k: str = "K",
                        steps: int = 40,
                        min_efficiency: float = 60.0,
                        batch_size: int = 4096) -> dict:
    """
    Search the full NPK space and return the recipe with the best
    ROI (predicted efficiency / production cost) among formulations
    whose predicted efficiency exceeds *min_efficiency*.

    Parameters
    ----------
    col_n / col_p / col_k : column names from config.yaml
    batch_size            : inference chunk size to avoid OOM on large grids

    Returns
    -------
    dict with keys: N, P, K, Efficiency, Cost, ROI
    """
    model.eval()

    n_range = np.linspace(df[col_n].min(), df[col_n].max(), steps)
    p_range = np.linspace(df[col_p].min(), df[col_p].max(), steps)
    k_range = np.linspace(df[col_k].min(), df[col_k].max(), steps)

    N, P, K  = np.meshgrid(n_range, p_range, k_range)
    grid_raw = np.stack([N.ravel(), P.ravel(), K.ravel()], axis=1)

    # ── Batched inference to prevent OOM ──
    all_preds = []
    X_all = scaler_X.transform(grid_raw)
    for start in range(0, len(X_all), batch_size):
        chunk = torch.FloatTensor(X_all[start:start + batch_size]).to(device)
        with torch.no_grad():
            preds_chunk, _, _, _ = model(chunk)
        all_preds.append(preds_chunk.cpu().numpy())
    preds = np.concatenate(all_preds).flatten()

    costs   = (grid_raw[:, 0] * prices["N"]
               + grid_raw[:, 1] * prices["P"]
               + grid_raw[:, 2] * prices["K"])
    all_roi = preds / (costs + 1e-6)

    valid_mask = preds > min_efficiency
    if np.any(valid_mask):
        filtered_roi = np.where(valid_mask, all_roi, -1.0)
        best_idx = np.argmax(filtered_roi)
    else:
        best_idx = np.argmax(preds)

    return {
        "N":          grid_raw[best_idx, 0],
        "P":          grid_raw[best_idx, 1],
        "K":          grid_raw[best_idx, 2],
        "Efficiency": float(preds[best_idx]),
        "Cost":       float(costs[best_idx]),
        "ROI":        float(all_roi[best_idx]),
    }