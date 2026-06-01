"""
src/visualization/plot_contour.py
----------------------------------
All plotting routines:
  plot_results                   → 1_expert_diagnostic.png
  plot_4d_predictive_space       → 2_npk_3d_space.png
  automated_sensitivity_analysis → 3_high_res_landscape.png
  export_expert_opinions         → 4_expert_opinions.png

Every function calls plt.close("all") after saving to prevent Figure
objects from accumulating in memory during long runs.
"""

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# ── Helper ────────────────────────────────────────────────────────────────

def _to_numpy_pred(model, tensor, device):
    """Run model, return (pred_np, gate_np) as flat arrays."""
    with torch.no_grad():
        pred, gate_a, _, _ = model(tensor)
    return pred.cpu().numpy().flatten(), gate_a.cpu().numpy().flatten()


# ── 1. Expert diagnostic (3-row) ─────────────────────────────────────────

def plot_results(model, scaler_obj, df,
                 col_dist: str, col_om: str, col_alt: str, col_pb: str,
                 device, save_path: str = "1_expert_diagnostic.png"):
    model.eval()

    alt_min, alt_max = df[col_alt].min(), df[col_alt].max()
    scan_alts = np.linspace(alt_min, alt_max, 500)

    scan_inputs        = np.zeros((500, 3))
    scan_inputs[:, 0]  = df[col_dist].median()
    scan_inputs[:, 1]  = df[col_om].median()
    scan_inputs[:, 2]  = scan_alts

    scan_tensor = torch.tensor(
        scaler_obj.transform(scan_inputs), dtype=torch.float32,
        requires_grad=True
    ).to(device)

    pure_p_tensor, gate_a_tensor, _, _ = model(scan_tensor)

    grads = torch.autograd.grad(
        gate_a_tensor.sum(), scan_tensor, retain_graph=True
    )[0]
    attr_gate  = grads.abs().cpu().numpy()
    attr_gate /= (attr_gate.sum(axis=1, keepdims=True) + 1e-9)

    pure_p = pure_p_tensor.detach().cpu().numpy().flatten()
    w_bg   = gate_a_tensor.detach().cpu().numpy().flatten()
    w_src  = 1 - w_bg

    idx_boundary = np.abs(w_bg - 0.5).argmin()
    boundary     = scan_alts[idx_boundary]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 15), dpi=100)

    ax1.fill_between(scan_alts, 0, w_src, color="orange", alpha=0.6, label="生长专家权重 (A)")
    ax1.fill_between(scan_alts, 0, w_bg,  color="green",  alpha=0.3, label="机制专家权重 (B)")
    ax1.axvline(boundary, color="red", linestyle="--", lw=2, label=f"逻辑分界线: {boundary:.2f}")
    ax1.set_title("专家决策权动态切换图", fontsize=14)
    ax1.legend(loc="upper right")

    ax2.plot(scan_alts, pure_p, color="darkviolet", lw=3, label="剥离后的趋势")
    ax2.scatter(df[col_alt], df[col_pb], alpha=0.15, s=15, color="gray")
    ax2.set_title(f"解耦响应曲线 (Efficiency 随 {col_alt} 浓度变化)", fontsize=14)

    labels = [col_dist, col_om, col_alt]
    ax3.stackplot(scan_alts, attr_gate.T, labels=labels, alpha=0.8)
    ax3.set_title("代谢模式决策因子权重 (各元素对逻辑切换的贡献)", fontsize=14)
    ax3.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close("all")
    print(f"✅ Saved: {save_path}")


# ── 2. 4-D predictive space ───────────────────────────────────────────────

def plot_4d_predictive_space(model, scaler_obj, df,
                              col_dist: str, col_om: str, col_alt: str,
                              device, num_steps: int = 15,
                              save_path: str = "2_npk_3d_space.png"):
    model.eval()

    n_range = np.linspace(df[col_dist].min(), df[col_dist].max(), num_steps)
    p_range = np.linspace(df[col_om].min(),   df[col_om].max(),   num_steps)
    k_range = np.linspace(df[col_alt].min(),  df[col_alt].max(),  num_steps)

    N_grid, P_grid, K_grid = np.meshgrid(n_range, p_range, k_range)
    grid_inputs = np.c_[N_grid.ravel(), P_grid.ravel(), K_grid.ravel()]

    grid_tensor = torch.tensor(
        scaler_obj.transform(grid_inputs), dtype=torch.float32
    ).to(device)

    preds, w_bg = _to_numpy_pred(model, grid_tensor, device)
    boundary_val = grid_inputs[np.abs(w_bg - 0.5).argmin(), 2]

    fig = plt.figure(figsize=(12, 8))
    ax  = fig.add_subplot(111, projection="3d")
    sc  = ax.scatter(
        grid_inputs[:, 0], grid_inputs[:, 1], grid_inputs[:, 2],
        c=preds, cmap="viridis", s=20, alpha=0.3
    )
    ax.set_xlabel(f"{col_dist} g/L", fontsize=10)
    ax.set_ylabel(f"{col_om} g/L",   fontsize=10)
    ax.set_zlabel(f"{col_alt} g/L",  fontsize=10)
    ax.set_title(
        f"NPK Efficiency Space (Mode Switch at {col_alt} ~ {boundary_val:.2f})",
        fontsize=14
    )
    cb = plt.colorbar(sc, pad=0.1)
    cb.set_label("Predicted Efficiency (%)")
    plt.savefig(save_path)
    plt.close("all")
    print(f"✅ Saved: {save_path}")


# ── 3. High-resolution N-P contour landscape ─────────────────────────────

def automated_sensitivity_analysis(model, scaler_X, best_params: list,
                                    econ_n: float, econ_p: float,
                                    device, n_steps: int = 100,
                                    save_path: str = "3_high_res_landscape.png"):
    model.eval()
    best_n, best_p, best_k = best_params

    n_range = np.linspace(0, 60, n_steps)
    p_range = np.linspace(0, 30, n_steps)
    N, P    = np.meshgrid(n_range, p_range)

    grid_inputs = np.c_[N.ravel(), P.ravel(), np.full(N.size, best_k)]
    grid_tensor = torch.FloatTensor(scaler_X.transform(grid_inputs)).to(device)

    with torch.no_grad():
        preds, _, _, _ = model(grid_tensor)
    Z = np.maximum(0, preds.cpu().numpy().reshape(N.shape))

    plt.figure(figsize=(16, 10), dpi=150)
    cp   = plt.contourf(N, P, Z, levels=120, cmap="viridis")
    cbar = plt.colorbar(cp)
    cbar.set_label("Predicted Efficiency (%)", fontsize=12)

    plt.plot(econ_n, econ_p, marker="*", color="lime", markersize=20,
             label="Best ROI (Eco-Mode)")
    plt.plot(best_n, best_p, marker="*", color="white", markersize=18,
             markeredgecolor="black",
             label=f"AI Optimum (N={best_n:.2f}, P={best_p:.2f})")

    plt.title(
        f"Microbial Metabolic Landscape (K={best_k:.2f})",
        fontsize=16, pad=35, y=0.92
    )
    plt.subplots_adjust(top=0.88, bottom=0.12, left=0.12, right=0.95)
    plt.xlabel("Nitrogen (N) g/L",   fontsize=12)
    plt.ylabel("Phosphorus (P) g/L", fontsize=12)
    plt.legend(loc="upper right", framealpha=0.9)
    plt.savefig(save_path)
    plt.close("all")
    print(f"✅ Saved: {save_path}")


# ── 4. Expert opinion isolation ───────────────────────────────────────────

def export_expert_opinions(model, scaler_X, best_params: list,
                            device, save_path: str = "4_expert_opinions.png"):
    model.eval()
    n_axis    = np.linspace(0, 100, 100)
    test_data = np.zeros((100, 3))
    test_data[:, 0] = n_axis
    test_data[:, 1] = best_params[1]
    test_data[:, 2] = best_params[2]

    X_scaled = torch.FloatTensor(scaler_X.transform(test_data)).to(device)

    with torch.no_grad():
        f_src              = model.src_expert(X_scaled)
        f_bg               = model.bg_expert(X_scaled)
        pred_A             = model.head(f_src).cpu().numpy()
        pred_B             = model.head(f_bg).cpu().numpy()
        final, _, _, _     = model(X_scaled)
        final_pred         = final.cpu().numpy()

    plt.figure(figsize=(10, 6))
    plt.plot(n_axis, pred_A,     "orange", linestyle="--", label="Expert A (Growth)")
    plt.plot(n_axis, pred_B,     "green",  linestyle="--", label="Expert B (Inhibition)")
    plt.plot(n_axis, final_pred, "purple", linewidth=3,    label="Final Model Decision")
    plt.axvline(x=best_params[0], color="red", linestyle=":",
                label=f"AI Optimum (N={best_params[0]:.2f})")

    plt.title("Expert Opinions Isolation")
    plt.xlabel("Nitrogen (N) g/L")
    plt.ylabel("Efficiency (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path)
    plt.close("all")
    print(f"✅ Saved: {save_path}")