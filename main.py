"""
main.py
-------
BioRecipe AI — training and analysis entry point.

Usage:
    python main.py
"""

import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import r2_score

from src.data.loader import load_and_prep
from src.experts.fusion_head import NPKDecoupledModel
from src.gating.temperature_gate import print_gate_report
from src.losses.total_loss import compute_total_loss
from src.optimization.roi_search import get_economic_recipe
from src.optimization.global_search import find_optimal_npk
from src.analysis.qc_report import quality_control_report
from src.utils.logger import setup_logger, get_logger
from src.visualization.plot_contour import (
    plot_results,
    plot_4d_predictive_space,
    automated_sensitivity_analysis,
    export_expert_opinions,
)


# ── Reproducibility ───────────────────────────────────────────────────────

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── Config loader ─────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent

def load_config(path: str = "config/config.yaml") -> dict:
    full_path = BASE_DIR / path
    with open(full_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ── Prediction helper ─────────────────────────────────────────────────────

def predict_robust_bootstrap(model, input_data: list, scaler_obj, device):
    log = get_logger()
    model.eval()
    in_scaled = torch.tensor(
        scaler_obj.transform([input_data]), dtype=torch.float32
    ).to(device)
    with torch.no_grad():
        preds, gate_a, _, _ = model(in_scaled)
    eff  = preds.item()
    gate = gate_a.mean().item()
    msg  = (f"预测结果 | N={input_data[0]:.2f}  P={input_data[1]:.2f}  "
            f"K={input_data[2]:.2f} | Efficiency={eff:.2f}%  Gate={gate:.4f}")
    log.info(msg)
    print("=" * 50)
    print(f"🛡️  预测结果 (N={input_data[0]}, P={input_data[1]}, K={input_data[2]})")
    print(f"✅ Efficiency 预测值: {eff:.2f}")
    print(f"Gate mean: {gate:.4f}")
    print("=" * 50)


# ── Training loop ─────────────────────────────────────────────────────────

def train_optimized(X_tr, y_tr, X_te, y_te, scaler_X, cfg, device):
    """
    X_tr already has requires_grad=True from loader (physics_grad=True).
    No need to re-clone here.
    """
    log  = get_logger()
    tcfg = cfg["training"]

    model = NPKDecoupledModel(
        input_dim=cfg["model"]["input_dim"],
        h_dim=cfg["model"]["h_dim"],
        temp=cfg["model"]["temperature"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tcfg["lr"],
        weight_decay=tcfg["weight_decay"],
    )

    mean        = torch.tensor(scaler_X.mean_,  dtype=torch.float32).to(device)
    std         = torch.tensor(scaler_X.scale_, dtype=torch.float32).to(device)
    mue_weights = torch.tensor([1.0, 0.2, 0.2]).to(device)

    best_score = -float("inf")
    best_state = None
    no_improve  = 0
    log_interval = cfg.get("logging", {}).get("train_interval", 100)

    log.info(
        f"训练开始 | epochs={tcfg['epochs']}  lr={tcfg['lr']}  "
        f"h_dim={cfg['model']['h_dim']}  temp={cfg['model']['temperature']}  "
        f"device={device}"
    )
    t_start = time.time()

    for epoch in range(tcfg["epochs"]):
        model.train()
        optimizer.zero_grad()

        pred, gate_a, f_src, f_bg = model(X_tr)

        total_loss, loss_dict = compute_total_loss(
            pred, gate_a, f_src, f_bg,
            X_tr, y_tr, mean, std,
            mue_weights, epoch, cfg
        )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=tcfg["grad_clip"]
        )
        optimizer.step()

        if epoch % log_interval == 0:
            model.eval()
            with torch.no_grad():
                te_p, _, _, _ = model(X_te)
                r2 = r2_score(y_te, te_p.cpu().numpy())

            if r2 > best_score:
                best_score = r2
                best_state = copy.deepcopy(model.state_dict())
                no_improve  = 0
                flag = "✅ 新最优"
            else:
                no_improve += 1
                flag = ""

            log.info(
                f"Epoch {epoch:>5} | R²={r2:.4f}  best={best_score:.4f} | "
                f"Fit={loss_dict['fit']:.4f}  MUE={loss_dict['physics']:.4f}  "
                f"Ortho={loss_dict['ortho']:.4f}  Balance={loss_dict['balance']:.4f}  Part={loss_dict['participation']:.4f}  Economy={loss_dict['economy']:.4f}  {flag}"
            )

            if (no_improve >= tcfg["early_stop_patience"]
                    and epoch > tcfg["early_stop_min_epoch"]):
                log.info(f"Early stopping 触发 — Epoch {epoch}，连续 {no_improve} 次无提升")
                break

    elapsed = time.time() - t_start
    log.info(f"训练结束 | 耗时={elapsed:.1f}s  最优 R²={best_score:.4f}")

    # Guard: should never be None after ≥1 validation pass, but be safe
    if best_state is None:
        raise RuntimeError(
            "训练未产生任何有效检查点。请检查数据质量或降低 early_stop_min_epoch。"
        )

    model.load_state_dict(best_state)
    return model, best_score


# ── Entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    cfg = load_config("config/config.yaml")
    set_seed(cfg["training"]["seed"])

    # ── Logger (must be first) ────────────────────────────────────────
    log = setup_logger(cfg)

    # matplotlib font (Windows / Linux fallback)
    import matplotlib
    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"运行设备: {device}")

    # ── Output directories ────────────────────────────────────────────
    out_cfg     = cfg["outputs"]
    figures_dir = Path(out_cfg["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    log.info(f"图片输出目录: {figures_dir}")

    ckpt_path = figures_dir.parent / "best_model.pt"   # model checkpoint

    def fig_path(key: str) -> str:
        return str(figures_dir / out_cfg[key])

    cols     = cfg["columns"]
    FEATURES = [cols["dist"], cols["om"], cols["alt"]]
    TARGET   = cols["target"]

    # ── 1. Load data ──────────────────────────────────────────────────
    log.info(f"加载数据: {cfg['data']['path']}")
    X_tr_t, X_te_t, y_tr_t, y_test_raw, scaler_X, df = load_and_prep(
        path=cfg["data"]["path"],
        features=FEATURES,
        target=TARGET,
        test_size=cfg["training"]["test_size"],
        random_state=cfg["training"]["random_state"],
        physics_grad=True,   # X_tr needs grad for MUE loss
        device=device,
    )
    log.info(f"数据加载完成 | 训练集={len(y_tr_t)}条  测试集={len(y_test_raw)}条")

    # ── 2. Train ──────────────────────────────────────────────────────
    final_model, final_r2 = train_optimized(
        X_tr_t, y_tr_t, X_te_t, y_test_raw, scaler_X, cfg, device
    )
    log.info(f"最优验证 R²: {final_r2:.4f}")

    # ── 3. Save model checkpoint ──────────────────────────────────────
    torch.save(final_model.state_dict(), ckpt_path)
    log.info(f"模型已保存: {ckpt_path}")
    print(f"💾 模型已保存至: {ckpt_path}")

    # ── 4. Gate diagnostics ───────────────────────────────────────────
    print_gate_report(final_model, X_te_t)

    # ── 5. Economic recipe ────────────────────────────────────────────
    log.info("开始 ROI 经济配方搜索 ...")
    best_eco_plan = get_economic_recipe(
        final_model, scaler_X, df,
        prices=cfg["prices"],
        device=device,
        col_n=cols["dist"], col_p=cols["om"], col_k=cols["alt"],
        steps=cfg["search"]["steps_roi"],
        min_efficiency=cfg["search"]["min_efficiency_threshold"],
    )
    ECON_N, ECON_P, ECON_K = best_eco_plan["N"], best_eco_plan["P"], best_eco_plan["K"]
    log.info(
        f"Eco-Mode 最优配方 | N={ECON_N:.2f}  P={ECON_P:.2f}  K={ECON_K:.2f} | "
        f"Efficiency={best_eco_plan['Efficiency']:.2f}%  "
        f"Cost=${best_eco_plan['Cost']:.4f}  ROI={best_eco_plan['ROI']:.2f}"
    )
    print("\n" + "💰" + "=" * 45)
    print("【性价比方案 (Eco-Mode)】")
    print(f"   ➤ N={ECON_N:.2f}, P={ECON_P:.2f}, K={ECON_K:.2f}")
    print(f"   ➤ 预测利用率: {best_eco_plan['Efficiency']:.2f}%")
    print(f"   ➤ 生产成本: ${best_eco_plan['Cost']:.4f}")
    print(f"   ➤ 性价比(ROI): {best_eco_plan['ROI']:.2f}")

    # ── 6. Single-point prediction test ──────────────────────────────
    log.info("单点预测测试 [55, 15, 5]")
    predict_robust_bootstrap(final_model, [55, 15, 5], scaler_X, device)

    # ── 7. Global optimum search ──────────────────────────────────────
    log.info("开始全局最优配比网格搜索 ...")
    best_coords, best_eff = find_optimal_npk(
        final_model, scaler_X, df,
        prices=cfg["prices"],
        device=device,
        col_n=cols["dist"], col_p=cols["om"], col_k=cols["alt"],
        steps=cfg["search"]["steps_global"],
    )
    log.info(
        f"全局最优 | N={best_coords[0]:.2f}  P={best_coords[1]:.2f}  "
        f"K={best_coords[2]:.2f}  Efficiency={best_eff:.2f}%"
    )
    predict_robust_bootstrap(final_model, best_coords, scaler_X, device)

    # ── 8. Visualisations ─────────────────────────────────────────────
    log.info("开始生成可视化图表 ...")

    plot_results(
        final_model, scaler_X, df,
        col_dist=cols["dist"], col_om=cols["om"],
        col_alt=cols["alt"],   col_pb=cols["target"],
        device=device,
        save_path=fig_path("expert_diagnostic"),
    )
    log.info(f"已保存: {fig_path('expert_diagnostic')}")

    plot_4d_predictive_space(
        final_model, scaler_X, df,
        col_dist=cols["dist"], col_om=cols["om"], col_alt=cols["alt"],
        device=device,
        save_path=fig_path("npk_3d_space"),
    )
    log.info(f"已保存: {fig_path('npk_3d_space')}")

    automated_sensitivity_analysis(
        final_model, scaler_X, best_coords,
        econ_n=ECON_N, econ_p=ECON_P, device=device,
        save_path=fig_path("high_res_landscape"),
    )
    log.info(f"已保存: {fig_path('high_res_landscape')}")

    export_expert_opinions(
        final_model, scaler_X, best_coords, device,
        save_path=fig_path("expert_opinions"),
    )
    log.info(f"已保存: {fig_path('expert_opinions')}")

    # ── 9. QC report ──────────────────────────────────────────────────
    log.info("开始生成 QC 鲁棒性报告 ...")
    quality_control_report(
        final_model, scaler_X,
        best_params=[ECON_N, ECON_P, ECON_K],
        device=device,
        drift=cfg["qc"]["drift"],
        n_sim=cfg["qc"]["n_sim"],
        save_path=fig_path("qc_report"),
    )
    log.info(f"已保存: {fig_path('qc_report')}")

    log.info("=" * 60)
    log.info("全部流程完成 ✅")
    log.info("=" * 60)