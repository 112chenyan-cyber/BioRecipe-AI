"""
src/losses/total_loss.py
------------------------
Individual loss components and the combined loss assembler.

设计意图：
  Expert A（浅网络）作为正则化约束，防止 Expert B（深网络）过拟合。
  gate 必须保持双边参与，A 的持续混入才能起到正则效果。
  所有调度的核心目标：让 gate 在整个训练过程中保持在 [0.25, 0.75] 区间内。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Individual components ──────────────────────────────────────────────────

def loss_fit(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return nn.MSELoss()(pred, target)


def loss_physics(pred: torch.Tensor, X_tr: torch.Tensor,
                 mue_weights: torch.Tensor) -> torch.Tensor:
    """MUE 单调性约束，X_tr 需要 requires_grad=True。"""
    grads = torch.autograd.grad(pred.sum(), X_tr, create_graph=True)[0]
    return torch.mean(torch.relu(-grads) * mue_weights)


def loss_ortho(f_src: torch.Tensor, f_bg: torch.Tensor) -> torch.Tensor:
    """专家特征解耦：最小化两个专家输出的余弦相似度。"""
    cos_sim = F.cosine_similarity(f_src, f_bg, dim=1)
    return torch.mean(torch.abs(cos_sim))


def loss_balance(gate_a: torch.Tensor) -> torch.Tensor:
    """
    双边均衡约束：gate 均值拉向 0.5。
    这是保证 Expert A 持续参与（起正则化作用）的核心 loss。
    权重绝对不能在训练中途归零。
    """
    return torch.abs(gate_a.mean() - 0.5) ** 2


def loss_participation(gate_a: torch.Tensor,
                       low: float = 0.2,
                       high: float = 0.8) -> torch.Tensor:
    """
    参与度惩罚（新增）：
    惩罚任何样本的 gate 跑出 [low, high] 区间。
    即使 balance 把均值拉回 0.5，也可能存在部分样本 gate 极端偏向 0 或 1。
    这个 loss 直接对每个样本的 gate 施加软边界约束，
    确保 A 在每一个输入上都保持最低限度的参与度（不低于 low）。
    """
    penalty_low  = torch.relu(low  - gate_a)   # gate < low  → 惩罚
    penalty_high = torch.relu(gate_a - high)   # gate > high → 惩罚
    return torch.mean(penalty_low ** 2 + penalty_high ** 2)


def loss_entropy(gate_a: torch.Tensor) -> torch.Tensor:
    """
    Gate 二元熵。
    正权重 → 鼓励不确定性（探索）。
    负权重 → 鼓励确定性（收敛）。
    """
    eps = 1e-6
    entropy = -(
        gate_a * torch.log(gate_a + eps)
        + (1 - gate_a) * torch.log(1 - gate_a + eps)
    )
    return torch.mean(entropy)


def loss_economy(gate_a: torch.Tensor, X_tr: torch.Tensor,
                 pred: torch.Tensor, mean: torch.Tensor,
                 std: torch.Tensor, price_n: float,
                 price_p: float, price_k: float) -> torch.Tensor:
    """ROI 经济正则，gate detach 防止经济信号污染 gate 梯度。"""
    X_physical = X_tr * std + mean
    total_cost = (
        X_physical[:, 0] * price_n
        + X_physical[:, 1] * price_p
        + X_physical[:, 2] * price_k
    ).unsqueeze(1)
    roi = total_cost / (pred + 1e-6)
    return torch.mean(gate_a.detach() * roi)


# ── Epoch-aware weight scheduler ─────────────────────────────────────────

def get_epoch_weights(epoch: int, cfg: dict) -> dict:
    """
    调度原则：balance 和 participation 全程不归零。

    阶段 1  0–300    预热：fit 为主，balance 高位保持，entropy 正（探索）
    阶段 2  300–700  稳定：balance 缓慢收敛到基准值，participation 逐步介入
    阶段 3  700–1000 收紧：entropy 中性，participation 满权重
    阶段 4  1000+    确定：entropy 翻负，economy 开启

    balance 全程下限 = base 值（绝不归零）
    participation 全程保留，防止个别样本 gate 极端
    """
    base = cfg["loss_weights"]
    w    = dict(base)

    # ── balance：全程有效，前期高位，后期稳定在 base ────────────────
    if epoch < 300:
        w["balance"] = 0.5
    elif epoch < 700:
        progress     = (epoch - 300) / 400
        w["balance"] = 0.5 * (1 - progress) + base["balance"] * progress
    else:
        w["balance"] = base["balance"]   # 不再衰减，保持底线

    # ── participation：300 epoch 后逐步引入，700 后满权重 ───────────
    if epoch < 300:
        w["participation"] = 0.0
    elif epoch < 700:
        w["participation"] = base.get("participation", 0.2) * (epoch - 300) / 400
    else:
        w["participation"] = base.get("participation", 0.2)

    # ── entropy：1000 前保持正/中性，之后才翻负 ─────────────────────
    if epoch < 700:
        w["entropy"] = 0.2     # 鼓励探索
    elif epoch < 1000:
        w["entropy"] = 0.0     # 中性过渡
    else:
        w["entropy"] = -base["entropy"]   # 确定性收敛

    # ── economy：1000 后才开启，避免干扰 gate 分化 ──────────────────
    w["economy"] = 0.0 if epoch < 1000 else base["economy"]

    # ── anchor：移除，方向错误 ───────────────────────────────────────
    w["anchor"] = 0.0

    return w


# ── Master assembler ──────────────────────────────────────────────────────

def compute_total_loss(pred, gate_a, f_src, f_bg,
                       X_tr, y_tr, mean, std,
                       mue_weights, epoch: int, cfg: dict):
    """
    Returns
    -------
    total_loss : torch.Tensor
    loss_dict  : dict[str, float]
    """
    prices = cfg["prices"]
    w      = get_epoch_weights(epoch, cfg)

    l_fit           = loss_fit(pred, y_tr)
    l_physics       = loss_physics(pred, X_tr, mue_weights)
    l_ortho         = loss_ortho(f_src, f_bg)
    l_balance       = loss_balance(gate_a)
    l_participation = loss_participation(
        gate_a,
        low  = cfg.get("gate_low",  0.2),
        high = cfg.get("gate_high", 0.8),
    )
    l_entropy = loss_entropy(gate_a)
    l_economy = loss_economy(
        gate_a, X_tr, pred, mean, std,
        prices["N"], prices["P"], prices["K"]
    )

    total = (
          w["fit"]           * l_fit
        + w["physics"]       * l_physics
        + w["ortho"]         * l_ortho
        + w["balance"]       * l_balance
        + w["participation"] * l_participation
        + w["entropy"]       * l_entropy
        + w["economy"]       * l_economy
    )

    return total, {
        "fit":           l_fit.item(),
        "physics":       l_physics.item(),
        "ortho":         l_ortho.item(),
        "balance":       l_balance.item(),
        "participation": l_participation.item(),
        "entropy":       l_entropy.item(),
        "economy":       l_economy.item(),
    }