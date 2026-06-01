"""
src/experts/fusion_head.py
--------------------------
NPKDecoupledModel: two asymmetric expert branches fused by a
temperature-scaled sigmoid gate.
"""

import torch
import torch.nn as nn

from src.experts.residual_block import ResidualBlock


class NPKDecoupledModel(nn.Module):
    """
    Mixture-of-experts model for NPK efficiency prediction.

    Parameters
    ----------
    input_dim : int   Number of input features (default 3: N, P, K)
    h_dim     : int   Hidden dimension for the complex expert
    temp      : float Gating temperature (higher → softer decisions)
    """

    def __init__(self, input_dim: int = 3, h_dim: int = 64, temp: float = 1.0):
        super().__init__()
        self.temp = temp

        # --- Gate network ---
        self.gate_network = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.LeakyReLU(),
            nn.Linear(32, 1),
        )

        # --- Expert A: shallow, smooth growth logic ---
        self.src_expert = nn.Sequential(
            nn.Linear(input_dim, h_dim // 2),
            nn.SiLU(),
            nn.Linear(h_dim // 2, h_dim // 2),
        )

        # --- Expert B: deep, complex interaction logic ---
        self.bg_expert = nn.Sequential(
            nn.Linear(input_dim, h_dim),
            nn.SiLU(),
            ResidualBlock(h_dim),
            nn.Linear(h_dim, h_dim // 2),
        )

        # --- Shared prediction head ---
        self.head = nn.Linear(h_dim // 2, 1)

    def forward(self, x):
        f_src = self.src_expert(x)
        f_bg  = self.bg_expert(x)

        gate_logits = self.gate_network(x) / self.temp
        gate_a      = torch.sigmoid(gate_logits)

        final_feat = gate_a * f_src + (1 - gate_a) * f_bg
        out = self.head(final_feat)

        return out, gate_a, f_src, f_bg
