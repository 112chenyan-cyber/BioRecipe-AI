"""
src/experts/residual_block.py
------------------------------
A single residual block used inside the complex expert branch.
"""

import torch.nn as nn


class ResidualBlock(nn.Module):
    """Linear → BN → ReLU → Linear → BN  +  skip connection."""

    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.net(x))
