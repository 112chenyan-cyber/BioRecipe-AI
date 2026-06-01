"""
src/gating/temperature_gate.py
-------------------------------
Utilities for inspecting and diagnosing the learned gate values.
Gate stats are written to both stdout and the project logger.
"""

import torch
from src.utils.logger import get_logger


def get_gate_stats(model, X_tensor: torch.Tensor) -> dict:
    """
    Run the model on X_tensor and return summary statistics of gate_a.

    Returns a dict with keys: mean, std, min, max.
    """
    model.eval()
    with torch.no_grad():
        _, gate_a, _, _ = model(X_tensor)

    gate_np = gate_a.cpu().numpy().flatten()
    return {
        "mean": float(gate_np.mean()),
        "std":  float(gate_np.std()),
        "min":  float(gate_np.min()),
        "max":  float(gate_np.max()),
    }


def print_gate_report(model, X_tensor: torch.Tensor):
    """Print a human-readable gate diagnostic to stdout and to the log file."""
    stats = get_gate_stats(model, X_tensor)
    log   = get_logger()

    lines = [
        "📊 Gate Diagnostic Report",
        f"   Mean : {stats['mean']:.4f}",
        f"   Std  : {stats['std']:.4f}",
        f"   Min  : {stats['min']:.4f}",
        f"   Max  : {stats['max']:.4f}",
    ]
    for line in lines:
        print(line)

    # Write a single compact line to the log file
    log.info(
        f"Gate stats | mean={stats['mean']:.4f}  std={stats['std']:.4f}  "
        f"min={stats['min']:.4f}  max={stats['max']:.4f}"
    )