import os
import numpy as np
import torch
import matplotlib.pyplot as plt

def export_expert_opinions(model, scaler, best_recipe, save_dir="outputs/figures/"):
    """动态改变 N 浓度，强行追踪在最优 P、K 条件下各专家网络的路由权重"""
    os.makedirs(save_dir, exist_ok=True)
    
    n_axis = np.linspace(0, 20, 100)
    # 🌟 核心修复：使用最优路径的 P 和 K 代替死板的 10.0
    p_fixed = np.full_like(n_axis, best_recipe['P'])
    k_fixed = np.full_like(n_axis, best_recipe['K'])
    pts = np.stack([n_axis, p_fixed, k_fixed], axis=1)
    
    pts_scaled = scaler.transform(pts)
    device = next(model.parameters()).device
    pts_tensor = torch.tensor(pts_scaled, dtype=torch.float32).to(device)
    
    model.eval()
    with torch.no_grad():
        _, gate_weights, _ = model(pts_tensor)
        weights = gate_weights.cpu().numpy()
        
    plt.figure(figsize=(10, 6))
    colors = ['#1abc9c', '#e67e22', '#3498db']
    for i in range(weights.shape[1]):
        plt.plot(n_axis, weights[:, i], label=f'Expert Neural Agent {i+1}', color=colors[i % 3], lw=2.5)
        
    plt.xlabel('Nitrogen (N) Gradient Concentration')
    plt.ylabel('Gating Router Allocation Weight')
    plt.title(f'Dynamic Routing Matrix Tracking (at Optimal P={best_recipe["P"]:.2f}, K={best_recipe["K"]:.2f})')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    
    plt.savefig(os.path.join(save_dir, "4_expert_opinions.png"), dpi=300)
    plt.close()