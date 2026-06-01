import os
import numpy as np
import torch
import matplotlib.pyplot as plt

def plot_4d_predictive_space(model, scaler, df_raw, save_dir="outputs/figures/"):
    """在 3D 坐标轴中展示全网格预测效率，并叠加真实历史实验样本点"""
    os.makedirs(save_dir, exist_ok=True)
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 1. 绘制模拟的 4D 预测背景空间
    n = np.random.uniform(0, 20, 1500)
    p = np.random.uniform(0, 20, 1500)
    k = np.random.uniform(0, 20, 1500)
    pts = np.stack([n, p, k], axis=1)
    
    pts_scaled = scaler.transform(pts)
    device = next(model.parameters()).device
    pts_tensor = torch.tensor(pts_scaled, dtype=torch.float32).to(device)
    
    model.eval()
    with torch.no_grad():
        pred, _, _ = model(pts_tensor)
        c = pred.cpu().numpy().flatten()
        
    sc = ax.scatter(n, p, k, c=c, cmap='jet', alpha=0.3, s=15, label='AI Predicted Space')
    
    # 2. 🌟 核心补齐：把真实的 Excel 实验历史数据点打上去（用黑色圆圈区分）
    ax.scatter(
        df_raw['N'], df_raw['P'], df_raw['K'], 
        c=df_raw['Efficiency'], cmap='jet', 
        edgecolors='black', linewidths=1.2, s=55, marker='o', label='Actual Ground Truth'
    )
    
    fig.colorbar(sc, ax=ax, pad=0.1, label='Metabolic Efficiency')
    ax.set_xlabel('Nitrogen (N)')
    ax.set_ylabel('Phosphorus (P)')
    ax.set_zlabel('Potassium (K)')
    ax.set_title('4D NPK Predictive Space vs Real Observations')
    ax.legend(loc='upper left')
    
    plt.savefig(os.path.join(save_dir, "2_npk_3d_space.png"), dpi=300)
    plt.close()