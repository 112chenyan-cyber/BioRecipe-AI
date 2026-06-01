import os
import matplotlib.pyplot as plt

def plot_results(history, save_dir="outputs/figures/"):
    """生成 MoE 网络的训练诊断图（总损失、主任务损失、门控正交损失）"""
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    axes[0].plot(history['total_loss'], color='#8e44ad', lw=2)
    axes[0].set_title('Total Compound Loss')
    axes[0].grid(True, linestyle='--')
    
    axes[1].plot(history['base_loss'], color='#2980b9', lw=2)
    axes[1].set_title('Base Predictor MSE')
    axes[1].grid(True, linestyle='--')
    
    axes[2].plot(history['gate_loss'], color='#d35400', lw=2)
    axes[2].set_title('Gating Variance Penalty')
    axes[2].grid(True, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "1_expert_diagnostic.png"), dpi=300)
    plt.close()