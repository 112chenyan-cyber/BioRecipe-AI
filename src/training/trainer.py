import torch
import torch.optim as optim
from tqdm import tqdm
from src.losses.total_loss import CompoundLossEvaluator

def train_optimized(model, X_train, y_train, epochs, lr, device):
    """
    系统的主训练引擎
    """
    model.to(device)
    model.train()
    
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_evaluator = CompoundLossEvaluator(alpha=0.1, beta=0.01).to(device)
    
    history = {'total_loss': [], 'base_loss': [], 'gate_loss': []}
    
    print("🚀 开始多任务对齐训练...")
    for epoch in tqdm(range(epochs)):
        optimizer.zero_grad()
        
        # 允许计算梯度用于 PINN 物理约束
        X_train.requires_grad_(True)
        
        pred, gate_weights, expert_outputs = model(X_train)
        
        # 计算多任务联合损失
        total_loss, base_loss, gate_loss = loss_evaluator(pred, y_train, gate_weights, X_train)
        
        total_loss.backward()
        # 梯度裁剪，防止爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        history['total_loss'].append(total_loss.item())
        history['base_loss'].append(base_loss.item())
        history['gate_loss'].append(gate_loss.item())
        
    print("✅ 训练完成！")
    return history