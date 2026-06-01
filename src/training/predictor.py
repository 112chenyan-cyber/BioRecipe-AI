import torch
import numpy as np

def predict_robust_bootstrap(model, X_tensor, num_samples=50):
    """
    蒙特卡洛(MC) Dropout 鲁棒预测
    """
    model.train()  # 强行开启 Dropout 以引入随机性
    predictions = []
    
    with torch.no_grad():
        for _ in range(num_samples):
            pred, _, _ = model(X_tensor)
            predictions.append(pred.cpu().numpy())
            
    predictions = np.array(predictions)
    mean_pred = np.mean(predictions, axis=0)
    std_pred = np.std(predictions, axis=0)
    
    return mean_pred, std_pred