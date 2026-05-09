import torch
import torch.nn as nn
import numpy as np
from typing import List, Callable

class LambdaMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int, lambda_funcs: List[Callable]):
        super(LambdaMLP, self).__init__()
        self.lambda_funcs = lambda_funcs
        
        # 计算lambda变换后的输入维度
        self.transformed_dim = input_dim * len(lambda_funcs)
        
        # 构建MLP层
        layers = []
        prev_dim = self.transformed_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
            
        layers.append(nn.Linear(prev_dim, output_dim))
        self.layers = nn.Sequential(*layers)
        
        # 存储特征重要性
        self.feature_importance = torch.ones(len(lambda_funcs))
        
    def forward(self, x):
        # 将输入展平
        batch_size = x.size(0)
        x = x.view(batch_size, -1)
        
        # 应用lambda变换
        transformed = []
        for func in self.lambda_funcs:
            transformed.append(func(x))
        x = torch.cat(transformed, dim=1)
        return self.layers(x)
    
    def get_pruning_mask(self, threshold: float):
        masks = []
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                weights = layer.weight.data.abs()
                mask = weights > threshold
                masks.append(mask)
        return masks

# 定义常用的Lambda函数
def get_default_lambda_funcs():
    return [
        lambda x: x,  # 原始特征
        lambda x: torch.pow(x, 2),  # 二次项
        lambda x: torch.pow(x, 3),  # 三次项
        lambda x: torch.sin(x),  # 正弦变换
        lambda x: torch.cos(x),  # 余弦变换
        lambda x: torch.exp(torch.clamp(x, -4, 4)),  # 限制范围的指数变换
        lambda x: torch.log(torch.clamp(x + 1, min=1e-6))  # 对数变换
    ]