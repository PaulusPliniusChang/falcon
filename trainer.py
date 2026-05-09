import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
from model import LambdaMLP, get_default_lambda_funcs

class LambdaNetTrainer:
    def __init__(self, 
                 input_dim: int,
                 hidden_dims: list[int],
                 output_dim: int,
                 min_neurons: list[int],
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.lambda_funcs = get_default_lambda_funcs()
        self.model = LambdaMLP(input_dim, hidden_dims, output_dim, self.lambda_funcs).to(device)
        self.device = device
        self.min_neurons = min_neurons
        
    def train_epoch(self, train_loader: DataLoader, optimizer, criterion):
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for data, target in train_loader:
            # 将数据移动到指定设备
            data = data.to(self.device)
            target = target.to(self.device)
            
            # 展平输入数据
            batch_size = data.size(0)
            data = data.view(batch_size, -1)
            
            optimizer.zero_grad()
            output = self.model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
            
        return total_loss / len(train_loader), correct / total

    def evaluate(self, test_loader: DataLoader):
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                # 将数据移动到指定设备
                data = data.to(self.device)
                target = target.to(self.device)
                
                # 展平输入数据
                batch_size = data.size(0)
                data = data.view(batch_size, -1)
                
                output = self.model(data)
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
                
        return correct / total

    def prune_model(self, threshold: float):
        masks = self.model.get_pruning_mask(threshold)
        layer_idx = 0
        
        for i, layer in enumerate(self.model.layers):
            if isinstance(layer, nn.Linear):
                mask = masks[layer_idx]
                # 获取当前层的输入和输出维度
                out_features, in_features = layer.weight.shape
                
                # 调整mask的维度以匹配权重矩阵
                mask = mask[:out_features, :in_features]
                
                # 确保每层至少保留最小数量的神经元
                active_neurons = mask.sum(dim=1)
                if (active_neurons > 0).sum() < self.min_neurons[layer_idx]:
                    weights_sum = layer.weight.data.abs().sum(dim=1)
                    _, indices = weights_sum.topk(self.min_neurons[layer_idx])
                    mask[indices] = True
                
                layer.weight.data *= mask
                if layer.bias is not None:
                    layer.bias.data *= (mask.sum(dim=1) > 0).float()
                    
                layer_idx += 1

    def update_feature_importance(self):
        # 计算每个lambda函数对应的特征的重要性
        importance = torch.zeros(len(self.lambda_funcs)).to(self.device)
        first_layer = self.model.layers[0]
        input_per_func = first_layer.weight.size(1) // len(self.lambda_funcs)
        
        for i in range(len(self.lambda_funcs)):
            start_idx = i * input_per_func
            end_idx = (i + 1) * input_per_func
            importance[i] = first_layer.weight[:, start_idx:end_idx].abs().mean()
            
        self.model.feature_importance = importance

    def remove_unimportant_features(self, importance_threshold: float):
        importance = self.model.feature_importance
        mask = importance > importance_threshold
        
        if mask.sum() < 2:  # 确保至少保留两个特征
            _, indices = importance.topk(2)
            mask = torch.zeros_like(mask, dtype=torch.bool)
            mask[indices] = True
            
        self.lambda_funcs = [func for func, keep in zip(self.lambda_funcs, mask) if keep]
        self.model.lambda_funcs = self.lambda_funcs

    def structured_pruning(self, pruning_ratio: float):
        """结构化剪枝"""
        linear_layer_count = 0  # 初始化计数器
        
        # 计算线性层数量并扩展 min_neurons 列表
        n_linear_layers = sum(1 for layer in self.model.layers if isinstance(layer, nn.Linear))
        while len(self.min_neurons) < n_linear_layers:
            self.min_neurons.append(self.min_neurons[-1])
        
        for layer in self.model.layers:
            if isinstance(layer, nn.Linear):
                # 计算每个神经元的L1范数
                importance = layer.weight.data.abs().mean(dim=1)
                
                # 确定需要保留的神经元数量
                n_neurons = layer.weight.size(0)
                n_keep = max(
                    min(
                        int(n_neurons * (1 - pruning_ratio)),
                        n_neurons
                    ),
                    self.min_neurons[linear_layer_count]
                )
                
                # 确保 n_keep 不超过实际神经元数量
                n_keep = min(n_keep, importance.size(0))
                
                # 选择重要性最高的神经元
                _, indices = importance.topk(n_keep)
                mask = torch.zeros_like(importance, dtype=torch.bool)
                mask[indices] = True
                
                # 应用剪枝
                layer.weight.data[~mask] = 0
                if layer.bias is not None:
                    layer.bias.data[~mask] = 0
                
                linear_layer_count += 1  # 更新计数器

    def print_model_structure(self):
        """打印模型结构和参数统计"""
        print("\n层级结构:")
        total_params = 0
        for i, layer in enumerate(self.model.layers):
            if isinstance(layer, nn.Linear):
                weights = layer.weight.data
                active_neurons = (weights.abs().sum(dim=1) > 0).sum().item()
                total_neurons = weights.size(0)
                params = (weights != 0).sum().item()
                
                print(f"Linear Layer {i}:")
                print(f"  形状: {weights.shape}")
                print(f"  活跃神经元: {active_neurons}/{total_neurons}")
                print(f"  非零参数数量: {params}")
                total_params += params
                
        print(f"\n总非零参数数量: {total_params}")
        print(f"Lambda函数数量: {len(self.lambda_funcs)}")