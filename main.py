from trainer import LambdaNetTrainer
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def main():
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    if device.type == 'cuda':
        print(f'Using GPU: {torch.cuda.get_device_name(0)}')
        print(f'Memory Usage:')
        print(f'Allocated: {torch.cuda.memory_allocated(0)/1024**2:.2f}MB')
        print(f'Cached: {torch.cuda.memory_reserved(0)/1024**2:.2f}MB')
    
    # 数据加载
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=64, 
        shuffle=True, 
        pin_memory=True,
        num_workers=4 if device.type == 'cuda' else 0
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=1000, 
        pin_memory=True,
        num_workers=4 if device.type == 'cuda' else 0
    )
    
    # 初始化训练器
    trainer = LambdaNetTrainer(
        input_dim=28*28,
        hidden_dims=[128, 64, 32],
        output_dim=10,
        min_neurons=[48, 24, 12],
        device=device
    )
    
    # 确保模型在正确的设备上
    trainer.model = trainer.model.to(device)
    
    # 训练参数
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(trainer.model.parameters(), lr=0.001)
    
    # 训练循环
    best_acc = 0
    patience = 3
    no_improve = 0
    pruning_schedule = {
        4: 0.1,  # epoch: pruning_ratio
        20: 0.2,
        30: 0.3
    }
    
    print("开始训练...")
    print(f"初始模型结构:")
    trainer.print_model_structure()
    
    for epoch in range(50):
        print(f"\nEpoch {epoch}/{50}")
        print("-" * 60)
        
        # 训练一个epoch
        train_loss, train_acc = trainer.train_epoch(train_loader, optimizer, criterion)
        test_acc = trainer.evaluate(test_loader)
        
        print(f'训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.4f}, 测试准确率: {test_acc:.4f}')
        
        # 根据预设时间表进行剪枝
        if epoch in pruning_schedule:
            pruning_ratio = pruning_schedule[epoch]
            print(f"\n执行剪枝 (目标比例: {pruning_ratio*100}%)")
            print("剪枝前的模型结构:")
            trainer.print_model_structure()
            
            trainer.structured_pruning(pruning_ratio)
            
            print("\n剪枝后的模型结构:")
            trainer.print_model_structure()
            
            print("\n开始微调...")
            for ft_epoch in range(3):
                finetune_loss, finetune_acc = trainer.train_epoch(train_loader, optimizer, criterion)
                print(f'微调 Epoch {ft_epoch + 1}/3 - 损失: {finetune_loss:.4f}, 准确率: {finetune_acc:.4f}')
            
            new_test_acc = trainer.evaluate(test_loader)
            print(f'\n剪枝后测试准确率: {new_test_acc:.4f}')
            
            if new_test_acc > best_acc:
                best_acc = new_test_acc
                no_improve = 0
                print("性能提升！保存最佳模型")
            else:
                no_improve += 1
                print(f"性能未提升 ({no_improve}/{patience})")
            
            if no_improve >= patience:
                print('\n提前停止训练：连续多轮性能未提升')
                break
    
    print("\n训练完成！")
    print(f"最终测试准确率: {test_acc:.4f}")
    print(f"最佳测试准确率: {best_acc:.4f}")

if __name__ == '__main__':
    main()