import torch
from torch.utils.data import DataLoader
from torch.utils.data import Subset
from sklearn.model_selection import train_test_split
from model.lstm import LSTM
import numpy as np
from split import GenomeDataset


# 1. 模拟参数配置 (请根据你的实际情况修改)
class Args:
    model_input_dim = 24
    model_hidden_dim = 64
    model_num_layers = 2
    model_output_dim = 24
    model_learning_rate = 0.001
    model_training_epochs = 50
    batch_size = 32
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# 4. 开始预训练
# 注意：由于你的 GenomeDataset 返回 (X, Y, L)，
# 而模型 update 函数里写的是 for step, (data_x, data_y) in enumerate(train_loader):
# 这会导致 ValueError。我们需要对 DataLoader 进行一层简单的封装或者修改 update 函数。

def train_model(model, train_loader, val_loader, args):
    print(f"Starting Pre-training on {args.device}...")

    # 这里我们手动重写一个简单的训练循环，因为原 update 函数不支持三元组返回
    model.train()
    criterion = torch.nn.L1Loss().to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), args.model_learning_rate)

    for epoch in range(args.model_training_epochs):
        epoch_loss = 0
        for step, (data_x, data_y, _) in enumerate(train_loader):  # 这里的 data_l 是聚类标签
            data_x, data_y = data_x.to(args.device), data_y.to(args.device)

            # 前向传播
            pred = model(data_x)
            loss = criterion(pred, data_y)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        # 每个 Epoch 验证一次
        val_loss = model.validate(val_loader, args.device)  # 注意：这里也需要适配三元组
        model.train()
        print(
            f"Epoch [{epoch + 1}/{args.model_training_epochs}], Train Loss: {epoch_loss / len(train_loader):.4f}, Val Loss: {val_loss / len(val_loader):.4f}")


# 5. 为了配合原有的 validate 方法，我们临时定义一个适配器
def validate_adapter(model, val_loader, device):
    model.eval()
    criterion = torch.nn.L1Loss().to(device)
    val_loss = 0.
    with torch.no_grad():
        for val_x, val_y, _ in val_loader:  # 忽略 label
            val_x, val_y = val_x.to(device), val_y.to(device)
            pred = model(val_x)
            loss = criterion(pred, val_y)
            val_loss += loss.item()
    return val_loss


if __name__ == "__main__":
    load_path = './dataset/Fox_education_load_nor_24h_with_k5_split.pt'
    print(f"Loading dataset from {load_path}...")
    checkpoint = torch.load(load_path)

    # 拿到那个 60% 的原始训练集
    original_train_set = checkpoint['train_set']
    # 拿到对应的标签（用于分层抽样）
    original_train_labels = original_train_set.dataset.L[original_train_set.indices].numpy()

    # 2. 对这 60% 的数据进行二次切分 (比如 80% 预训练, 20% 预训练验证)
    # 注意：这里的 0.2 是指 60% 里的 20%，即总数据集的 12%
    train_indices, val_indices = train_test_split(
        np.arange(len(original_train_set)),
        test_size=0.2,
        stratify=original_train_labels,
        random_state=42
    )

    # 3. 构造真正的预训练子集
    # 我们通过 original_train_set.indices[train_indices] 映射回最原始的 Dataset 索引
    pretrain_train_subset = Subset(
        original_train_set.dataset,
        [original_train_set.indices[i] for i in train_indices]
    )
    pretrain_val_subset = Subset(
        original_train_set.dataset,
        [original_train_set.indices[i] for i in val_indices]
    )

    print(f"预训练集大小: {len(pretrain_train_subset)}")
    print(f"预训练验证集大小: {len(pretrain_val_subset)}")

    args = Args()

    # 2. 准备 DataLoader
    # 注意：train_set 是之前创建的 Subset 对象
    train_loader = DataLoader(pretrain_train_subset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(pretrain_val_subset, batch_size=args.batch_size, shuffle=False)

    # 3. 初始化模型并移至设备
    model = LSTM(args).to(args.device)

    # 替换模型原有的 validate 以适应新的数据结构
    model.validate = lambda loader, dev: validate_adapter(model, loader, dev)

    # 执行训练
    train_model(model, train_loader, val_loader, args)

    # 6. 保存预训练模型
    save_path = './checkpoint/lstm_pretrained_model.pth'
    torch.save({
        'model_state_dict': model.state_dict(),
        'args': args,
    }, save_path)

    print(f"Model saved to {save_path}")
