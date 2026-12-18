import torch
from torch.utils.data import DataLoader
import os
from model.lstm import LSTM
from pretrain import Args
from split import GenomeDataset


def run_finetuning(args):
    # 1. 初始化模型
    model = LSTM(args).to(args.device)

    # 2. 加载预训练权重
    pretrained_path = './checkpoint/lstm_pretrained_model.pth'
    if os.path.exists(pretrained_path):
        print(f"Loading pretrained weights from {pretrained_path}...")
        pretrained_dict = torch.load(pretrained_path)
        # 注意：如果保存时包装了字典，要取其中的 'model_state_dict'
        model.load_state_dict(pretrained_dict['model_state_dict'])

    # 3. 设置微调参数
    # 微调学习率通常是预训练的 1/10
    finetune_lr = args.model_learning_rate * 0.1
    optimizer = torch.optim.Adam(model.parameters(), lr=finetune_lr)
    criterion = torch.nn.L1Loss()

    # 4. 微调循环
    epochs = 20  # 微调通常不需要太多 epoch
    model.train()
    print("Starting Fine-tuning...")

    for epoch in range(epochs):
        total_loss = 0
        for x, y, _ in train_loader:  # 依然兼容三元组数据
            x, y = x.to(args.device), y.to(args.device)

            pred = model(x)
            loss = criterion(pred, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Fine-tune Epoch [{epoch + 1}/{epochs}], Loss: {total_loss / len(train_loader):.4f}")

    # 5. 保存微调后的模型
    finetune_save_path = './checkpoint/lstm_finetuned_model.pth'
    torch.save({
        'model_state_dict': model.state_dict(),
        'args': args,
        'type': 'finetuned'
    }, finetune_save_path)
    print(f"Fine-tuned model saved to {finetune_save_path}")

if __name__ == '__main__':
    # 1. 加载数据集
    dataset_path = './dataset/Fox_education_load_nor_24h_with_k5_split.pt'
    checkpoint_data = torch.load(dataset_path)

    # 这里的 val_set 是最初 6:2:2 切分时留下的 20%
    finetune_set = checkpoint_data['val_set']

    # 2. 准备 Loader
    # 微调通常使用较小的学习率和较小的 Batch Size，以便平滑调整
    train_loader = DataLoader(finetune_set, batch_size=16, shuffle=True)
    args = Args()
    run_finetuning(args)