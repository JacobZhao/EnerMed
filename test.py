import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from math import pi
from model.lstm import LSTM
from pretrain import Args
from split import GenomeDataset


def data_wrapper(loader):
    """
    包装器：将 (X, Y, L) 转换为 (X, Y)
    以此兼容原始模型的 inference 方法
    """
    for x, y, l in loader:
        yield x, y

def evaluate_by_clusters(model, test_set, device, n_clusters=5):
    model.eval()
    cluster_rmses = []

    # 1. 提取测试集所有的索引和对应的聚类标签
    test_indices = test_set.indices
    # 注意：这里的 .dataset 访问的是最初的 GenomeDataset 实例
    test_labels = test_set.dataset.L[test_indices].cpu().numpy()

    print("--- 各类别测试表现 ---")
    for i in range(n_clusters):
        # 2. 找出属于当前 cluster 的样本索引
        idx_in_test_set = np.where(test_labels == i)[0]
        cluster_subset = Subset(test_set, idx_in_test_set)

        if len(cluster_subset) == 0:
            cluster_rmses.append(0)
            continue

        loader = DataLoader(cluster_subset, batch_size=32, shuffle=False)
        compat_loader = data_wrapper(loader)

        # 3. 使用模型内置的 inference 或手动计算 RMSE
        # 这里假设直接调用你定义的 inference，它返回 (preds, labels, cv_rmse)
        _, _, cv_rmse = model.inference(compat_loader, device)

        cluster_rmses.append(cv_rmse)
        print(f"Cluster {i} (样本数: {len(cluster_subset)}): CV_RMSE = {cv_rmse:.4f}")

    return cluster_rmses


# 2. 绘制五角星能力图 (雷达图)
def plot_radar_chart(rmses):
    categories = [f'Cluster {i}' for i in range(len(rmses))]
    N = len(categories)

    # 为了让雷达图封闭，我们需要首尾相连
    values = rmses + rmses[:1]
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

    # 画线
    ax.plot(angles, values, color='teal', linewidth=2, linestyle='solid')
    # 填充颜色
    ax.fill(angles, values, color='teal', alpha=0.25)

    # 设置刻度标签
    ax.set_theta_offset(pi / 2)
    ax.set_theta_direction(-1)
    plt.xticks(angles[:-1], categories)

    # 注意：RMSE 越小能力越强，所以你可能需要反转坐标轴或者在标题注明
    plt.title("Fine-tuned LSTM Performance (CV_RMSE) per Cluster", size=15, y=1.1)
    plt.show()


if __name__ == '__main__':
    checkpoint = torch.load('./checkpoint/lstm_finetuned_model.pth')
    args = Args()
    model = LSTM(args).to(args.device)
    model.load_state_dict(checkpoint['model_state_dict'])

    dataset = torch.load('./dataset/Fox_education_load_nor_24h_with_k5_split.pt')
    test_set = dataset['test_set']
    rmses = evaluate_by_clusters(model, test_set, args.device)
    plot_radar_chart(rmses)
