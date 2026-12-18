import torch
from torch.utils.data import Dataset
import pickle
import  os


class GenomeDataset(Dataset):
    def __init__(self, X, Y, L):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)
        self.L = torch.tensor(L, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx], self.L[idx]


if __name__ == '__main__':
    file_path = './dataset/Fox_education_load_nor_24h_with_k5.pkl'
    with open(file_path, 'rb') as file:
        data = pickle.load(file)
    # 实例化总数据集
    full_dataset = GenomeDataset(data['X'], data['Y'], data['labels'])

    # 使用 random_split 切分
    pre_train_size = int(0.6 * len(full_dataset))
    fine_tune_size = int(0.2 * len(full_dataset))
    test_size = len(full_dataset) - pre_train_size - fine_tune_size
    print(f"train size: {pre_train_size}")
    print(f"val size: {fine_tune_size}")
    print(f"test size: {test_size}")

    train_set, val_set, test_set = torch.utils.data.random_split(
        full_dataset, [pre_train_size, fine_tune_size, test_size]
    )

    # 定义保存路径
    save_path = os.path.join('./dataset', 'Fox_education_load_nor_24h_with_k5_split.pt')

    # 封装并保存
    torch.save({
        'train_set': train_set,
        'val_set': val_set,
        'test_set': test_set,
        'kmeans_centers': data['cluster_centers']
    }, save_path)

    print(f"Datasets saved to {save_path}")