import torch
import torch.nn as nn

from utils import *


class LSTM(nn.Module):
    def __init__(self, args):
        super(LSTM, self).__init__()
        self.model_name = 'lstm'
        self.lstm = nn.LSTM(args.model_input_dim, args.model_hidden_dim, args.model_num_layers, batch_first=True)
        self.out = nn.Linear(args.model_hidden_dim, args.model_output_dim)

    def forward(self, x):
        r_out, (h_n, h_c) = self.lstm(x, None)
        out = torch.squeeze(self.out(r_out))
        return out

    def inference(self, inference_loader, device):
        preds = []
        labels = []
        for data_x, data_y in inference_loader:
            data_x = data_x.to(device)
            data_x = data_x.to(torch.float32)

            pred = self.forward(data_x)
            preds.append(pred.cpu().detach().flatten().numpy())
            labels.append(data_y.detach().flatten().numpy())

        preds, labels = np.concatenate(preds), np.concatenate(labels)
        cv_rmse = cal_cv_rmse(preds, labels)
        return preds, labels, cv_rmse

    def update(self, train_loader, device, args):
        self.train()
        criterion = torch.nn.L1Loss().to(device)
        optimizer = torch.optim.Adam(self.parameters(), args.model_learning_rate)

        # start training
        for epoch in range(args.model_training_epochs):
            self.train()
            for step, (data_x, data_y) in enumerate(train_loader):
                data_x, data_y = data_x.to(device), data_y.to(device)
                data_x, data_y = data_x.to(torch.float32), data_y.to(torch.float32)

                pred = self.forward(data_x)
                loss = criterion(pred, data_y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    def validate(self, val_dataloader, device):
        self.eval()
        criterion = torch.nn.L1Loss().to(device)
        val_loss = 0.
        with torch.no_grad():
            for step, (val_x, val_y) in enumerate(val_dataloader):
                val_x, val_y = val_x.to(device), val_y.to(device)
                val_x, val_y = val_x.to(torch.float32), val_y.to(torch.float32)

                pred = self.forward(val_x)
                loss = criterion(pred, val_y)
                val_loss += loss.item()
        return val_loss
