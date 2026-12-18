import torch
import torch.nn as nn
import torch.nn.functional as F


class MovingAverage(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = (kernel_size - 1) // 2

    def forward(self, x):
        # x: [B, C, L]
        x = F.pad(x, (self.padding, self.padding), mode="replicate")
        return F.avg_pool1d(x, kernel_size=self.kernel_size, stride=1)


class SeriesDecomp(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = MovingAverage(kernel_size)

    def forward(self, x):
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend


class DLinear(nn.Module):
    def __init__(self, in_len=24, out_len=24, channels=1, kernel_size=7, individual=True):
        super().__init__()
        self.in_len = in_len
        self.out_len = out_len
        self.channels = channels
        self.decomp = SeriesDecomp(kernel_size)
        self.individual = individual

        if individual:
            self.linear_seasonal = nn.ModuleList([nn.Linear(in_len, out_len) for _ in range(channels)])
            self.linear_trend = nn.ModuleList([nn.Linear(in_len, out_len) for _ in range(channels)])
        else:
            self.linear_seasonal = nn.Linear(in_len, out_len)
            self.linear_trend = nn.Linear(in_len, out_len)

    def forward(self, x):
        # x: [B, L, C]
        x = x.permute(0, 2, 1)  # [B, C, L]
        seasonal, trend = self.decomp(x)

        if self.individual:
            out = []
            for i in range(self.channels):
                s = self.linear_seasonal[i](seasonal[:, i, :])
                t = self.linear_trend[i](trend[:, i, :])
                out.append((s + t).unsqueeze(1))
            out = torch.cat(out, dim=1)  # [B, C, out_len]
        else:
            out = self.linear_seasonal(seasonal) + self.linear_trend(trend)

        return out.permute(0, 2, 1)  # [B, out_len, C]
