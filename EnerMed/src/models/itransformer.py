import torch
import torch.nn as nn


class iTransformer(nn.Module):
    def __init__(self, in_len=24, out_len=24, channels=1, d_model=128, n_heads=4, e_layers=3, dropout=0.1):
        super().__init__()
        self.in_len = in_len
        self.out_len = out_len
        self.channels = channels
        self.value_embed = nn.Linear(in_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=e_layers)
        self.proj = nn.Linear(d_model, out_len)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        tokens = self.value_embed(x)
        enc = self.encoder(tokens)
        out = self.proj(enc)
        return out.permute(0, 2, 1)
