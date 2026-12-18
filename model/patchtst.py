import math
import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    def __init__(self, patch_len, stride, d_model):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.proj = nn.Linear(patch_len, d_model)

    def forward(self, x):
        # x: [B, L, C]
        b, l, c = x.shape
        x = x.permute(0, 2, 1)  # [B, C, L]
        patches = x.unfold(dimension=2, size=self.patch_len, step=self.stride)
        # [B, C, P, patch_len]
        p = patches.shape[2]
        patches = self.proj(patches)  # [B, C, P, d_model]
        tokens = patches.reshape(b, c * p, -1)  # [B, C*P, d_model]
        return tokens, p, c


class PatchTST(nn.Module):
    def __init__(
        self,
        in_len=24,
        out_len=24,
        channels=1,
        patch_len=4,
        stride=4,
        d_model=128,
        n_heads=4,
        e_layers=3,
        dropout=0.1,
    ):
        super().__init__()
        self.in_len = in_len
        self.out_len = out_len
        self.channels = channels
        self.patch_embed = PatchEmbedding(patch_len, stride, d_model)
        self.pos_embed = None

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=e_layers)
        self.head = nn.Linear(d_model, out_len * channels)

    def _get_pos_embed(self, tokens, device):
        if self.pos_embed is None or self.pos_embed.shape[1] != tokens:
            pos = torch.arange(tokens, device=device).unsqueeze(0)
            pos_emb = torch.zeros(tokens, 1, device=device)
            div = torch.exp(torch.arange(0, 1, device=device) * (-math.log(10000.0)))
            pos_emb[:, 0] = torch.sin(pos * div).squeeze(0)
            self.pos_embed = pos_emb.unsqueeze(0)
        return self.pos_embed

    def forward(self, x):
        tokens, _, _ = self.patch_embed(x)
        pos = self._get_pos_embed(tokens.shape[1], tokens.device)
        tokens = tokens + pos
        enc = self.encoder(tokens)
        pooled = enc.mean(dim=1)
        out = self.head(pooled)
        out = out.view(out.shape[0], self.out_len, self.channels)
        return out
