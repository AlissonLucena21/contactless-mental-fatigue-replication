# -*- coding: utf-8 -*-
"""Arquiteturas DL do paper Mathematics 2025 (GRU, TCN, Transformer, Att-TCN)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class GRUModel(nn.Module):
    """3x GRU (64,32,8) + BN + Dropout(0.2) + Dense(1). Input (B,7,7)."""

    def __init__(self, n_feat: int = 7, dropout: float = 0.2):
        super().__init__()
        self.gru1 = nn.GRU(n_feat, 64, batch_first=True)
        self.bn1 = nn.BatchNorm1d(64)
        self.do1 = nn.Dropout(dropout)
        self.gru2 = nn.GRU(64, 32, batch_first=True)
        self.bn2 = nn.BatchNorm1d(32)
        self.do2 = nn.Dropout(dropout)
        self.gru3 = nn.GRU(32, 8, batch_first=True)
        self.bn3 = nn.BatchNorm1d(8)
        self.do3 = nn.Dropout(dropout)
        self.fc = nn.Linear(8, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) - BN/Dropout apos cada GRU (paper Fig. 6)
        y, _ = self.gru1(x)
        y = self._bn_do_seq(y, self.bn1, self.do1)
        y, _ = self.gru2(y)
        y = self._bn_do_seq(y, self.bn2, self.do2)
        y, _ = self.gru3(y)
        y = self.do3(self.bn3(y[:, -1, :]))
        return self.fc(y).squeeze(-1)

    @staticmethod
    def _bn_do_seq(y: torch.Tensor, bn: nn.BatchNorm1d, do: nn.Dropout) -> torch.Tensor:
        # y (B,T,C) -> BN on C
        b, t, c = y.shape
        y2 = bn(y.reshape(b * t, c)).reshape(b, t, c)
        return do(y2)


class TemporalBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.chomp = padding
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        y = self.conv(x)
        if self.chomp:
            y = y[:, :, : -self.chomp]
        y = self.drop(self.relu(y))
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(y + res)


class TCNModel(nn.Module):
    """4 camadas TCN, 64 canais, k=2, dilations [1,2,4,8], dropout 0.2."""

    def __init__(self, n_feat: int = 7, channels: int = 64, dropout: float = 0.2):
        super().__init__()
        dilations = [1, 2, 4, 8]
        layers = []
        in_ch = n_feat
        for d in dilations:
            layers.append(TemporalBlock(in_ch, channels, kernel_size=2, dilation=d, dropout=dropout))
            in_ch = channels
        self.network = nn.Sequential(*layers)
        self.fc = nn.Linear(channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x (B,T,F) -> (B,F,T)
        y = x.transpose(1, 2)
        y = self.network(y)
        y = y[:, :, -1]
        return self.fc(y).squeeze(-1)


class AttTCNModel(nn.Module):
    """TCN + MultiheadAttention (num_heads=2) apos cada bloco."""

    def __init__(self, n_feat: int = 7, channels: int = 64, dropout: float = 0.2, n_heads: int = 2):
        super().__init__()
        dilations = [1, 2, 4, 8]
        self.blocks = nn.ModuleList()
        self.atts = nn.ModuleList()
        in_ch = n_feat
        for d in dilations:
            self.blocks.append(TemporalBlock(in_ch, channels, 2, d, dropout))
            self.atts.append(nn.MultiheadAttention(channels, n_heads, dropout=dropout, batch_first=True))
            in_ch = channels
        self.fc = nn.Linear(channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.transpose(1, 2)  # (B,C,T)
        for block, att in zip(self.blocks, self.atts):
            y = block(y)
            yt = y.transpose(1, 2)  # (B,T,C)
            yt, _ = att(yt, yt, yt, need_weights=False)
            y = yt.transpose(1, 2)
        y = y[:, :, -1]
        return self.fc(y).squeeze(-1)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 64, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        else:
            pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerModel(nn.Module):
    """
    Paper: 12 camadas, num_heads=1, dropout 0.1.
    Com T=7 e F=7 usamos d_model=7 (projecao identidade) e encoder-only + pool.
    (Decoder full seq2seq e instavel/desnecessario para regressao de 1 valor.)
    """

    def __init__(
        self,
        n_feat: int = 7,
        d_model: int = 32,
        n_layers: int = 4,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        # Paper cita 12 camadas / 1 head; com N~400 isso explode/overfit.
        # Usamos encoder compacto (4x32, 4 heads) mantendo input (7,7).
        super().__init__()
        self.proj = nn.Linear(n_feat, d_model) if n_feat != d_model else nn.Identity()
        self.pos = PositionalEncoding(d_model, dropout=dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=max(64, d_model * 4),
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pos(self.proj(x))
        y = self.encoder(y)
        y = y[:, -1, :]
        return self.fc(y).squeeze(-1)


def build_model(name: str) -> nn.Module:
    name = name.lower()
    if name == "gru":
        return GRUModel()
    if name == "tcn":
        return TCNModel()
    if name in ("att_tcn", "attention_tcn", "att-tcn"):
        return AttTCNModel()
    if name == "transformer":
        return TransformerModel()
    raise ValueError(name)
