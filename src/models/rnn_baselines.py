"""Shared LSTM / GRU baselines (blueprint 10.3-10.4): one network applied to every sensor's window
(sensor as batch dimension), no spatial information. Not the published FC-LSTM encoder-decoder.
Input (B, 12, N, C) -> (B*N, 12, C) -> last hidden state -> linear -> 12 outputs -> (B, 12, N).

Optional sensor identity (experiment X1, review point 2): with emb > 0 a learned per-sensor vector of size emb is
appended to every input step, so the shared network can still adapt to each sensor. emb = 0 is the original model.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class SharedRNN(nn.Module):
    def __init__(self, c_in: int, hidden: int = 64, layers: int = 2, cell: str = "lstm", n_out: int = 12, dropout: float = 0.0,
                 n_nodes: int = 0, emb: int = 0):
        super().__init__()
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.node_emb = nn.Embedding(n_nodes, emb) if emb > 0 else None
        self.rnn = rnn(c_in + emb, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x: Tensor, graph: dict | None = None) -> Tensor:
        B, T, N, C = x.shape
        if self.node_emb is not None:
            e = self.node_emb.weight[None, None].expand(B, T, N, -1)
            x = torch.cat([x, e], -1)
            C = x.shape[-1]
        seq = x.permute(0, 2, 1, 3).reshape(B * N, T, C)
        out, _ = self.rnn(seq)
        y = self.head(out[:, -1])                    # (B*N, 12)
        return y.reshape(B, N, -1).permute(0, 2, 1)  # (B, 12, N)
