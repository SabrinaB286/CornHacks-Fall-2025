import torch, torch.nn as nn


class BiLSTMClassifier(nn.Module):

    def __init__(self, in_dim, hidden=256, layers=2, num_classes=100):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=layers, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.cls = nn.Linear(hidden * 2, num_classes)

    def forward(self, x, mask=None):
        out, _ = self.lstm(x)  # B x T x 2H
        if mask is None:
            pooled = out.mean(dim=1)
        else:
            mask = mask.float().unsqueeze(-1)
            pooled = (out * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-6)
        return self.cls(self.dropout(pooled))
