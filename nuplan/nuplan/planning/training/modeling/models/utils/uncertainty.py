import torch
import torch.nn as nn


class UncertaintyEstimator(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim * 2)  # μ and σ
        )

    def forward(self, x):
        out = self.net(x)
        mu, log_sigma = torch.chunk(out, 2, dim=-1)
        return mu, log_sigma
