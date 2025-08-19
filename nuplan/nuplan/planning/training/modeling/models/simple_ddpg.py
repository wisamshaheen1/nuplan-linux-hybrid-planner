import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


class SimpleDDPG(nn.Module):
    def __init__(self, num_outputs=36):
        super().__init__()
        # Shared feature extractor
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(64*6*6, 256),
            nn.ReLU()
        )

        # Actor network (policy)
        self.actor = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, num_outputs),
            nn.Tanh()
        )

        # Critic network (Q-value)
        self.critic = nn.Sequential(
            nn.Linear(256 + num_outputs, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        features = self.feature_extractor(x)
        action = self.actor(features)
        return action

    def q_value(self, state, action):
        return self.critic(torch.cat([state, action], dim=1))
