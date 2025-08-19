import torch
import torch.nn as nn
import torch.nn.functional as F

class DDPGActor(nn.Module):
    def __init__(self, input_channels=4, hidden_dim=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Flatten()
        )
        self.conv_out_dim = self._get_conv_output(input_channels)

        self.fc = nn.Sequential(
            nn.Linear(self.conv_out_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 24),  # Predicts 12 poses * [dx, dy]
        )

        # Match planner initialization
        nn.init.uniform_(self.fc[-1].weight, -0.003, 0.003)
        nn.init.zeros_(self.fc[-1].bias)

    def _get_conv_output(self, input_channels):
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, 224, 224)
            return self.conv(dummy).shape[1]

    def forward(self, x):
        x = self.conv(x)
        return self.fc(x)  # No Tanh or scaling — raw delta predictions


class DDPGCritic(nn.Module):
    """Critic network with corrected dimension calculation"""
    def __init__(self, input_channels=4, hidden_dim=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Flatten()
        )

        # Correct dimension calculation
        self.conv_out_dim = self._get_conv_output(input_channels)

        self.fc = nn.Sequential(
            nn.Linear(self.conv_out_dim + 24, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)  # Q-value
        )

    def _get_conv_output(self, input_channels):
        """Dynamically calculate conv output size"""
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, 224, 224)
            return self.conv(dummy).shape[1]

    def forward(self, state, action):
        x = self.conv(state)
        x = torch.cat([x, action], dim=1)
        return self.fc(x)

class DDPGModelWrapper(nn.Module):
    """Wrapper for DDPG components"""
    def __init__(self, actor, critic):
        super().__init__()
        self.actor = actor
        self.critic = critic

    def act(self, state):
        with torch.no_grad():
            return self.actor(state)

    def q_value(self, state, action):
        return self.critic(state, action)
