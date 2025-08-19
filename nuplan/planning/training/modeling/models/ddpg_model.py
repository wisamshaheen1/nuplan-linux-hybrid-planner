import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

import timm  # Make sure this is installed: pip install timm

from nuplan.planning.training.modeling.torch_module_wrapper import TorchModuleWrapper
from nuplan.planning.training.modeling.types import FeaturesType, TargetsType
from nuplan.planning.training.preprocessing.features.raster import Raster
from nuplan.planning.training.preprocessing.features.trajectory import Trajectory
from nuplan.planning.training.modeling.models.raster_model import convert_predictions_to_trajectory


class DDPGModelWrapper(TorchModuleWrapper):
    def __init__(
        self,
        future_trajectory_sampling,
        feature_builders,
        target_builders,
        actor_hidden_dim=256,
        critic_hidden_dim=256,
        state_dim=256,
        action_dim=3,
        pretrained: bool = True,
        model_name: str = 'resnet18'
    ):
        super().__init__(
            future_trajectory_sampling=future_trajectory_sampling,
            feature_builders=feature_builders,
            target_builders=target_builders,
        )

        self.num_poses = future_trajectory_sampling.num_poses
        num_input_channels = 4

        # CNN encoder
        base_cnn = timm.create_model(model_name, pretrained=pretrained, num_classes=0, in_chans=num_input_channels)

        if hasattr(base_cnn, 'num_features'):
            in_features = base_cnn.num_features
        elif hasattr(base_cnn, 'fc'):
            in_features = base_cnn.fc.in_features
            base_cnn.fc = torch.nn.Identity()
        else:
            raise ValueError("Unsupported CNN backbone architecture.")

        self.cnn_encoder = nn.Sequential(
            base_cnn,
            nn.Flatten(),
            nn.Linear(in_features, state_dim),
            nn.LayerNorm(state_dim),
            nn.ReLU()
        )

        # LSTM for temporal modeling
        self.lstm = nn.LSTM(input_size=state_dim, hidden_size=state_dim, num_layers=1, batch_first=True)

        # Ego state encoder (vx, vy, heading)
        self.ego_fc = nn.Sequential(
            nn.Linear(3, state_dim),
            nn.LayerNorm(state_dim),
            nn.ReLU()
        )

        # Actor network
        self.actor = nn.Sequential(
            nn.Linear(state_dim, actor_hidden_dim),
            nn.LayerNorm(actor_hidden_dim),
            nn.ReLU(),
            nn.Linear(actor_hidden_dim, actor_hidden_dim),
            nn.LayerNorm(actor_hidden_dim),
            nn.ReLU(),
            nn.Linear(actor_hidden_dim, self.num_poses * action_dim),
            nn.Tanh()
        )

        # Critic network
        self.critic = nn.Sequential(
            nn.Linear(state_dim + self.num_poses * action_dim, critic_hidden_dim),
            nn.LayerNorm(critic_hidden_dim),
            nn.ReLU(),
            nn.Linear(critic_hidden_dim, critic_hidden_dim),
            nn.LayerNorm(critic_hidden_dim),
            nn.ReLU(),
            nn.Linear(critic_hidden_dim, 1),
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0.1)

    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        raster = features["raster"].data.float()
        batch_size = raster.size(0)

        state = self.cnn_encoder(raster)

        lstm_out, _ = self.lstm(state.unsqueeze(1))  # Add time dimension
        state = lstm_out.squeeze(1)  # Remove time dimension

        # Fuse ego state (vx, vy, heading)
        if hasattr(features["raster"], 'ego'):
            ego = features["raster"].ego.float()[:, :3]
            ego_encoded = self.ego_fc(ego)
            state = state + ego_encoded

        action_offset = self.actor(state)
        action_traj = convert_predictions_to_trajectory(action_offset)

        return {
            "trajectory": Trajectory(data=action_traj),
            "state_features": state,
            "action": action_traj
        }

    def critic_forward(self, features: Dict[str, torch.Tensor], action: torch.Tensor) -> torch.Tensor:
        raster = features["raster"].data.float()
        state = self.cnn_encoder(raster)
        lstm_out, _ = self.lstm(state.unsqueeze(1))
        state = lstm_out.squeeze(1)

        if hasattr(features["raster"], 'ego'):
            ego = features["raster"].ego.float()[:, :3]
            ego_encoded = self.ego_fc(ego)
            state = state + ego_encoded

        if action.dim() == 3:
            action = action.view(action.size(0), -1)

        critic_input = torch.cat([state, action], dim=1)
        return self.critic(critic_input)
