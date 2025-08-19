import torch
import torch.nn as nn
from timm.models.vision_transformer import Block
from typing import Dict, Optional, List
from nuplan.planning.training.modeling.torch_module_wrapper import TorchModuleWrapper
from nuplan.planning.training.modeling.types import FeaturesType, TargetsType
from nuplan.planning.training.modeling.torch_module_wrapper import TorchModuleWrapper
from nuplan.planning.training.modeling.types import FeaturesType, TargetsType
from nuplan.planning.training.preprocessing.feature_builders.abstract_feature_builder import AbstractFeatureBuilder
from nuplan.planning.training.preprocessing.target_builders.abstract_target_builder import AbstractTargetBuilder
from nuplan.planning.training.preprocessing.features.trajectory import Trajectory
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.training.modeling.models.utils.uncertainty import UncertaintyEstimator
class TransformerDDPGWrapper(TorchModuleWrapper):

    def __init__(
        self,
        future_trajectory_sampling: TrajectorySampling,
        feature_builders: List[AbstractFeatureBuilder],
        target_builders: List[AbstractTargetBuilder],
        input_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        **kwargs
    ):
        super().__init__(
            future_trajectory_sampling=future_trajectory_sampling,
            feature_builders=feature_builders,
            target_builders=target_builders,
        )

        # Define agent feature dimension (fixed by VectorSetMap)
        self.agent_feature_dim = 256  # VectorSetMap outputs 256-dim vectors

        # Patch embedding for raster
        self.raster_proj = nn.Conv2d(4, input_dim, kernel_size=16, stride=16)

        # Transformer blocks
        self.blocks = nn.Sequential(*[
            Block(dim=input_dim, num_heads=num_heads) for _ in range(num_layers)
        ])

        # Kinematics encoder
        self.kinematics_fc = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim)
        )

        # Agent encoder
        self.agent_fc = nn.Sequential(
            nn.Linear(self.agent_feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim))

        # Trajectory decoder
        self.head = nn.Linear(input_dim, self.future_trajectory_sampling.num_poses * 3)

    def forward(self, features: FeaturesType) -> TargetsType:
        """
        Args:
            features: Dictionary containing:
                - 'raster': [B, H, W, C] tensor
                - 'kinematics': [B, 3] tensor (speed, accel, angular_vel)
                - 'agents': [B, num_agents, 256] tensor

        Returns:
            Dictionary with 'trajectory': [B, num_poses, 3] tensor (x,y,heading)
        """
        # Extract components from features dictionary
        raster = features["raster"].data.float()  # Shape: [batch, height, width, channels]
        kinematics = features["kinematics"].float()
        agents = features["agents"].float()

        # Convert raster to [batch, channels, height, width]
        raster = raster.permute(0, 3, 1, 2)

        # Process raster
        x = self.raster_proj(raster)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # [batch, num_patches, channels]

        # Process kinematics (add batch dim if needed)
        if kinematics.dim() == 1:
            kinematics = kinematics.unsqueeze(0)
        kinematics_embed = self.kinematics_fc(kinematics).unsqueeze(1)  # [batch, 1, channels]

        # Process agents
        agents_embed = []
        for i in range(agents.shape[1]):  # Iterate over agents
            agent_embed = self.agent_fc(agents[:, i])
            agents_embed.append(agent_embed)
        agents_embed = torch.stack(agents_embed, dim=1)  # [batch, num_agents, channels]

        # Combine tokens
        x = torch.cat([kinematics_embed, x, agents_embed], dim=1)

        # Transformer processing
        x = self.blocks(x)

        # Output trajectory - use kinematics token for prediction
        traj = self.head(x[:, 0])

        return {"trajectory": traj.view(B, -1, 3)}
