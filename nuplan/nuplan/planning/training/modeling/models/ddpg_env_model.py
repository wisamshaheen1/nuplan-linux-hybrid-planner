import torch
import torch.nn as nn
import timm
from nuplan.planning.training.modeling.torch_module_wrapper import TorchModuleWrapper
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.training.modeling.types import FeaturesType, TargetsType
from nuplan.planning.training.preprocessing.features.trajectory import Trajectory
from nuplan.planning.training.preprocessing.features.raster import Raster

class DDPGEnvActor(nn.Module):
    def __init__(self, 
                 num_input_channels: int = 4,
                 output_dim: int = 60, 
                 kinematics_dim: int = 3, 
                 agent_dim: int = 64, 
                 max_agents: int = 10,
                 pretrained: bool = True):
        super().__init__()
        # Raster encoder (ResNet backbone)
        self.encoder = timm.create_model(
            'resnet18',  # Lighter version
            pretrained=pretrained, 
            in_chans=num_input_channels, 
            features_only=True,
            out_indices=[3]  # Use third block features
        )
        
        # Feature dimensions from ResNet
        self.encoder_output_dim = 256  # For resnet18 block 3
        
        # Kinematics and agent processing
        self.kinematics_fc = nn.Linear(kinematics_dim, 32)
        self.agent_fc = nn.Linear(agent_dim, 32)
        
        # Fusion layers
        self.fusion_fc = nn.Linear(
            self.encoder_output_dim + 32 + 32,  # Raster + kinematics + agents
            256
        )
        
        # Output layers
        self.output_fc = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim)
        )
        self.max_agents = max_agents
        self.agent_dim = agent_dim

    def forward(self,
                raster: torch.Tensor,
                kinematics: torch.Tensor,
                agents: torch.Tensor) -> torch.Tensor:
        # [B, C, H, W] -> Encoder output
        raster_features = self.encoder(raster)[0]  # [B, C, H', W']
        raster_features = torch.nn.functional.adaptive_avg_pool2d(raster_features, 1)  # [B, C, 1, 1]
        raster_features = raster_features.view(raster_features.size(0), -1)  # [B, C]

        # Kinematics: [B, 3] -> [B, 32]
        kinematics_features = self.kinematics_fc(kinematics)  # already [B, 32]

        # Agents: [B, max_agents, agent_dim] -> [B, 32]
        B, A, D = agents.shape
        agent_features = self.agent_fc(agents.view(B * A, D))  # [B*A, 32]
        agent_features = agent_features.view(B, A, -1).mean(dim=1)  # [B, 32]

        # Fuse: all [B, N]
        fused = torch.cat([raster_features, kinematics_features, agent_features], dim=1)  # [B, 256 + 32 + 32]
        fused = torch.relu(self.fusion_fc(fused))  # [B, 256]

        return self.output_fc(fused)  # [B, output_dim]




class DDPGEnvModelWrapper(TorchModuleWrapper):
    def __init__(
        self,
        feature_builders: list,
        target_builders: list,
        future_trajectory_sampling: TrajectorySampling,
        num_input_channels: int = 4,
        pretrained: bool = True,
        kinematics_dim: int = 3,
        agent_dim: int = 4,
        max_agents: int = 10
    ):
        super().__init__(
            future_trajectory_sampling, 
            feature_builders, 
            target_builders
        )
        self.actor = DDPGEnvActor(
            num_input_channels=num_input_channels,
            output_dim=future_trajectory_sampling.num_poses * 3,
            pretrained=pretrained,
            kinematics_dim=kinematics_dim,
            agent_dim=agent_dim,
            max_agents=max_agents
        )

    def forward(self, features: FeaturesType) -> TargetsType:
        # Extract features
        raster = features["raster"].data.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]
        kinematics = features["kinematics"]  # Placeholder - need to implement builder
        agents = features["agents"]  # Placeholder
        
        # Process through actor
        pred = self.actor(raster, kinematics, agents)
        pred = pred.view(raster.shape[0], -1, 3)  # [B, T, 3]
        
        return {"trajectory": Trajectory(data=pred)}
