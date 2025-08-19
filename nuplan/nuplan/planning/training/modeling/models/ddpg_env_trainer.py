import pytorch_lightning as pl
import torch
import torch.nn as nn
from typing import Optional
from torch import optim
from nuplan.planning.training.modeling.types import FeaturesType, TargetsType, ScenarioListType
from nuplan.planning.training.preprocessing.features.trajectory import Trajectory

class DDPGEnvironmentReward(nn.Module):
    def __init__(self,
                 progress_weight: float = 1.0,
                 collision_penalty: float = -10.0,
                 comfort_weight: float = -0.1,
                 lane_change_bonus: float = 5.0):
        super().__init__()
        self.progress_weight = progress_weight
        self.collision_penalty = collision_penalty
        self.comfort_weight = comfort_weight
        self.lane_change_bonus = lane_change_bonus

    def forward(self,
                predictions: TargetsType,
                features: FeaturesType,
                scenarios: ScenarioListType) -> torch.Tensor:
        # Extract predictions
        pred_traj = predictions["trajectory"].data  # [B, T, 3]

        # Progress reward (distance traveled)
        start_pos = pred_traj[:, 0, :2]
        end_pos = pred_traj[:, -1, :2]
        progress = torch.norm(end_pos - start_pos, dim=1)

        # Comfort penalty (jerk and angular acceleration)
        acceleration = torch.diff(pred_traj[:, :, :2], dim=1, n=2).norm(dim=2)
        angular_acc = torch.diff(pred_traj[:, :, 2], dim=1, n=2).abs()
        comfort = acceleration.mean(dim=1) + angular_acc.mean(dim=1)

        # Lane change bonus (placeholder)
        lane_change = torch.zeros(pred_traj.shape[0], device=pred_traj.device)

        # Combine rewards
        reward = (
            self.progress_weight * progress +
            self.comfort_weight * comfort +
            self.lane_change_bonus * lane_change
        )

        return -reward.mean()  # Negative for minimization

class DDPGEnvLightningModule(pl.LightningModule):
    def __init__(self,
                 model: nn.Module,
                 lr: float = 3e-4,
                 reward_fn: Optional[DDPGEnvironmentReward] = None):
        super().__init__()
        self.model = model
        self.lr = lr
        self.reward_fn = reward_fn or DDPGEnvironmentReward()

        # Save hyperparameters
        self.save_hyperparameters(ignore=['model', 'reward_fn'])

    def training_step(self, batch, batch_idx):
        features, targets, scenarios = batch
        predictions = self.model(features)
        loss = self.reward_fn(predictions, features, scenarios)

        # Log metrics
        self.log("train<REDACTED> loss, prog_bar=True)
        self.log("train<REDACTED> -loss, prog_bar=True)  # Negative loss ≈ progress

        return loss

    def configure_optimizers(self):
        return optim.Adam(self.model.parameters(), lr=self.lr)
