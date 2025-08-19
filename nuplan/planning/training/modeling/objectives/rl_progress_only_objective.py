from typing import List
import torch

from nuplan.planning.training.modeling.objectives.abstract_objective import AbstractObjective
from nuplan.planning.training.modeling.types import FeaturesType, TargetsType, ScenarioListType
from nuplan.planning.training.preprocessing.features.trajectory import Trajectory


class RLProgressOnlyObjective(AbstractObjective):
    """
    Pure reinforcement learning objective that rewards forward progress and penalizes high yaw change.
    Does NOT use expert target trajectory.
    """

    def __init__(self, forward_weight: float = 1.0, yaw_penalty: float = 0.1, weight: float = 1.0):
        self._name = "rl_progress_only_objective"
        self._forward_weight = forward_weight
        self._yaw_penalty = yaw_penalty
        self._weight = weight

    def name(self) -> str:
        return self._name

    def get_list_of_required_target_types(self) -> List[str]:
        """This RL objective doesn't require expert targets"""
        return []

    def compute(self, predictions: FeaturesType, targets: TargetsType, scenarios: ScenarioListType) -> torch.Tensor:
        """
        Computes reward based on predicted ego trajectory progress and heading smoothness.
        """
        predicted_traj = predictions["trajectory"].data  # shape [B, T, 3] = [x, y, yaw]
        last_x = predicted_traj[:, -1, 0]  # ego's x-position at final timestep
        mean_yaw = torch.abs(predicted_traj[:, :, 2]).mean(dim=1)

        # Reward forward motion, penalize excessive yaw
        reward = self._forward_weight * last_x - self._yaw_penalty * mean_yaw

        # Convert reward into loss by negating for gradient descent
        return self._weight * -reward.mean()
