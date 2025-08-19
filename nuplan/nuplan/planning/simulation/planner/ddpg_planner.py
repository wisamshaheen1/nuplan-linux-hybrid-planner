import time
import numpy as np
import numpy.typing as npt
import torch
from typing import List, Optional, Type, cast, Deque

from scipy.interpolate import interp1d
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
from nuplan.planning.simulation.planner.abstract_planner import (
    AbstractPlanner, PlannerInitialization, PlannerInput, PlannerReport
)
from nuplan.planning.simulation.planner.ml_planner.ml_planner import MLPlanner
from nuplan.planning.simulation.planner.planner_report import MLPlannerReport
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.training.modeling.torch_module_wrapper import TorchModuleWrapper
from nuplan.planning.training.modeling.types import FeaturesType
from nuplan.planning.training.preprocessing.feature_builders.raster_feature_builder import RasterFeatureBuilder
from nuplan.planning.training.preprocessing.target_builders.ego_trajectory_target_builder import EgoTrajectoryTargetBuilder
from nuplan.planning.training.preprocessing.features.trajectory import Trajectory
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2

# Replace with your actual path if not part of nuPlan core
from nuplan.planning.training.modeling.models.ddpg_model import DDPGModelWrapper
from nuplan.planning.simulation.planner.ml_planner.transform_utils import transform_predictions_to_states


class DDPGPlanner(MLPlanner):
    def __init__(self, model_path: str, smoothing_window: int = 3):
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        #device = torch.device("cuda:0")
        model = self._load_model(model_path, device)
        super().__init__(model)
        self._smoothing_window = smoothing_window
        self._device = device

    def _load_model(self, model_path: str, device: torch.device) -> TorchModuleWrapper:
        future_sampling = TrajectorySampling(time_horizon=6.0, num_poses=12)
        feature_builders = [
            RasterFeatureBuilder(
                map_features={"LANE": 1, "INTERSECTION": 1.0, "STOP_LINE": 0.5, "CROSSWALK": 0.5},
                num_input_channels=4,
                target_width=224,
                target_height=224,
                target_pixel_size=0.5,
                ego_width=2.297,
                ego_front_length=4.049,
                ego_rear_length=1.127,
                ego_longitudinal_offset=0.0,
                baseline_path_thickness=1,
            )
        ]
        target_builders = [EgoTrajectoryTargetBuilder(future_sampling)]

        model = DDPGModelWrapper(
            future_trajectory_sampling=future_sampling,
            feature_builders=feature_builders,
            target_builders=target_builders,
            actor_hidden_dim=512,
            critic_hidden_dim=512,
            state_dim=256,
            action_dim=3,
            pretrained=True,
            model_name='resnet18'
        )

        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()
        return model

    def _smooth_trajectory(self, trajectory: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        if len(trajectory) > self._smoothing_window:
            for i in range(2):  # x, y
                trajectory[:, i] = np.convolve(
                    trajectory[:, i],
                    np.ones(self._smoothing_window) / self._smoothing_window,
                    mode='same'
                )
            trajectory[:, 2] = np.unwrap(trajectory[:, 2])
        return trajectory

    def _validate_trajectory(self, trajectory: npt.NDArray[np.float32]):
        if np.any(np.isnan(trajectory)):
            raise ValueError("Trajectory contains NaN values")
        if np.all(trajectory[:, :2] == 0):
            raise ValueError("Trajectory has zero movement")

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        features = self._model_loader.build_features(current_input, self._initialization)
        raw_predictions = self._infer_model(features)
        smoothed_predictions = self._smooth_trajectory(raw_predictions)
        self._validate_trajectory(smoothed_predictions)
        states = transform_predictions_to_states(
            smoothed_predictions,
            current_input.history.ego_states,
            self._future_horizon,
            self._step_interval
        )
        return InterpolatedTrajectory(states)
