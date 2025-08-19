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

from nuplan.planning.training.modeling.models.simple_ddpg import SimpleDDPG
from nuplan.planning.simulation.planner.ml_planner.transform_utils import transform_predictions_to_states


class DDPGPlanner(MLPlanner):
    def __init__(self, model_path: str, smoothing_window: int = 3):
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model = self._load_model(model_path, device)
        super().__init__(model)
        self._smoothing_window = smoothing_window
        self._device = device

    def _load_model(self, model_path: str, device: torch.device) -> TorchModuleWrapper:
        future_sampling = TrajectorySampling(time_horizon=6.0, num_poses=12)
        model = SimpleDDPG(num_outputs=future_sampling.num_poses * 3)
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
        # RasterFeatureBuilder (should match training input)
        raster_builder = RasterFeatureBuilder(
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

        # Build raster features
        features = raster_builder.get_features_from_simulation(current_input.history, current_input.observation, current_input.traffic_light_data)
        input_tensor = torch.tensor(features.data, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(self._device)

        # Inference
        with torch.no_grad():
            predicted = self._model(input_tensor).cpu().numpy().reshape(-1, 3)

        # Convert relative actions to absolute coordinates starting from current pose
        ego_state = current_input.history.ego_states[-1]
        x, y = ego_state.rear_axle.x, ego_state.rear_axle.y
        heading = ego_state.rear_axle.heading
        abs_traj = []
        for dx, dy, dtheta in predicted:
            x += dx
            y += dy
            heading += dtheta
            abs_traj.append([x, y, heading])

        trajectory_np = np.array(abs_traj, dtype=np.float32)
        smoothed = self._smooth_trajectory(trajectory_np)
        self._validate_trajectory(smoothed)

        # Return trajectory as InterpolatedTrajectory
        ego_states = transform_predictions_to_states(
            smoothed,
            current_input.history.ego_states,
            self._future_horizon,
            self._step_interval
        )
        return InterpolatedTrajectory(ego_states)
