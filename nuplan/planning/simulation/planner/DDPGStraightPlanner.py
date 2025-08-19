import torch
import numpy as np
from typing import List, Type
import torch.nn as nn

from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner, PlannerInitialization, PlannerInput
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.planning.training.preprocessing.feature_builders.raster_feature_builder import RasterFeatureBuilder
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
from nuplan.planning.simulation.planner.planner_report import PlannerReport, MLPlannerReport
from nuplan.planning.simulation.planner.ml_planner.transform_utils import transform_predictions_to_states


class ReconstructedDDPGActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Flatten()
        )
        self.fc = nn.Sequential(
            nn.Linear(93312, 256),
            nn.ReLU(),
            nn.Linear(256, 24)  # 12 poses * [dx, dy]
        )
        nn.init.uniform_(self.fc[-1].weight, -0.003, 0.003)
        nn.init.zeros_(self.fc[-1].bias)

    def forward(self, x):
        x = self.conv(x)
        return self.fc(x)


class DDPGStraightPlanner(AbstractPlanner):
    def __init__(self, actor_path: str, critic_path: str = None):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.actor = self._load_actor_from_checkpoint(actor_path)
        self.raster_builder = self._create_raster_builder()
        self._initialization = None
        self._feature_building_runtimes = []
        self._inference_runtimes = []

    def _load_actor_from_checkpoint(self, actor_path: str):
        checkpoint = torch.load(actor_path, map_location=self.device)
        new_state_dict = {k.replace('_orig_mod.', ''): v for k, v in checkpoint.items()}
        actor = ReconstructedDDPGActor().to(self.device)
        actor.load_state_dict(new_state_dict)
        actor.eval()
        return actor

    def _create_raster_builder(self):
        return RasterFeatureBuilder(
            map_features={"LANE": 1},
            num_input_channels=4,
            target_width=224,
            target_height=224,
            target_pixel_size=0.2,
            ego_width=2.3,
            ego_front_length=4.0,
            ego_rear_length=1.0,
            ego_longitudinal_offset=0.25,
            baseline_path_thickness=1,
        )

    def name(self) -> str:
        return "DDPGStraightPlanner"

    def observation_type(self) -> Type[Observation]:
        return DetectionsTracks

    def initialize(self, initialization: PlannerInitialization):
        self._initialization = initialization

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        import time
        start_time = time.perf_counter()

        # Rasterization
        raster = self.raster_builder.get_features_from_simulation(current_input, self._initialization)
        raster_data = raster.data

        if raster_data.ndim == 4:
            raster_data = raster_data.squeeze(0)
        elif raster_data.ndim == 2:
            raster_data = np.expand_dims(raster_data, axis=-1)

        if raster_data.ndim != 3:
            raise ValueError(f"Unexpected raster shape: {raster_data.shape}")

        raster_tensor = torch.tensor(raster_data, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(self.device)

        feature_time = time.perf_counter() - start_time
        self._feature_building_runtimes.append(feature_time)

        start_time = time.perf_counter()

        # Actor inference
        with torch.no_grad():
            raw_output = self.actor(raster_tensor).cpu().numpy().reshape(12, 2)
            max_step = 10.0
            norms = np.linalg.norm(raw_output, axis=1, keepdims=True)
            scaling = np.clip(max_step / (norms + 1e-6), 0, 1)
            raw_output = raw_output * scaling
        # Fix: Add heading = 0 to make it [x, y, heading]
        poses = np.hstack([raw_output, np.zeros((raw_output.shape[0], 1), dtype=np.float32)])

        # Then call the transformer
        states = transform_predictions_to_states(
            predicted_poses=poses,
            ego_history=current_input.history.ego_states,
            future_horizon=6.0,
            step_interval=0.5,
        )

        inference_time = time.perf_counter() - start_time
        self._inference_runtimes.append(inference_time)
        print(f"Actor raw: {raw_output}")

        return InterpolatedTrajectory(states)

    def generate_planner_report(self, clear_stats: bool = True) -> PlannerReport:
        report = MLPlannerReport(
            compute_trajectory_runtimes=[],
            feature_building_runtimes=self._feature_building_runtimes,
            inference_runtimes=self._inference_runtimes,
        )
        if clear_stats:
            self._feature_building_runtimes = []
            self._inference_runtimes = []
        return report
