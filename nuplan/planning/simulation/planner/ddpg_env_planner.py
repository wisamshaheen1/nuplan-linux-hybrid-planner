from typing import List, Optional, Type, cast
import time
import numpy as np
import numpy.typing as npt

from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
from nuplan.planning.simulation.planner.abstract_planner import (
    AbstractPlanner,
    PlannerInitialization,
    PlannerInput,
    PlannerReport,
)
import torch
import os
from nuplan.planning.simulation.planner.ml_planner.model_loader import ModelLoader
from nuplan.planning.simulation.planner.ml_planner.transform_utils import transform_predictions_to_states
from nuplan.planning.simulation.planner.planner_report import MLPlannerReport
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.training.modeling.torch_module_wrapper import TorchModuleWrapper
from nuplan.planning.training.modeling.types import FeaturesType
from nuplan.planning.training.preprocessing.features.trajectory import Trajectory
from nuplan.planning.simulation.planner.ml_planner.model_loader import ModelLoader


class DDPGEnvPlanner(AbstractPlanner):
    def __init__(self, model: TorchModuleWrapper, checkpoint_path: Optional[str] = None) -> None:
        # Load checkpoint into model first
        if checkpoint_path:
            print(f"Loading model from: {checkpoint_path}")
            state_dict = torch.load(checkpoint_path, map_location="cpu")
            model.load_state_dict(state_dict)

        self._future_horizon = model.future_trajectory_sampling.time_horizon
        self._step_interval = model.future_trajectory_sampling.step_time
        self._num_output_dim = model.future_trajectory_sampling.num_poses

        self._model_loader = ModelLoader(model)  # ✅ wrap model after loading
        self._initialization: Optional[PlannerInitialization] = None
        self._feature_building_runtimes: List[float] = []
        self._inference_runtimes: List[float] = []
        self._compute_trajectory_runtimes: List[float] = []



    def _infer_model(self, features: FeaturesType) -> npt.NDArray[np.float32]:
        predictions = self._model_loader.infer(features)
        trajectory_predicted = cast(Trajectory, predictions['trajectory'])
        trajectory_tensor = trajectory_predicted.data  # shape [B, T, 3]
        trajectory = trajectory_tensor.cpu().detach().numpy()[0]
        return cast(npt.NDArray[np.float32], trajectory)

    def initialize(self, initialization: PlannerInitialization) -> None:
        self._model_loader.initialize()
        self._initialization = initialization


    def name(self) -> str:
        return self.__class__.__name__

    def observation_type(self) -> Type[Observation]:
        return DetectionsTracks

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        history = current_input.history
        start_time = time.perf_counter()
        features = self._model_loader.build_features(current_input, self._initialization)
        self._feature_building_runtimes.append(time.perf_counter() - start_time)

        start_time = time.perf_counter()
        predictions = self._infer_model(features)
        self._inference_runtimes.append(time.perf_counter() - start_time)

        states = transform_predictions_to_states(
            predictions, history.ego_states, self._future_horizon, self._step_interval
        )
        trajectory = InterpolatedTrajectory(states)
        self._compute_trajectory_runtimes.append(time.perf_counter() - start_time)
        return trajectory

    def generate_planner_report(self, clear_stats: bool = True) -> PlannerReport:
        report = MLPlannerReport(
            compute_trajectory_runtimes=self._compute_trajectory_runtimes,
            feature_building_runtimes=self._feature_building_runtimes,
            inference_runtimes=self._inference_runtimes,
        )
        if clear_stats:
            self._compute_trajectory_runtimes = []
            self._feature_building_runtimes = []
            self._inference_runtimes = []
        return report
