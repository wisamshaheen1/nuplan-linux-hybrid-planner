# file: nuplan<REDACTED>

from typing import List, Type, Dict
import numpy as np
import numpy.typing as npt
import torch

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import (
    Point2D,
    StateSE2,
    StateVector2D,
    TimePoint,
)
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.simulation.planner.abstract_planner import (
    AbstractPlanner,
    PlannerInitialization,
    PlannerInput,
)
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.training.preprocessing.feature_builders.raster_feature_builder import (
    RasterFeatureBuilder,
)
from nuplan.planning.simulation.observation.observation_type import (
    DetectionsTracks,
    Observation,
)

# import your model class exactly where it lives
from nuplan.planning.training.modeling.models.strightModel import EnhancedDDPGActor


class DDPGStrightPlanner(AbstractPlanner):
    """
    Planner that runs an EnhancedDDPGActor to produce a horizon of (accel, steer) actions,
    then rolls them out with a simple kinematic bicycle integration to yield a trajectory.
    """

    def __init__(self, model_path: str, use_gpu: bool = True, max_lanes: int = 50) -> None:
        # preferences / config
        self._prefer_gpu = use_gpu
        self._device = torch.device("cpu")
        self._max_lanes = max_lanes

        # Build model on CPU so Ray can pickle<REDACTED> on workers without CUDA
        self._model = EnhancedDDPGActor().cpu()
        # Always load weights onto CPU; tolerate minor key diffs
        state = torch.load(model_path, map_location=torch.device("cpu"))
        self._model.load_state_dict(state, strict=False)
        self._model.eval()

        # Raster feature builder (same params you used)
        self.raster_builder = RasterFeatureBuilder(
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

        # will be set in initialize()
        self._initialization: PlannerInitialization

    # -------- AbstractPlanner API --------

    def initialize(self, initialization: PlannerInitialization) -> None:
        self._initialization = initialization

        # Decide device now that we are on the Ray worker
        if self._prefer_gpu and torch.cuda.is_available():
            self._device = torch.device("cuda:0")
        else:
            self._device = torch.device("cpu")

        self._model.to(self._device)

    def name(self) -> str:
        return "ddpg_enhanced"

    def observation_type(self) -> Type[Observation]:
        # Planner consumes detections<REDACTED> observations
        return DetectionsTracks

    # -------- Main step --------

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        """
        Robust DDPG planner step:
          - Build raster with (initialization, current_input) — but handle forks that flip the order.
          - Build vector-map features using self._initialization.map_api.
          - Run actor -> actions [H,2].
          - Return InterpolatedTrajectory that starts at the current ego state.
        """
        # --- 0) Latest ego
        ego_state: EgoState = current_input.history.ego_states[-1]

        # --- 1) Raster features: tolerate either (init, input) or (input, init)
        def _get_raster():
            try:
                # most common in nuPlan: (initialization, current_input)
                # DDPGStraightPlanner.py  (_get_raster or compute_planner_trajectory)
                feat = self.raster_builder.get_features_from_simulation(current_input, self._initialization)

                # sanity: the builder should have used current_input; if it didn't, we’ll detect soon
                return feat
            except TypeError:
                # fallback to flipped signature
                return self.raster_builder.get_features_from_simulation(current_input, self._initialization)

        raster_feat = _get_raster()
        # Some builders wrap in a Feature; use .data if present
        raster = getattr(raster_feat, "data", raster_feat)
        if raster.ndim == 2:
            raster = np.expand_dims(raster, axis=-1)  # (H,W,1)

        raster_tensor = (
            torch.as_tensor(raster, dtype=torch.float32)
            .permute(2, 0, 1)  # (C,H,W)
            .unsqueeze(0)      # (1,C,H,W)
            .to(self._device)
        )

        # --- 2) Vector-map features (use map_api from initialization)
        # Implement your extractor to use: map_api = self._initialization.map_api
        vector_map_np = self._extract_vector_map(current_input, ego_state, self._max_lanes)
        vector_map = self.clean_vector_map(vector_map_np)  # move tensors to device, do padding, etc.

        # --- 3) Policy forward
        with torch.no_grad():
            actions = self._model(raster_tensor, vector_map)  # -> (1, H, 2)
            actions = actions.squeeze(0).cpu().numpy().astype(np.float32)  # (H,2)

        # --- 4) Use real dt from history (fallback 0.1s)
        if len(current_input.history.ego_states) >= 2:
            prev_state = current_input.history.ego_states[-2]
            dt = max(
                1e-3,
                (ego_state.time_point.time_us - prev_state.time_point.time_us) / 1e6,
            )
        else:
            dt = 0.1

        # --- 5) Rollout kinematics with that dt
        future_states = self.rollout_kinematic(ego_state, actions, timestep=dt)

        # --- 6) Prepend current state so next query time is inside [start, end]
        traj_states = [ego_state] + future_states

        return InterpolatedTrajectory(traj_states)



    # -------- Helpers --------

    # replace your _extract_vector_map signature & body
    def _extract_vector_map(
        self, planner_input: PlannerInput, ego_state: EgoState, max_lanes: int
    ) -> Dict[str, np.ndarray]:
        # ✅ map API comes from initialization, not PlannerInput
        map_api = self._initialization.map_api
        # map_api = getattr(self._initialization, "map_api", None)

        # extra safety: try to grab from scenario if your build exposes it there
        if map_api is None:
            scenario = getattr(planner_input, "scenario", None)
            if scenario is None:
                # sometimes accessible via history
                scenario = getattr(planner_input.history, "scenario", None)
            if scenario is not None and hasattr(scenario, "map_api"):
                map_api = scenario.map_api

        # if still None, return a harmless fallback so the model can run
        if map_api is None:
            ego_xy = np.array([ego_state.rear_axle.x, ego_state.rear_axle.y], dtype=np.float32)
            return {
                "lane_features": np.zeros((1, 2), dtype=np.float32),
                "lane_meta": np.zeros((1, 6), dtype=np.float32),
                "lane_centers": ego_xy.reshape(1, 2),
                "ego_position": ego_xy,
            }

        # normal lane extraction
        ego_position = Point2D(ego_state.rear_axle.x, ego_state.rear_axle.y)
        nearby = map_api.get_proximal_map_objects(
            point=ego_position, radius=100.0, layers=[SemanticMapLayer.LANE]
        )
        lanes = nearby.get(SemanticMapLayer.LANE, [])

        lane_features, lane_meta, lane_centers = [], [], []
        for lane in lanes[:max_lanes]:
            path = lane.baseline_path.discrete_path
            if len(path) < 2:
                continue
            start, end = path[0].point, path[-1].point
            direction = np.array([end.x - start.x, end.y - start.y], dtype=np.float32)
            norm = np.linalg.norm(direction) + 1e-6
            direction <REDACTED> norm
            center = np.array([(start.x + end.x) * 0.5, (start.y + end.y) * 0.5], dtype=np.float32)
            lane_features.append(direction)
            lane_centers.append(center)
            lane_meta.append(np.zeros(6, dtype=np.float32))

        if not lane_features:
            ego_xy = np.array([ego_state.rear_axle.x, ego_state.rear_axle.y], dtype=np.float32)
            lane_features = [np.zeros((2,), dtype=np.float32)]
            lane_centers = [ego_xy]
            lane_meta = [np.zeros((6,), dtype=np.float32)]

        return {
            "lane_features": np.asarray(lane_features, dtype=np.float32),
            "lane_meta": np.asarray(lane_meta, dtype=np.float32),
            "lane_centers": np.asarray(lane_centers, dtype=np.float32),
            "ego_position": np.asarray([ego_state.rear_axle.x, ego_state.rear_axle.y], dtype=np.float32),
        }

    def _tensorize_vector_map(self, vmap: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
        """
        Convert numpy map to torch tensors on the right device with shapes the model expects.
        """
        tmap: Dict[str, torch.Tensor] = {}
        for k, arr in vmap.items():
            t = torch.tensor(arr, dtype=torch.float32)
            if k == "ego_position" and t.dim() == 1:
                t = t.unsqueeze(0)  # (1,2) for attention block
            tmap[k] = t.to(device)
        return tmap

    def _get_sim_dt(self, current_input) -> float:
        # Try to read dt from initialization / history; fallback to 0.1 s
        step_interval = getattr(self._initialization, "step_interval", None)
        if step_interval is not None and hasattr(step_interval, "time_s"):
            return float(step_interval.time_s)

        hist_interval = getattr(current_input.history, "sample_interval", None)
        if hist_interval is not None and hasattr(hist_interval, "time_s"):
            return float(hist_interval.time_s)

        return 0.1


    # inside class DDPGStraightPlanner:
    def clean_vector_map(self, vector_map_np: dict):
        """
        vector_map_np: dict of numpy arrays, e.g. {'lanes': (N, M, 2), 'crosswalks': ...}
        returns: dict of torch tensors on self._device with proper dtypes<REDACTED>
        """
        import torch
        dev = getattr(self, "_device", "cpu")

        def to_tensor(x):
            return torch.as_tensor(x, dtype=torch.float32, device=dev)

        vm = {k: to_tensor(v) for k, v in vector_map_np.items()}

        # OPTIONAL: pad<REDACTED> to model’s expected sizes
        # vm['lanes'] = pad_or_truncate(vm['lanes'], max_lanes, max_points)
        # vm['crosswalks'] = pad_or_truncate(...)

        return vm

    def rollout_kinematic(
        self,
        initial_state: EgoState,
        controls: npt.NDArray[np.float32],
        timestep: float = 0.1,
    ) -> list:
        vp = initial_state.car_footprint.vehicle_parameters
        wheelbase = vp.wheel_base

        # Reasonable debug bounds (tune later)
        MAX_SPEED = 20.0        # m<REDACTED>
        MAX_ACCEL = 3.0         # m<REDACTED> (longitudinal)
        MIN_ACCEL = -4.0        # m<REDACTED> (brake)
        MAX_STEER = getattr(vp, "tire_max_steering_angle", 0.6)  # ~34 deg fallback

        # start from the given ego state
        state = initial_state
        traj = []

        for i in range(controls.shape[0]):
            # raw -> bounded physical actions
            a_raw = float(controls[i, 0])
            d_raw = float(controls[i, 1])

            accel = np.clip(a_raw, -1.0, 1.0) * MAX_ACCEL
            steering = np.clip(d_raw, -1.0, 1.0) * MAX_STEER

            # current speed
            vx = state.dynamic_car_state.rear_axle_velocity_2d.x
            vy = state.dynamic_car_state.rear_axle_velocity_2d.y
            speed = float(np.hypot(vx, vy))

            # kinematic bicycle (rear axle yaw rate)
            yaw = state.rear_axle.heading
            yaw_rate = (speed * np.tan(steering)) / max(wheelbase, 1e-3)

            # integrate
            new_yaw = yaw + yaw_rate * timestep
            new_speed = np.clip(speed + accel * timestep, 0.0, MAX_SPEED)

            # propagate position with current heading
            new_x = state.rear_axle.x + new_speed * np.cos(new_yaw) * timestep
            new_y = state.rear_axle.y + new_speed * np.sin(new_yaw) * timestep

            # decompose velocity in body frame heading
            new_vx = new_speed * np.cos(new_yaw)
            new_vy = new_speed * np.sin(new_yaw)

            new_state = EgoState.build_from_rear_axle(
                rear_axle_pose=StateSE2(new_x, new_y, new_yaw),
                rear_axle_velocity_2d=StateVector2D(new_vx, new_vy),
                rear_axle_acceleration_2d=StateVector2D(accel * np.cos(new_yaw), accel * np.sin(new_yaw)),
                tire_steering_angle=steering,
                time_point=TimePoint(state.time_point.time_us + int(timestep * 1e6)),
                vehicle_parameters=vp,
                angular_vel=yaw_rate,
                angular_accel=0.0,
                tire_steering_rate=0.0,
            )
            traj.append(new_state)
            state = new_state

        return traj

