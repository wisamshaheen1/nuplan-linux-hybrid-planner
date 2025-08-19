from __future__ import annotations
import math
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, Point2D, StateVector2D, TimePoint

from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory  # older

from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.simulation.planner.abstract_planner import (
    AbstractPlanner, PlannerInitialization, PlannerInput
)
from nuplan.planning.simulation.observation.observation_type import ObservationType

# === your model ===
try:
    from hybridDDPG import ActorWithResNet, scale_controls
except Exception:
    import sys, os
    extra = "<REDACTED>
    if os.path.exists(os.path.join(extra, "hybridDDPG.py")) and extra not in sys.path:
        sys.path.append(extra)
    from hybridDDPG import ActorWithResNet, scale_controls  # type: ignore


# -------------------- vector-map to match the actor --------------------
def _extract_vector_map(map_api, ego: EgoState, max_lanes: int = 50) -> Dict[str, np.ndarray]:
    ego_xy = Point2D(ego.rear_axle.x, ego.rear_axle.y)
    nearby = map_api.get_proximal_map_objects(point=ego_xy, radius=100.0, layers=[SemanticMapLayer.LANE])
    lanes = nearby.get(SemanticMapLayer.LANE, [])

    lane_features, lane_meta, lane_centers = [], [], []
    for lane in lanes[:max_lanes]:
        path = lane.baseline_path.discrete_path
        if len(path) < 2:
            continue
        p0 = path[0].point
        p1 = path[-1].point
        center = np.array([(p0.x + p1.x) / 2.0, (p0.y + p1.y) / 2.0], np.float32)
        direction = np.array([p1.x - p0.x, p1.y - p0.y], np.float32)
        n = np.linalg.norm(direction) + 1e-6
        lane_features.append((direction / n).astype(np.float32))   # [2]
        lane_meta.append(np.zeros(6, np.float32))                  # [6] placeholder
        lane_centers.append(center.astype(np.float32))             # [2]

    if not lane_features:  # robust fallback
        fwd = np.array([math.cos(ego.rear_axle.heading), math.sin(ego.rear_axle.heading)], np.float32)
        lane_features = [fwd]
        lane_meta = [np.zeros(6, np.float32)]
        lane_centers = [np.array([ego.rear_axle.x, ego.rear_axle.y], np.float32)]

    return {
        "lane_features": np.asarray(lane_features, np.float32),  # [N,2]
        "lane_meta": np.asarray(lane_meta, np.float32),          # [N,6]
        "lane_centers": np.asarray(lane_centers, np.float32),    # [N,2]
        "ego_position": np.asarray([ego.rear_axle.x, ego.rear_axle.y], np.float32),  # [2]
    }


def _to_device_vmap(vmap_np: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, arr in vmap_np.items():
        t = torch.as_tensor(arr, dtype=torch.float32, device=device)
        out[k] = t if t.ndim <= 2 else t.squeeze(0)
    return out


# -------------------- tiny lane raster (H×W×4) --------------------
def _build_lane_raster(
    map_api,
    ego: EgoState,
    raster_w: int,
    raster_h: int,
    pixel_size_m: float,     # meters per px (e.g., 0.2)
    lane_radius_m: float,
) -> np.ndarray:
    """Ego-centric raster with lanes in channel 0 and a small ego marker in channel 1."""
    img = np.zeros((raster_h, raster_w, 4), dtype=np.float32)
    cx, cy = raster_w / 2.0, raster_h / 2.0
    yaw = ego.rear_axle.heading
    c, s = math.cos(-yaw), math.sin(-yaw)
    px_per_m = 1.0 / max(1e-6, pixel_size_m)

    def world_to_img(xw, yw):
        dx, dy = xw - ego.rear_axle.x, yw - ego.rear_axle.y
        xr = dx * c - dy * s
        yr = dx * s + dy * c
        u = cx + xr * px_per_m
        v = cy - yr * px_per_m
        return int(round(u)), int(round(v))

    nearby = map_api.get_proximal_map_objects(
        point=Point2D(ego.rear_axle.x, ego.rear_axle.y),
        radius=lane_radius_m,
        layers=[SemanticMapLayer.LANE],
    )
    lanes = nearby.get(SemanticMapLayer.LANE, [])
    for lane in lanes:
        for p in lane.baseline_path.discrete_path:
            iu, iv = world_to_img(p.point.x, p.point.y)
            if 0 <= iu < raster_w and 0 <= iv < raster_h:
                img[iv, iu, 0] = 1.0

    icx, icy = int(round(cx)), int(round(cy))
    if 1 <= icx < raster_w - 1 and 1 <= icy < raster_h - 1:
        img[icy - 1 : icy + 2, icx - 1 : icx + 2, 1] = 1.0
    return img


# -------------------- simple bicycle rollout --------------------
def _rollout_kinematic(initial: EgoState, controls: np.ndarray, dt: float) -> List[EgoState]:
    wheelbase = initial.car_footprint.vehicle_parameters.wheel_base
    state = initial
    traj: List[EgoState] = []

    vx0, vy0 = state.dynamic_car_state.rear_axle_velocity_2d.x, state.dynamic_car_state.rear_axle_velocity_2d.y
    v = float(np.hypot(vx0, vy0))

    for t in range(controls.shape[0]):
        a = float(controls[t, 0])
        delta = float(controls[t, 1])

        v_new = max(0.0, v + a * dt)
        yaw = state.rear_axle.heading
        x = state.rear_axle.x + v * math.cos(yaw) * dt
        y = state.rear_axle.y + v * math.sin(yaw) * dt
        yaw_rate = (v / max(1e-3, wheelbase)) * math.tan(delta)
        yaw_new = yaw + yaw_rate * dt

        vx_new = v_new * math.cos(yaw_new)
        vy_new = v_new * math.sin(yaw_new)

        state = EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(x, y, yaw_new),
            rear_axle_velocity_2d=StateVector2D(vx_new, vy_new),
            rear_axle_acceleration_2d=StateVector2D(a * math.cos(yaw_new), a * math.sin(yaw_new)),
            tire_steering_angle=delta,
            time_point=TimePoint(state.time_point.time_us + int(dt * 1e6)),
            vehicle_parameters=initial.car_footprint.vehicle_parameters,
            angular_vel=yaw_rate,
            angular_accel=0.0,
            tire_steering_rate=0.0,
        )
        traj.append(state)
        v = v_new

    return traj


# ===================== Planner =====================
class HybridDDPGPlanner(AbstractPlanner):
    """
    Runs your Actor to produce 12×2 controls, scales them, rolls out kinematics,
    and returns an InterpolatedTrajectory built from the resulting StateSE2 waypoints.
    """

    def __init__(
        self,
        ckpt_path: str,
        device: str = "cpu",
        horizon: int = 12,
        dt: float = 0.5,
        raster_w: int = 160,
        raster_h: int = 160,
        pixel_size: float = 0.2,
        lane_radius_m: float = 100.0,
        arch: str = "resnet18",
    ) -> None:
        super().__init__()
        self.horizon = int(horizon)
        self.dt = float(dt)
        self.raster_w = int(raster_w)
        self.raster_h = int(raster_h)
        self.pixel_size = float(pixel_size)
        self.lane_radius_m = float(lane_radius_m)
        self.device = torch.device(device if device else ("cuda:0" if torch.cuda.is_available() else "cpu"))

        # will be set in initialize(...)
        self._map_api = None

        # model
        self.actor: nn.Module = ActorWithResNet(input_channels=4, arch=arch).to(self.device)
        self.actor.eval()
        self.actor.to(memory_format=torch.channels_last)

        # load weights (support plain state_dict or checkpoint dict)
        ckpt = torch.load(ckpt_path, map_location=self.device)
        state_dict = ckpt if isinstance(ckpt, dict) and "state_dict" not in ckpt else ckpt["state_dict"]
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        self.actor.load_state_dict(state_dict, strict=False)

    # ---- AbstractPlanner API ----
    def initialize(self, planner_initialization: PlannerInitialization) -> None:
        # <-- FIX: map_api is provided here, not in PlannerInput
        self._map_api = getattr(planner_initialization, "map_api", None)

    def name(self) -> str:
        return "hybrid_ddpg_planner"

    @property
    def observation_type(self) -> ObservationType:
        return ObservationType.TRACKED_OBJECTS

    @torch.no_grad()
    def compute_planner_trajectory(self, current_input: PlannerInput) -> InterpolatedTrajectory:
        if self._map_api is None:
            raise RuntimeError("Planner not initialized with map_api. initialize(...) was not called or missing map_api.")

        ego: EgoState = current_input.history.ego_states[-1]

        # Raster [1,4,H,W]
        raster_np = _build_lane_raster(
            self._map_api,
            ego,
            raster_w=self.raster_w,
            raster_h=self.raster_h,
            pixel_size_m=self.pixel_size,
            lane_radius_m=self.lane_radius_m,
        )
        raster_t = (
            torch.as_tensor(raster_np, dtype=torch.float32, device=self.device)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(memory_format=torch.channels_last)
        )

        # Vector map dict -> tensors
        vmap_np = _extract_vector_map(self._map_api, ego, max_lanes=50)
        vmap_t = _to_device_vmap(vmap_np, self.device)

        # Actor -> raw -> scaled controls
        raw = self.actor(raster_t, vmap_t)      # [1,12,2] raw
        controls = scale_controls(raw)          # [1,12,2] scaled
        controls_np = controls.squeeze(0).cpu().numpy()


        # 5) Simple kinematic rollout (predicted states start at t0 + dt)
        pred_states: List[EgoState] = _rollout_kinematic(ego, controls_np, dt=self.dt)

        # --- IMPORTANT ---
        # InterpolatedTrajectory must bracket the simulator's next time query.
        # Always start the trajectory at the *current* ego state (t0),
        # then follow with predicted states (t0 + dt, t0 + 2*dt, ...)
        traj_states: List[EgoState] = [ego] + pred_states

        # Fallback: ensure we have at least 2 timestamps in the trajectory
        if len(traj_states) == 1:
            # advance one zero-control step so [t0, t0 + dt] exists
            one_step = _rollout_kinematic(
                ego, np.array([[0.0, 0.0]], dtype=np.float32), dt=self.dt
            )[0]
            traj_states.append(one_step)

        # Return EgoState list; EgoState implements InterpolatableState
        return InterpolatedTrajectory(traj_states)



        # # Rollout
        # pred_states: List[EgoState] = _rollout_kinematic(ego, controls_np, dt=self.dt)
        # if not pred_states:
        #     pred_states = [ego]
        #
        # # InterpolatedTrajectory expects a list of StateSE2
        # waypoints: List[StateSE2] = [s.rear_axle for s in pred_states]
        # return InterpolatedTrajectory(waypoints)

#
# # Optional alias so configs pointing to RLActorPlanner still work
# class RLActorPlanner(HybridDDPGPlanner):
#     pass

#
# # Optional alias so older configs pointing to RLActorPlanner still work
# class RLActorPlanner(HybridDDPGPlanner):
#     pass



# # file: nuplan<REDACTED>
#
# from typing import Dict, List, Type
# import numpy as np
# import numpy.typing as npt
# import torch
#
# from nuplan.common.actor_state.ego_state import EgoState
# from nuplan.common.actor_state.state_representation import (
#     Point2D,
#     StateSE2,
#     StateVector2D,
#     TimePoint,
# )
# from nuplan.common.maps.maps_datatypes import SemanticMapLayer
# from nuplan.planning.simulation.planner.abstract_planner import (
#     AbstractPlanner,
#     PlannerInitialization,
#     PlannerInput,
# )
# from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
# from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
# from nuplan.planning.training.preprocessing.feature_builders.raster_feature_builder import RasterFeatureBuilder
# from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
#
# # === your low-mem model ===
# from hybridDDPG import ActorWithResNet
#
#
# class HybridDDPGPlanner(AbstractPlanner):
#     """
#     Planner that runs the low-mem ActorWithResNet to produce a horizon of (accel, steer) actions,
#     then integrates a simple kinematic bicycle model to return a trajectory.
#     """
#
#     def __init__(self, model_path: str, use_gpu: bool = True, max_lanes: int = 50) -> None:
#         # preferences / config
#         self._prefer_gpu = use_gpu
#         self._device = torch.device("cpu")
#         self._max_lanes = max_lanes
#
#         # Build model on CPU so Ray can (de)serialize cleanly
#         self._model = ActorWithResNet().cpu()
#         state = torch.load(model_path, map_location=torch.device("cpu"))
#         # strict=False tolerates small key diffs from training (e.g., amp<REDACTED>
#         self._model.load_state_dict(state, strict=False)
#         self._model.eval()
#
#         # Raster features — MATCH your training (160x160, 4ch)
#         self.raster_builder = RasterFeatureBuilder(
#             map_features={"LANE": 1},
#             num_input_channels=4,
#             target_width=160,
#             target_height=160,
#             target_pixel_size=0.2,
#             ego_width=2.3,
#             ego_front_length=4.0,
#             ego_rear_length=1.0,
#             ego_longitudinal_offset=0.25,
#             baseline_path_thickness=1,
#         )
#
#         # will be set in initialize()
#         self._initialization: PlannerInitialization
#
#     # -------- AbstractPlanner API --------
#
#     def initialize(self, initialization: PlannerInitialization) -> None:
#         self._initialization = initialization
#         if self._prefer_gpu and torch.cuda.is_available():
#             self._device = torch.device("cuda:0")
#         else:
#             self._device = torch.device("cpu")
#
#         # keep BN frozen like training; channels_last helps memory
#         self._model.to(self._device)
#         backbone = getattr(self._model, "backbone", None)
#         if backbone is not None:
#             backbone.eval()
#         self._model.to(memory_format=torch.channels_last)
#
#     def name(self) -> str:
#         return "hybrid_ddpg_lowmem"
#
#     def observation_type(self) -> Type[Observation]:
#         return DetectionsTracks
#
#     # -------- Main step --------
#
#     def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
#         """
#         One planning step:
#           1) Build raster & vector-map features.
#           2) Run actor -> actions [H,2].
#           3) Integrate kinematics to get future ego states.
#           4) Return InterpolatedTrajectory anchored at current ego.
#         """
#         ego_state: EgoState = current_input.history.ego_states[-1]
#
#         # --- Raster features (handle signature difference across nuPlan versions)
#         def _get_raster_feature():
#             # Correct order for your build: (current_input, initialization)
#             feat = self.raster_builder.get_features_from_simulation(current_input, self._initialization)
#             return getattr(feat, "data", feat)
#
#
#         raster = _get_raster_feature()  # (H,W,C)
#         if raster.ndim == 2:
#             raster = np.expand_dims(raster, axis=-1)  # (H,W,1)
#
#         raster_tensor = (
#             torch.as_tensor(raster, dtype=torch.float32)
#             .permute(2, 0, 1)              # (C,H,W)
#             .unsqueeze(0)                  # (1,C,H,W)
#             .to(self._device)
#             .to(memory_format=torch.channels_last)
#         )
#
#         # --- Vector map from map_api in initialization (with safe fallback)
#         vmap_np = self._extract_vector_map(current_input, ego_state, self._max_lanes)
#         vmap = self._tensorize_vector_map(vmap_np, self._device)
#
#         # --- Policy forward
#         with torch.no_grad(), torch.cuda.amp.autocast(enabled=(self._device.type == "cuda")):
#             actions = self._model(raster_tensor, vmap)  # (1,12,2)
#         actions = actions.squeeze(0).detach().cpu().numpy().astype(np.float32)  # (12,2)
#
#         # --- dt from history (fallback 0.1 s)
#         dt = self._get_dt_from_history(current_input)
#
#         # --- Kinematic rollout
#         future_states = self._rollout_kinematic(ego_state, actions, timestep=dt)
#
#         # prepend current ego so consumer time queries are covered
#         traj_states = [ego_state] + future_states
#         return InterpolatedTrajectory(traj_states)
#
#     # -------- Helpers --------
#
#     def _extract_vector_map(
#         self, planner_input: PlannerInput, ego_state: EgoState, max_lanes: int
#     ) -> Dict[str, np.ndarray]:
#         """
#         Minimal lane feature set matching the model:
#           - lane_features: [N,2] unit direction of lane baseline
#           - lane_meta:     [N,6] zeros (placeholder)
#           - lane_centers:  [N,2] midpoint of baseline endpoints
#           - ego_position:  [2]
#         """
#         # Prefer map_api from initialization
#         map_api = getattr(self._initialization, "map_api", None)
#
#         # Fallbacks in case your environment exposes it differently
#         if map_api is None:
#             scenario = getattr(planner_input, "scenario", None) or getattr(planner_input.history, "scenario", None)
#             if scenario is not None and hasattr(scenario, "map_api"):
#                 map_api = scenario.map_api
#
#         # If still None, return safe stub so model still runs
#         if map_api is None:
#             ego_xy = np.array([ego_state.rear_axle.x, ego_state.rear_axle.y], dtype=np.float32)
#             return {
#                 "lane_features": np.zeros((1, 2), dtype=np.float32),
#                 "lane_meta": np.zeros((1, 6), dtype=np.float32),
#                 "lane_centers": ego_xy.reshape(1, 2),
#                 "ego_position": ego_xy,
#             }
#
#         ego_pos = Point2D(ego_state.rear_axle.x, ego_state.rear_axle.y)
#         nearby = map_api.get_proximal_map_objects(point=ego_pos, radius=100.0, layers=[SemanticMapLayer.LANE])
#         lanes = nearby.get(SemanticMapLayer.LANE, [])
#
#         lane_features: List[np.ndarray] = []
#         lane_meta: List[np.ndarray] = []
#         lane_centers: List[np.ndarray] = []
#
#         for lane in lanes[:max_lanes]:
#             path = lane.baseline_path.discrete_path
#             if len(path) < 2:
#                 continue
#             start, end = path[0].point, path[-1].point
#             center = np.array([(start.x + end.x) * 0.5, (start.y + end.y) * 0.5], dtype=np.float32)
#             direction = np.array([end.x - start.x, end.y - start.y], dtype=np.float32)
#             norm = float(np.linalg.norm(direction)) + 1e-6
#             direction <REDACTED> norm
#             lane_features.append(direction)                   # [2]
#             lane_centers.append(center)                       # [2]
#             lane_meta.append(np.zeros(6, dtype=np.float32))   # [6] placeholder
#
#         # Ensure at least one lane row
#         if not lane_features:
#             ego_xy = np.array([ego_state.rear_axle.x, ego_state.rear_axle.y], dtype=np.float32)
#             lane_features = [np.zeros((2,), dtype=np.float32)]
#             lane_centers = [ego_xy]
#             lane_meta = [np.zeros((6,), dtype=np.float32)]
#
#         return {
#             "lane_features": np.asarray(lane_features, dtype=np.float32),
#             "lane_meta": np.asarray(lane_meta, dtype=np.float32),
#             "lane_centers": np.asarray(lane_centers, dtype=np.float32),
#             "ego_position": np.asarray([ego_state.rear_axle.x, ego_state.rear_axle.y], dtype=np.float32),
#         }
#
#     def _tensorize_vector_map(self, vmap: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
#         """
#         Convert numpy map to torch tensors on the right device with shapes the model expects.
#         """
#         out: Dict[str, torch.Tensor] = {}
#         for k, arr in vmap.items():
#             t = torch.as_tensor(arr, dtype=torch.float32, device=device)
#             if k == "ego_position" and t.dim() == 1:
#                 t = t.unsqueeze(0)  # [1,2] for attention
#             # Remove accidental extra leading dims (defensive)
#             while t.dim() > 2 and k != "ego_position":
#                 t = t.squeeze(0)
#             out[k] = t
#         return out
#
#     def _get_dt_from_history(self, current_input: PlannerInput) -> float:
#         # Try exact timestamps
#         if len(current_input.history.ego_states) >= 2:
#             s0 = current_input.history.ego_states[-2]
#             s1 = current_input.history.ego_states[-1]
#             dt = (s1.time_point.time_us - s0.time_point.time_us) / 1e6
#             if dt > 1e-4:
#                 return float(dt)
#         # Try sample_interval if provided
#         sample_interval = getattr(current_input.history, "sample_interval", None)
#         if getattr(sample_interval, "time_s", None) is not None:
#             return float(sample_interval.time_s)
#         # Fallback
#         return 0.1
#
#     def _rollout_kinematic(
#         self,
#         initial_state: EgoState,
#         controls: npt.NDArray[np.float32],   # [T,2] accel, steer (normalized to physical bounds in code)
#         timestep: float = 0.1,
#     ) -> List[EgoState]:
#         """
#         Simple kinematic bicycle integration from rear axle.
#         Input controls are assumed in [-1,1]; we scale to physical limits.
#         """
#         vp = initial_state.car_footprint.vehicle_parameters
#         wheelbase = max(vp.wheel_base, 1e-3)
#
#         # reasonable physical bounds
#         MAX_SPEED = 20.0        # m<REDACTED>
#         MAX_ACCEL = 3.0         # m<REDACTED>
#         MIN_ACCEL = -4.0        # m<REDACTED>
#         MAX_STEER = getattr(vp, "tire_max_steering_angle", 0.6)  # ~34 deg if unknown
#
#         state = initial_state
#         traj: List[EgoState] = []
#
#         for i in range(controls.shape[0]):
#             a_raw = float(controls[i, 0])
#             d_raw = float(controls[i, 1])
#
#             accel = float(np.clip(a_raw, -1.0, 1.0)) * (MAX_ACCEL if a_raw >= 0 else -MIN_ACCEL)
#             accel = np.clip(accel, MIN_ACCEL, MAX_ACCEL)
#             steering = float(np.clip(d_raw, -1.0, 1.0)) * MAX_STEER
#
#             vx = state.dynamic_car_state.rear_axle_velocity_2d.x
#             vy = state.dynamic_car_state.rear_axle_velocity_2d.y
#             speed = float(np.hypot(vx, vy))
#
#             yaw = state.rear_axle.heading
#             yaw_rate = (speed * np.tan(steering)) / wheelbase
#
#             new_yaw = yaw + yaw_rate * timestep
#             new_speed = float(np.clip(speed + accel * timestep, 0.0, MAX_SPEED))
#             new_x = state.rear_axle.x + new_speed * np.cos(new_yaw) * timestep
#             new_y = state.rear_axle.y + new_speed * np.sin(new_yaw) * timestep
#
#             new_vx = new_speed * np.cos(new_yaw)
#             new_vy = new_speed * np.sin(new_yaw)
#
#             new_state = EgoState.build_from_rear_axle(
#                 rear_axle_pose=StateSE2(new_x, new_y, new_yaw),
#                 rear_axle_velocity_2d=StateVector2D(new_vx, new_vy),
#                 rear_axle_acceleration_2d=StateVector2D(accel * np.cos(new_yaw), accel * np.sin(new_yaw)),
#                 tire_steering_angle=steering,
#                 time_point=TimePoint(state.time_point.time_us + int(timestep * 1e6)),
#                 vehicle_parameters=vp,
#                 angular_vel=yaw_rate,
#                 angular_accel=0.0,
#                 tire_steering_rate=0.0,
#             )
#             traj.append(new_state)
#             state = new_state
#
#         return traj
