# hybrid_ddpg_lowmem_v2.py
import os, random, logging
from datetime import datetime
from pathlib import Path
from collections import deque
from typing import List, Dict

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

# ===== nuPlan imports =====
from nuplan.common.actor_state.state_representation import Point2D, StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
from nuplan.planning.training.preprocessing.feature_builders.raster_feature_builder import RasterFeatureBuilder
from nuplan.planning.utils.multithreading.worker_ray import RayDistributed

# ===== device & perf tweaks =====
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
print(f"Using device: {device}")

# ---------------------------------------------------------
# Lightweight ResNet backbone (default: ResNet18) -> 256-d
# ---------------------------------------------------------
import torchvision.models as tvm

class ResNetBackbone(nn.Module):
    def __init__(self, in_channels=4, out_dim=256, freeze=True, arch="resnet18"):
        super().__init__()
        if arch == "resnet18":
            rn = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
            feat_dim = 512
        elif arch == "resnet50":
            rn = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
            feat_dim = 2048
        else:
            raise ValueError("arch must be 'resnet18' or 'resnet50'.")

        # first conv to 4 channels
        w3 = rn.conv1.weight.data
        rn.conv1 = nn.Conv2d(in_channels, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            rn.conv1.weight[:, :3] = w3
            rn.conv1.weight[:, 3:] = w3.mean(dim=1, keepdim=True)

        self.body = nn.Sequential(
            rn.conv1, rn.bn1, rn.relu, rn.maxpool,
            rn.layer1, rn.layer2, rn.layer3, rn.layer4,
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.proj = nn.Linear(feat_dim, out_dim)

        if freeze:
            for p in self.body.parameters(): p.requires_grad = False
            for m in self.body.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
                    for p in m.parameters(): p.requires_grad = False

    def forward(self, x):
        f = self.body(x).flatten(1)
        return self.proj(f)

# ---------------------------------------------------------
# Graph attention & map fusion
# ---------------------------------------------------------
class GraphAttention(nn.Module):
    def __init__(self, src_feature_len, dst_feature_len, dist_threshold):
        super().__init__()
        self.dist_threshold = dist_threshold
        self.src_encoder = nn.Sequential(nn.Linear(src_feature_len, dst_feature_len), nn.ReLU())
        self.dst_encoder = nn.Sequential(nn.Linear(dst_feature_len, dst_feature_len), nn.ReLU())
        self.edge_dist_encoder = nn.Sequential(nn.Linear(2, dst_feature_len), nn.ReLU())
        self.edge_encoder = nn.Sequential(
            nn.Linear(dst_feature_len * 3, dst_feature_len), nn.ReLU(),
            nn.Linear(dst_feature_len, dst_feature_len),
        )
        self.dst_feature_norm = nn.LayerNorm(dst_feature_len)
        self.output_linear = nn.Linear(dst_feature_len, dst_feature_len)

    def forward(self, src_node_features, src_node_pos, dst_node_features, dst_node_pos):
        if src_node_pos.dim() == 1: src_node_pos = src_node_pos.unsqueeze(0)
        if dst_node_pos.dim() == 1: dst_node_pos = dst_node_pos.unsqueeze(0)

        src_dst_dist = (src_node_pos.unsqueeze(1) - dst_node_pos.unsqueeze(0)).norm(dim=-1)
        mask = src_dst_dist <= self.dist_threshold
        edge_src_idx, edge_dst_idx = mask.nonzero(as_tuple=True)
        if edge_src_idx.numel() == 0:
            return dst_node_features

        if src_node_features.dim() == 3:
            src_node_features = src_node_features.squeeze(0)

        src_encoded = self.src_encoder(src_node_features)
        dst_encoded = self.dst_encoder(dst_node_features)
        edge_src_feats = src_encoded[edge_src_idx]
        edge_dst_feats = dst_encoded[edge_dst_idx]
        edge_dist = self.edge_dist_encoder(src_node_pos[edge_src_idx] - dst_node_pos[edge_dst_idx])
        edge_input = torch.cat([edge_src_feats, edge_dist, edge_dst_feats], dim=-1)
        edge_output = self.edge_encoder(edge_input)

        dst_output = dst_encoded.clone()
        dst_output.index_add_(0, edge_dst_idx.to(dst_output.device), edge_output)
        dst_output = self.dst_feature_norm(dst_output)
        dst_output = F.relu(dst_output)
        dst_output = self.output_linear(dst_output)
        return F.relu(dst_output + dst_node_features)

class Actor2LaneAttention(nn.Module):
    def __init__(self, actor_feature_len, lane_feature_len, lane_meta_len, num_layers, dist_threshold_m):
        super().__init__()
        self.lane_feature_proj = nn.Sequential(nn.Linear(2, lane_feature_len), nn.ReLU())
        self.lane_meta_encoder = nn.Sequential(
            nn.Linear(lane_feature_len + lane_meta_len, lane_feature_len), nn.ReLU(),
            nn.Linear(lane_feature_len, lane_feature_len),
        )
        self.layers = nn.ModuleList([
            GraphAttention(actor_feature_len, lane_feature_len, dist_threshold_m) for _ in range(num_layers)
        ])

    def forward(self, actor_features, actor_centers, lane_features, lane_meta, lane_centers):
        if lane_features.dim() == 3: lane_features = lane_features.squeeze(0)
        if lane_centers.dim() == 3: lane_centers = lane_centers.squeeze(0)
        if lane_meta.dim() == 3:    lane_meta    = lane_meta.squeeze(0)

        lane_features = self.lane_feature_proj(lane_features)
        lane_features = self.lane_meta_encoder(torch.cat([lane_features, lane_meta], dim=-1))
        for layer in self.layers:
            lane_features = layer(
                src_node_features=actor_features,
                src_node_pos=actor_centers,
                dst_node_features=lane_features,
                dst_node_pos=lane_centers
            )
        return lane_features.unsqueeze(0)

# ---------------------------------------------------------
# Actor<REDACTED> (actor outputs *raw* controls; we scale later)
# ---------------------------------------------------------
class ActorWithResNet(nn.Module):
    def __init__(self, input_channels=4, hidden_dim=256, arch="resnet18"):
        super().__init__()
        self.backbone = ResNetBackbone(in_channels=input_channels, out_dim=256, freeze=True, arch=arch)
        self.map_attention = Actor2LaneAttention(256, 256, 6, num_layers=2, dist_threshold_m=50.0)
        self.control_head = nn.Linear(256 + 256, 24)  # -> [B,12,2] raw

    def forward(self, raster, vector_map: Dict[str, torch.Tensor]):
        visual_features = self.backbone(raster)
        lane_context = self.map_attention(
            actor_features=visual_features,
            actor_centers=vector_map['ego_position'],
            lane_features=vector_map['lane_features'],
            lane_meta=vector_map['lane_meta'],
            lane_centers=vector_map['lane_centers']
        ).mean(dim=1, keepdim=True).squeeze(1)
        fused = torch.cat([visual_features, lane_context], dim=1)
        return self.control_head(fused).view(-1, 12, 2)  # RAW (unbounded)

class CriticWithResNet(nn.Module):
    def __init__(self, input_channels=4, hidden_dim=256, arch="resnet18"):
        super().__init__()
        self.backbone = ResNetBackbone(in_channels=input_channels, out_dim=256, freeze=True, arch=arch)
        self.map_attention = Actor2LaneAttention(256, 256, 6, num_layers=2, dist_threshold_m=50.0)
        self.q_head = nn.Sequential(
            nn.Linear(256 + 256 + 24, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, raster, vector_map: Dict[str, torch.Tensor], action):
        visual_features = self.backbone(raster)
        lane_context = self.map_attention(
            actor_features=visual_features,
            actor_centers=vector_map['ego_position'],
            lane_features=vector_map['lane_features'],
            lane_meta=vector_map['lane_meta'],
            lane_centers=vector_map['lane_centers']
        ).mean(dim=1)
        if action.ndim == 1:
            action_flat = action.unsqueeze(0)
        else:
            action_flat = action.view(action.size(0), -1)
        fused = torch.cat([visual_features, lane_context, action_flat], dim=1)
        return self.q_head(fused)

# ---------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------
class HybridReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    def add(self, state, vector_map, action, reward, next_state, next_vector_map):
        self.buffer.append((state, vector_map, action, reward, next_state, next_vector_map))
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, vector_maps, actions, rewards, next_states, next_vector_maps = zip(*batch)
        return (
            np.stack(states), list(vector_maps), np.stack(actions), np.array(rewards),
            np.stack(next_states), list(next_vector_maps)
        )
    def __len__(self):
        return len(self.buffer)

# ---------------------------------------------------------
# Logging
# ---------------------------------------------------------
def setup_logger(log_dir: Path) -> logging.Logger:
    logger = logging.getLogger("hybrid_ddpg_lowmem")
    logger.setLevel(logging.INFO); logger.handlers.clear()
    fh = logging.FileHandler(log_dir / "train.log"); fh.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh.setFormatter(fmt); logger.addHandler(fh)
    logging.getLogger("ray").setLevel(logging.WARNING)
    return logger

# ---------------------------------------------------------
# Vector-map utils
# ---------------------------------------------------------
def extract_vector_map(scenario, ego_state, max_lanes=50):
    map_api = scenario.map_api
    ego_position = Point2D(ego_state.rear_axle.x, ego_state.rear_axle.y)
    nearby = map_api.get_proximal_map_objects(point=ego_position, radius=100.0, layers=[SemanticMapLayer.LANE])
    lanes = nearby.get(SemanticMapLayer.LANE, [])
    lane_features, lane_meta, lane_centers = [], [], []
    for lane in lanes[:max_lanes]:
        path = lane.baseline_path.discrete_path
        if len(path) < 2: continue
        start = path[0].point; end = path[-1].point
        center = np.array([(start.x + end.x) / 2, (start.y + end.y) / 2], dtype=np.float32)
        direction = np.array([end.x - start.x, end.y - start.y], dtype=np.float32)
        direction_norm = direction / (np.linalg.norm(direction) + 1e-5)
        lane_features.append(direction_norm)              # [2] unit tangent
        lane_meta.append(np.zeros(6, dtype=np.float32))   # placeholder
        lane_centers.append(center)                       # [2]
    return {
        'lane_features': np.array(lane_features, dtype=np.float32),
        'lane_meta': np.array(lane_meta, dtype=np.float32),
        'lane_centers': np.array(lane_centers, dtype=np.float32),
        'ego_position': np.array([ego_state.rear_axle.x, ego_state.rear_axle.y], dtype=np.float32),
    }

def clean_vector_map(vmap: dict) -> dict:
    cleaned = {}
    for k, val in vmap.items():
        tensor = torch.tensor(val, dtype=torch.float32)
        while tensor.dim() > 2: tensor = tensor.squeeze(0)
        cleaned[k] = tensor.to(device)
    return cleaned

# ---------------------------------------------------------
# Dynamics helpers
# ---------------------------------------------------------
def fd_wrap_angle(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi

def compute_expert_controls_from_ego_seq(egos, dt: float, wheelbase: float, horizon: int):
    T = min(horizon, len(egos) - 1)
    out = np.zeros((T, 2), dtype=np.float32)
    for t in range(T):
        e0, e1 = egos[t], egos[t+1]
        v0 = np.hypot(e0.dynamic_car_state.rear_axle_velocity_2d.x,
                      e0.dynamic_car_state.rear_axle_velocity_2d.y)
        v1 = np.hypot(e1.dynamic_car_state.rear_axle_velocity_2d.x,
                      e1.dynamic_car_state.rear_axle_velocity_2d.y)
        a = (v1 - v0) / max(1e-3, dt)
        dpsi = fd_wrap_angle(e1.rear_axle.heading - e0.rear_axle.heading)
        yaw_rate = dpsi / max(1e-3, dt)
        steer = 0.0 if v0 < 1e-2 else np.arctan((yaw_rate * wheelbase) / max(1e-3, v0))
        out[t] = [a, steer]
    return out

def rollout_kinematic(initial_state: EgoState, controls: npt.NDArray[np.float32], timestep=0.5) -> List[EgoState]:
    vehicle_parameters = initial_state.car_footprint.vehicle_parameters
    wheelbase = vehicle_parameters.wheel_base
    state = initial_state; traj = []
    for i in range(controls.shape[0]):
        accel = float(controls[i, 0]); steering = float(controls[i, 1])
        vel = np.hypot(state.dynamic_car_state.rear_axle_velocity_2d.x,
                       state.dynamic_car_state.rear_axle_velocity_2d.y)
        yaw_rate = vel * np.tan(steering) / wheelbase
        new_yaw = state.rear_axle.heading + yaw_rate * timestep
        new_x = state.rear_axle.x + vel * np.cos(state.rear_axle.heading) * timestep
        new_y = state.rear_axle.y + vel * np.sin(state.rear_axle.heading) * timestep
        new_vel = max(0.0, vel + accel * timestep)
        new_vel_x = new_vel * np.cos(new_yaw); new_vel_y = new_vel * np.sin(new_yaw)
        new_state = EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(new_x, new_y, new_yaw),
            rear_axle_velocity_2d=StateVector2D(new_vel_x, new_vel_y),
            rear_axle_acceleration_2d=StateVector2D(accel * np.cos(new_yaw), accel * np.sin(new_yaw)),
            tire_steering_angle=steering,
            time_point=TimePoint(state.time_point.time_us + int(timestep * 1e6)),
            vehicle_parameters=vehicle_parameters,
            angular_vel=yaw_rate, angular_accel=0.0, tire_steering_rate=0.0,
        )
        traj.append(new_state); state = new_state
    return traj

# ---------------------------------------------------------
# Action scaling, clamping, smoothing
# ---------------------------------------------------------
A_MAX = 3.0           # m<REDACTED>
DELTA_MAX = 0.35      # rad (~20 deg)
STEER_SMOOTH = 0.6    # EMA factor (higher = smoother)

def scale_controls(raw_controls: torch.Tensor) -> torch.Tensor:
    # raw_controls: [B,12,2], unbounded -> scale via tanh
    out = torch.tanh(raw_controls)
    accel = out[..., 0].clamp(-1, 1) * A_MAX
    steer = out[..., 1].clamp(-1, 1) * DELTA_MAX
    return torch.stack([accel, steer], dim=-1)

def smooth_controls(prev: torch.Tensor, cur: torch.Tensor) -> torch.Tensor:
    # EMA on steering channel only to prevent zig-zag
    if prev is None: return cur
    out = cur.clone()
    out[..., 1] = STEER_SMOOTH * prev[..., 1] + (1.0 - STEER_SMOOTH) * cur[..., 1]
    out[..., 1] = out[..., 1].clamp(-DELTA_MAX, DELTA_MAX)
    return out

# ---------------------------------------------------------
# Reward (augmented to prevent spinning)
# ---------------------------------------------------------
def compute_enhanced_reward(ego_state, predicted_state, tracked_objects, lane_centers, lane_dirs):
    disp = np.array([predicted_state.rear_axle.x - ego_state.rear_axle.x,
                     predicted_state.rear_axle.y - ego_state.rear_axle.y], dtype=np.float32)
    forward = np.array([np.cos(ego_state.rear_axle.heading),
                        np.sin(ego_state.rear_axle.heading)], dtype=np.float32)
    progress = float(np.dot(disp, forward))
    progress_reward = np.tanh(progress * 0.5)

    lateral_dev = float(abs(np.cross(disp, forward)))
    lateral_penalty = 0.8 * np.tanh(lateral_dev)

    lane_penalty = 0.0
    heading_lane_pen = 0.0
    if lane_centers.size > 0:
        pos = np.array([predicted_state.rear_axle.x, predicted_state.rear_axle.y], dtype=np.float32)
        dists = np.linalg.norm(pos - lane_centers, axis=1)
        k = int(np.argmin(dists))
        min_lane_dist = float(dists[k])
        lane_penalty = 0.6 * np.tanh(min_lane_dist)

        lane_dir = lane_dirs[k] / (np.linalg.norm(lane_dirs[k]) + 1e-6)
        ego_heading_vec = np.array([np.cos(predicted_state.rear_axle.heading),
                                    np.sin(predicted_state.rear_axle.heading)], dtype=np.float32)
        cos_err = float(np.clip(np.dot(lane_dir, ego_heading_vec), -1.0, 1.0))
        # penalize misalignment (0 if aligned, 1 if opposite)
        heading_lane_pen = 0.5 * (1.0 - cos_err)

    min_distance = float('inf')
    for obj in tracked_objects.tracked_objects:
        if obj.tracked_object_type in (TrackedObjectType.VEHICLE, TrackedObjectType.PEDESTRIAN):
            d = float(np.hypot(obj.center.x - predicted_state.rear_axle.x,
                               obj.center.y - predicted_state.rear_axle.y))
            min_distance = min(min_distance, d)
    collision_penalty = 0.0
    safety_margin = 2.0
    if min_distance < safety_margin:
        collision_penalty = -3.0 * (1.0 - min_distance / safety_margin)

    speed = float(np.hypot(predicted_state.dynamic_car_state.rear_axle_velocity_2d.x,
                           predicted_state.dynamic_car_state.rear_axle_velocity_2d.y))
    speed_limit_soft = 13.9  # ~50 km<REDACTED>
    speed_penalty = 0.4 * np.tanh(max(0.0, speed - speed_limit_soft) / 5.0)
    yaw_penalty = 0.15 * np.tanh(abs(predicted_state.dynamic_car_state.angular_velocity))

    # extra regularizers to prevent circles
    steer_mag_pen = 0.1 * np.tanh(abs(predicted_state.tire_steering_angle) / DELTA_MAX)
    return float(2.0 * progress_reward - lateral_penalty - lane_penalty
                 + collision_penalty - speed_penalty - yaw_penalty - heading_lane_pen - steer_mag_pen)

# ---------------------------------------------------------
# Expert utilities for supervised aux loss
# ---------------------------------------------------------
def get_expert_trajectory(scenario, start_idx: int, horizon: int = 12):
    T = min(horizon, scenario.get_number_of_iterations() - (start_idx + 1))
    traj = []
    for j in range(start_idx + 1, start_idx + 1 + T):
        ego = scenario.get_ego_state_at_iteration(j)
        speed = np.hypot(ego.dynamic_car_state.rear_axle_velocity_2d.x,
                         ego.dynamic_car_state.rear_axle_velocity_2d.y)
        traj.append([ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading, speed])
    return np.asarray(traj, dtype=np.float32)

def states_to_xyhs(states: List[EgoState]) -> np.ndarray:
    out = []
    for s in states:
        speed = np.hypot(s.dynamic_car_state.rear_axle_velocity_2d.x,
                         s.dynamic_car_state.rear_axle_velocity_2d.y)
        out.append([s.rear_axle.x, s.rear_axle.y, s.rear_axle.heading, speed])
    return np.asarray(out, dtype=np.float32)

def supervised_loss(pred_xyhs: torch.Tensor, expert_xyhs: torch.Tensor,
                    w_pos=1.0, w_heading=0.7, w_speed=0.3):
    B, Tp, _ = pred_xyhs.shape
    Te = expert_xyhs.shape[1]
    if Tp != Te:
        if Tp < Te:
            pad = torch.zeros((B, Te - Tp, 4), device=pred_xyhs.device, dtype=pred_xyhs.dtype)
            pred_xyhs = torch.cat([pred_xyhs, pad], dim=1)
        else:
            pred_xyhs = pred_xyhs[:, :Te]
    pos_loss = F.mse_loss(pred_xyhs[..., :2], expert_xyhs[..., :2])
    head_loss = F.mse_loss(pred_xyhs[..., 2], expert_xyhs[..., 2])
    spd_loss = F.mse_loss(pred_xyhs[..., 3], expert_xyhs[..., 3])
    return w_pos * pos_loss + w_heading * head_loss + w_speed * spd_loss

# ---------------------------------------------------------
# Supervised pretraining
# ---------------------------------------------------------
def pretrain_actor_supervised(actor: nn.Module,
                              optimizer: torch.optim.Optimizer,
                              scenarios,
                              raster_builder: RasterFeatureBuilder,
                              logger: logging.Logger,
                              epochs: int = 6,      # ↑ more supervision
                              horizon: int = 12,
                              dt: float = 0.5):
    actor.train()
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    for ep in range(epochs):
        running = []
        for scenario in tqdm(scenarios, desc=f"[Supervised] Epoch {ep+1}<REDACTED>
            num_iter = scenario.get_number_of_iterations()
            rasters, vmaps, egos = [], [], []

            for i in range(num_iter):
                raster = raster_builder.get_features_from_scenario(scenario).data
                if raster.ndim == 2: raster = np.expand_dims(raster, axis=-1)
                rasters.append(raster)
                ego_s = scenario.get_ego_state_at_iteration(i)
                egos.append(ego_s)
                vmaps.append(extract_vector_map(scenario, ego_s))

            wheelbase = egos[0].car_footprint.vehicle_parameters.wheel_base
            max_steps = max(0, min(30, num_iter - 1))  # a little more coverage

            for i in range(max_steps):
                expert_ctrl_np = compute_expert_controls_from_ego_seq(
                    egos[i:i + horizon + 1], dt=dt, wheelbase=wheelbase, horizon=horizon
                )
                if expert_ctrl_np.shape[0] == 0: continue

                state = torch.tensor(rasters[i], dtype=torch.float32).permute(2,0,1).unsqueeze(0).to(device)
                state = state.to(memory_format=torch.channels_last)
                vmap = clean_vector_map(vmaps[i])
                expert_ctrl = torch.tensor(expert_ctrl_np, dtype=torch.float32, device=device).unsqueeze(0)  # [1,T,2]

                with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                    raw = actor(state, vmap)                 # [1,12,2] raw
                    pred_ctrl = scale_controls(raw)          # scaled
                    T = expert_ctrl.shape[1]
                    loss_sup = F.mse_loss(pred_ctrl[:, :T, :], expert_ctrl)

                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss_sup).backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                scaler.step(optimizer); scaler.update()
                running.append(float(loss_sup.item()))

                if (len(running) % 50) == 0:
                    logger.info(f"[SUP] step={len(running)} loss={np.mean(running[-50:]):.4f} "
                                f"pred_ctrl∈[{pred_ctrl.min().item():.2f},{pred_ctrl.max().item():.2f}]")

        if running:
            logger.info(f"[SUP] Epoch {ep+1}: mean_loss={np.mean(running):.4f}")

# ---------------------------------------------------------
# Main training (more epochs, balanced hybrid)
# ---------------------------------------------------------
def train_ddpg_hybrid_lowmem():
    base_dir = Path.home() / "nuplan"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = base_dir / "exp<REDACTED> / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir)
    logger.info(f"Saving outputs to: {out_dir}")

    # Hyperparams
    buffer_capacity = 30000
    batch_size = 64
    gamma = 0.99
    tau = 0.005
    rl_epochs = 80         # ↑ longer RL
    pretrain_epochs = 6    # ↑ stronger supervision
    exploration_noise_a = 0.15    # accel noise
    exploration_noise_s = 0.05    # steer noise (smaller)
    noise_decay = 0.997
    horizon = 12

    torch.set_float32_matmul_precision('high')

    # Models
    actor = ActorWithResNet().to(device)
    critic = CriticWithResNet().to(device)
    target_actor = ActorWithResNet().to(device)
    target_critic = CriticWithResNet().to(device)
    target_actor.load_state_dict(actor.state_dict())
    target_critic.load_state_dict(critic.state_dict())

    actor.backbone.eval(); critic.backbone.eval()
    actor.to(memory_format=torch.channels_last)
    critic.to(memory_format=torch.channels_last)

    # Optims + AMP scalers
    actor_opt = torch.optim.Adam(actor.parameters(), lr=4e-4, weight_decay=1e-4)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3, weight_decay=1e-4)
    scaler_actor = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    scaler_critic = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    # Replay
    replay = HybridReplayBuffer(buffer_capacity)

    # Scenarios
    scenario_builder = NuPlanScenarioBuilder(
        data_root=str(base_dir / "dataset"),
        sensor_root=base_dir / "dataset<REDACTED>
        map_root=str(base_dir / "dataset<REDACTED>
        map_version="nuplan-maps-v1.0",
        db_files=[str(p) for p in (base_dir / "dataset<REDACTED>
        verbose=False,
    )
    scenario_filter = ScenarioFilter(
        scenario_types=["changing_lane_to_right","changing_lane_to_left","changing_lane",
                        "following_lane_with_lead","following_lane_without_lead"],
        scenario_tokens=None, log_names=None, map_names=None, num_scenarios_per_type=None,
        limit_total_scenarios=.1, timestamp_threshold_s=None,
        ego_displacement_minimum_m=None, ego_start_speed_threshold=None, ego_stop_speed_threshold=None,
        speed_noise_tolerance=None, expand_scenarios=False, remove_invalid_goals=False, shuffle=True
    )
    worker = RayDistributed(debug_mode=False, log_to_driver=True, output_dir=str(out_dir), logs_subdir="ray_logs")
    scenarios = scenario_builder.get_scenarios(scenario_filter, worker)

    # Features (smaller raster 160×160)
    raster_builder = RasterFeatureBuilder(
        map_features={"LANE": 1},
        num_input_channels=4,
        target_width=160, target_height=160, target_pixel_size=0.2,
        ego_width=2.3, ego_front_length=4.0, ego_rear_length=1.0,
        ego_longitudinal_offset=0.25, baseline_path_thickness=1,
    )

    # -------- Supervised warmup --------
    logger.info("Starting supervised pretraining...")
    pretrain_actor_supervised(actor, actor_opt, scenarios, raster_builder, logger,
                              epochs=pretrain_epochs, horizon=horizon)
    target_actor.load_state_dict(actor.state_dict())
    target_critic.load_state_dict(critic.state_dict())

    # -------- RL with auxiliary imitation --------
    logger.info("Starting RL with auxiliary imitation (low-mem)...")
    aux_lambda = 1.2    # ↑ stronger imitation to stop spinning
    prev_ctrl_for_smooth = None

    for epoch in range(rl_epochs):
        epoch_reward, epoch_steps = 0.0, 0
        for scenario in tqdm(scenarios, desc=f"[RL] Epoch {epoch+1}<REDACTED>
            num_iter = scenario.get_number_of_iterations()
            rasters, vmaps, egos = [], [], []
            for i in range(num_iter):
                raster = raster_builder.get_features_from_scenario(scenario).data
                if raster.ndim == 2: raster = np.expand_dims(raster, axis=-1)
                rasters.append(raster)
                ego_s = scenario.get_ego_state_at_iteration(i)
                egos.append(ego_s)
                vmaps.append(extract_vector_map(scenario, ego_s))

            max_steps = max(0, min(30, num_iter - 1))
            prev_ctrl_for_smooth = None

            for i in range(max_steps):
                state = rasters[i]; next_state = rasters[i + 1]
                ego_state = egos[i]; vmap = vmaps[i]; next_vmap = vmaps[i + 1]

                state_t = torch.tensor(state, dtype=torch.float32).permute(2,0,1).unsqueeze(0).to(device)
                state_t = state_t.to(memory_format=torch.channels_last)
                vmap_t = clean_vector_map(vmap)

                with torch.no_grad(), torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                    raw = actor(state_t, vmap_t)
                    controls = scale_controls(raw)      # scale
                    # exploration noise (post-scale) + clamp
                    noise = torch.zeros_like(controls)
                    noise[..., 0] = torch.randn_like(controls[..., 0]) * exploration_noise_a
                    noise[..., 1] = torch.randn_like(controls[..., 1]) * exploration_noise_s
                    noisy_controls = (controls + noise)
                    noisy_controls[..., 0] = noisy_controls[..., 0].clamp(-A_MAX, A_MAX)
                    noisy_controls[..., 1] = noisy_controls[..., 1].clamp(-DELTA_MAX, DELTA_MAX)
                    # smooth steering
                    noisy_controls = smooth_controls(prev_ctrl_for_smooth, noisy_controls)
                    prev_ctrl_for_smooth = noisy_controls

                controls_np = noisy_controls.detach().cpu().numpy().squeeze(0)  # [12,2]
                traj = rollout_kinematic(ego_state, controls_np, timestep=0.5)
                predicted_final = traj[-1] if traj else ego_state

                tracked_objects = scenario.get_tracked_objects_at_iteration(i + 1)
                reward = compute_enhanced_reward(
                    ego_state, predicted_final, tracked_objects,
                    vmap['lane_centers'], vmap['lane_features']
                )
                epoch_reward += reward; epoch_steps += 1

                replay.add(state, vmap, controls_np.flatten(), reward, next_state, next_vmap)

                # === Updates ===
                if len(replay) > batch_size:
                    s, vm, a, r, ns, nvm = replay.sample(batch_size)
                    s_t = torch.tensor(s, dtype=torch.float32).permute(0,3,1,2).to(device)
                    s_t = s_t.to(memory_format=torch.channels_last)
                    a_t = torch.tensor(a, dtype=torch.float32, device=device)           # [B,24] (scaled)
                    r_t = torch.tensor(r, dtype=torch.float32, device=device)           # [B]
                    ns_t = torch.tensor(ns, dtype=torch.float32).permute(0,3,1,2).to(device)
                    ns_t = ns_t.to(memory_format=torch.channels_last)
                    vm_t = [clean_vector_map(vv) for vv in vm]
                    nvm_t = [clean_vector_map(vv) for vv in nvm]

                    # ---- Target Q ----
                    with torch.no_grad(), torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                        next_actions_scaled = torch.cat([
                            scale_controls(target_actor(ns_t[i:i+1], nvm_t[i])) for i in range(batch_size)
                        ], dim=0)
                        target_q = torch.stack([
                            target_critic(ns_t[i:i+1], nvm_t[i], next_actions_scaled[i:i+1]).squeeze()
                            for i in range(batch_size)
                        ])
                        target_q = r_t + gamma * target_q

                    # ---- Critic update ----
                    critic_opt.zero_grad(set_to_none=True)
                    with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                        current_q = torch.stack([
                            critic(s_t[i:i+1], vm_t[i], a_t[i:i+1]).squeeze()
                            for i in range(batch_size)
                        ])
                        critic_loss = F.mse_loss(current_q, target_q)
                    scaler_critic.scale(critic_loss).backward()
                    scaler_critic.unscale_(critic_opt)
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    scaler_critic.step(critic_opt); scaler_critic.update()

                    # ---- Actor update + auxiliary imitation ----
                    actor_opt.zero_grad(set_to_none=True)
                    with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                        raw_actions = torch.cat([actor(s_t[i:i+1], vm_t[i]) for i in range(batch_size)], dim=0)
                        current_actions = scale_controls(raw_actions)
                        rl_term = -torch.stack([
                            critic(s_t[i:i+1], vm_t[i], current_actions[i:i+1]).mean()
                            for i in range(batch_size)
                        ]).mean()

                        # quick supervised anchor (rollout current policy)
                        expert_xyhs_np = get_expert_trajectory(scenario, min(i, len(egos)-2), horizon=horizon)
                        if expert_xyhs_np.shape[0] > 0:
                            expert_xyhs = torch.tensor(expert_xyhs_np, dtype=torch.float32, device=device).unsqueeze(0)
                            with torch.no_grad():
                                cur_pred_states = rollout_kinematic(
                                    ego_state, current_actions[0].detach().cpu().numpy(), 0.5
                                )
                            cur_pred_xyhs = torch.tensor(
                                states_to_xyhs(cur_pred_states), dtype=torch.float32, device=device
                            ).unsqueeze(0)
                            sup_term = supervised_loss(cur_pred_xyhs, expert_xyhs)
                        else:
                            sup_term = torch.tensor(0.0, device=device)

                        actor_loss = rl_term + aux_lambda * sup_term

                    scaler_actor.scale(actor_loss).backward()
                    scaler_actor.unscale_(actor_opt)
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                    scaler_actor.step(actor_opt); scaler_actor.update()

                    # ---- Soft updates ----
                    with torch.no_grad():
                        for t, s_ in zip(target_actor.parameters(), actor.parameters()):
                            t.data.lerp_(s_.data, tau)
                        for t, s_ in zip(target_critic.parameters(), critic.parameters()):
                            t.data.lerp_(s_.data, tau)

                    # ---- Logging ----
                    if epoch_steps % 50 == 0:
                        act_sample = current_actions.detach().view(-1,2).cpu().numpy()
                        clamp_rate = float((np.abs(act_sample[:,1]) >= (DELTA_MAX-1e-6)).mean())
                        logger.info(
                            f"[RL] ep={epoch+1} step={epoch_steps} R={reward:.3f} "
                            f"critic={float(critic_loss.item()):.4f} actor={float(actor_loss.item()):.4f} "
                            f"rl={float(rl_term.item()):.4f} sup={float(sup_term.item()):.4f} "
                            f"a_mean=[{act_sample[:,0].mean():.2f},{act_sample[:,1].mean():.2f}] "
                            f"a_std=[{act_sample[:,0].std():.2f},{act_sample[:,1].std():.2f}] "
                            f"steer_clamped={clamp_rate*100:.1f}%"
                        )
                    if epoch_steps % 150 == 0 and device.type == "cuda":
                        torch.cuda.empty_cache()

        exploration_noise_a *= noise_decay
        exploration_noise_s *= noise_decay
        aux_lambda = max(0.2, aux_lambda * 0.97)
        mean_reward = epoch_reward / max(1, epoch_steps)
        logger.info(f"[RL] Epoch {epoch+1}: mean_reward={mean_reward:.3f} buffer={len(replay)} "
                    f"noise_a={exploration_noise_a:.3f} noise_s={exploration_noise_s:.3f} "
                    f"aux_lambda={aux_lambda:.3f}")
        torch.save(actor.state_dict(), out_dir / f"actor_epoch{epoch+1}.pth")
        torch.save(critic.state_dict(), out_dir / f"critic_epoch{epoch+1}.pth")

    worker.shutdown()
    logger.info("Training finished.")

if __name__ == "__main__":
    # Optional: set before running python:
    # export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    train_ddpg_hybrid_lowmem()








# # hybrid_ddpg_lowmem.py
# import os
# import random
# from datetime import datetime
# from pathlib import Path
# from collections import deque
# from typing import List, Dict
#
# import logging
# import numpy as np
# import numpy.typing as npt
# import torch
# import torch.nn as nn
# import torch.nn.functional as F





# from tqdm import tqdm
#
# # ===== nuPlan imports =====
# from nuplan.common.actor_state.state_representation import Point2D, StateSE2, StateVector2D, TimePoint
# from nuplan.common.actor_state.ego_state import EgoState
# from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
# from nuplan.common.maps.maps_datatypes import SemanticMapLayer
# from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
# from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
# from nuplan.planning.training.preprocessing.feature_builders.raster_feature_builder import RasterFeatureBuilder
# from nuplan.planning.utils.multithreading.worker_ray import RayDistributed
#
# # ===== device & perf tweaks =====
# device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# torch.backends.cudnn.benchmark = True
# print(f"Using device: {device}")
#
# # ---------------------------------------------------------
# # Lightweight ResNet backbone (default: ResNet18) -> 256-d
# # ---------------------------------------------------------
# import torchvision.models as tvm
#
# class ResNetBackbone(nn.Module):
#     def __init__(self, in_channels=4, out_dim=256, freeze=True, arch="resnet18"):
#         super().__init__()
#         # Load imagenet weights
#         if arch == "resnet18":
#             rn = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
#             feat_dim = 512
#         elif arch == "resnet50":
#             rn = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
#             feat_dim = 2048
#         else:
#             raise ValueError("arch must be 'resnet18' or 'resnet50'.")
#
#         # Patch first conv to 4 channels
#         w3 = rn.conv1.weight.data  # [64,3,7,7]
#         rn.conv1 = nn.Conv2d(in_channels, 64, 7, 2, 3, bias=False)
#         with torch.no_grad():
#             rn.conv1.weight[:, :3] = w3
#             rn.conv1.weight[:, 3:] = w3.mean(dim=1, keepdim=True)
#
#         self.body = nn.Sequential(
#             rn.conv1, rn.bn1, rn.relu, rn.maxpool,
#             rn.layer1, rn.layer2, rn.layer3, rn.layer4,
#             nn.AdaptiveAvgPool2d((1, 1))
#         )
#         self.proj = nn.Linear(feat_dim, out_dim)
#
#         # Freeze everything in backbone (low memory) + freeze BN
#         if freeze:
#             for p in self.body.parameters():
#                 p.requires_grad = False
#             self.eval_bn_only()
#
#     def eval_bn_only(self):
#         for m in self.body.modules():
#             if isinstance(m, nn.BatchNorm2d):
#                 m.eval()
#                 for p in m.parameters():
#                     p.requires_grad = False
#
#     def forward(self, x):              # x: [B,4,H,W]
#         f = self.body(x).flatten(1)    # [B, feat]
#         return self.proj(f)            # [B, 256]
#
# # ---------------------------------------------------------
# # Graph attention & map fusion (same I<REDACTED> shapes as before)
# # ---------------------------------------------------------
# class GraphAttention(nn.Module):
#     def __init__(self, src_feature_len, dst_feature_len, dist_threshold):
#         super().__init__()
#         self.dist_threshold = dist_threshold
#         self.src_encoder = nn.Sequential(nn.Linear(src_feature_len, dst_feature_len), nn.ReLU())
#         self.dst_encoder = nn.Sequential(nn.Linear(dst_feature_len, dst_feature_len), nn.ReLU())
#         self.edge_dist_encoder = nn.Sequential(nn.Linear(2, dst_feature_len), nn.ReLU())
#         self.edge_encoder = nn.Sequential(
#             nn.Linear(dst_feature_len * 3, dst_feature_len),
#             nn.ReLU(),
#             nn.Linear(dst_feature_len, dst_feature_len),
#         )
#         self.dst_feature_norm = nn.LayerNorm(dst_feature_len)
#         self.output_linear = nn.Linear(dst_feature_len, dst_feature_len)
#
#     def forward(self, src_node_features, src_node_pos, dst_node_features, dst_node_pos):
#         if src_node_pos.dim() == 1:
#             src_node_pos = src_node_pos.unsqueeze(0)
#         if dst_node_pos.dim() == 1:
#             dst_node_pos = dst_node_pos.unsqueeze(0)
#
#         src_dst_dist = (src_node_pos.unsqueeze(1) - dst_node_pos.unsqueeze(0)).norm(dim=-1)
#         mask = src_dst_dist <= self.dist_threshold
#         edge_src_idx, edge_dst_idx = mask.nonzero(as_tuple=True)
#         if edge_src_idx.numel() == 0:
#             return dst_node_features
#
#         if src_node_features.dim() == 3:
#             src_node_features = src_node_features.squeeze(0)
#
#         src_encoded = self.src_encoder(src_node_features)
#         dst_encoded = self.dst_encoder(dst_node_features)
#         edge_src_feats = src_encoded[edge_src_idx]
#         edge_dst_feats = dst_encoded[edge_dst_idx]
#         edge_dist = self.edge_dist_encoder(src_node_pos[edge_src_idx] - dst_node_pos[edge_dst_idx])
#
#         edge_input = torch.cat([edge_src_feats, edge_dist, edge_dst_feats], dim=-1)
#         edge_output = self.edge_encoder(edge_input)
#
#         dst_output = dst_encoded.clone()
#         dst_output.index_add_(0, edge_dst_idx.to(dst_output.device), edge_output)
#         dst_output = self.dst_feature_norm(dst_output)
#         dst_output = F.relu(dst_output)
#         dst_output = self.output_linear(dst_output)
#
#         return F.relu(dst_output + dst_node_features)
#
# class Actor2LaneAttention(nn.Module):
#     def __init__(self, actor_feature_len, lane_feature_len, lane_meta_len, num_layers, dist_threshold_m):
#         super().__init__()
#         self.lane_feature_proj = nn.Sequential(nn.Linear(2, lane_feature_len), nn.ReLU())
#         self.lane_meta_encoder = nn.Sequential(
#             nn.Linear(lane_feature_len + lane_meta_len, lane_feature_len),
#             nn.ReLU(),
#             nn.Linear(lane_feature_len, lane_feature_len),
#         )
#         self.layers = nn.ModuleList([GraphAttention(actor_feature_len, lane_feature_len, dist_threshold_m)
#                                      for _ in range(num_layers)])
#
#     def forward(self, actor_features, actor_centers, lane_features, lane_meta, lane_centers):
#         if lane_features.dim() == 3: lane_features = lane_features.squeeze(0)
#         if lane_centers.dim() == 3: lane_centers = lane_centers.squeeze(0)
#         if lane_meta.dim() == 3:    lane_meta    = lane_meta.squeeze(0)
#
#         lane_features = self.lane_feature_proj(lane_features)
#         lane_features = self.lane_meta_encoder(torch.cat([lane_features, lane_meta], dim=-1))
#
#         for layer in self.layers:
#             lane_features = layer(
#                 src_node_features=actor_features,
#                 src_node_pos=actor_centers,
#                 dst_node_features=lane_features,
#                 dst_node_pos=lane_centers
#             )
#         return lane_features.unsqueeze(0)
#
# # ---------------------------------------------------------
# # Actor<REDACTED> with frozen ResNet18 backbone (low memory)
# # ---------------------------------------------------------
# class ActorWithResNet(nn.Module):
#     def __init__(self, input_channels=4, hidden_dim=256, arch="resnet18"):
#         super().__init__()
#         self.backbone = ResNetBackbone(in_channels=input_channels, out_dim=256, freeze=True, arch=arch)
#         self.map_attention = Actor2LaneAttention(
#             actor_feature_len=256, lane_feature_len=256, lane_meta_len=6, num_layers=2, dist_threshold_m=50.0
#         )
#         self.control_head = nn.Linear(256 + 256, 24)  # -> [B,24] then view to [B,12,2]
#
#     def forward(self, raster, vector_map: Dict[str, torch.Tensor]):
#         visual_features = self.backbone(raster)  # [B,256]
#         lane_context = self.map_attention(
#             actor_features=visual_features,
#             actor_centers=vector_map['ego_position'],
#             lane_features=vector_map['lane_features'],
#             lane_meta=vector_map['lane_meta'],
#             lane_centers=vector_map['lane_centers']
#         ).mean(dim=1, keepdim=True).squeeze(1)  # [B,256]
#         fused = torch.cat([visual_features, lane_context], dim=1)  # [B,512]
#         return self.control_head(fused).view(-1, 12, 2)  # [B,12,2]
#
# class CriticWithResNet(nn.Module):
#     def __init__(self, input_channels=4, hidden_dim=256, arch="resnet18"):
#         super().__init__()
#         self.backbone = ResNetBackbone(in_channels=input_channels, out_dim=256, freeze=True, arch=arch)
#         self.map_attention = Actor2LaneAttention(
#             actor_feature_len=256, lane_feature_len=256, lane_meta_len=6, num_layers=2, dist_threshold_m=50.0
#         )
#         self.q_head = nn.Sequential(
#             nn.Linear(256 + 256 + 24, hidden_dim),
#             nn.ReLU(),
#             nn.Linear(hidden_dim, 1)
#         )
#
#     def forward(self, raster, vector_map: Dict[str, torch.Tensor], action):
#         visual_features = self.backbone(raster)  # [B,256]
#         lane_context = self.map_attention(
#             actor_features=visual_features,
#             actor_centers=vector_map['ego_position'],
#             lane_features=vector_map['lane_features'],
#             lane_meta=vector_map['lane_meta'],
#             lane_centers=vector_map['lane_centers']
#         ).mean(dim=1)  # [B,256]
#
#         if action.ndim == 1:
#             action_flat = action.unsqueeze(0)
#         else:
#             action_flat = action.view(action.size(0), -1)  # [B,24]
#
#         fused = torch.cat([visual_features, lane_context, action_flat], dim=1)  # [B,536]
#         return self.q_head(fused)  # [B,1]
#
# # ---------------------------------------------------------
# # Replay buffer
# # ---------------------------------------------------------
# class HybridReplayBuffer:
#     def __init__(self, capacity):
#         self.buffer = deque(maxlen=capacity)
#     def add(self, state, vector_map, action, reward, next_state, next_vector_map):
#         self.buffer.append((state, vector_map, action, reward, next_state, next_vector_map))
#     def sample(self, batch_size):
#         batch = random.sample(self.buffer, batch_size)
#         states, vector_maps, actions, rewards, next_states, next_vector_maps = zip(*batch)
#         return (
#             np.stack(states),
#             list(vector_maps),
#             np.stack(actions),
#             np.array(rewards),
#             np.stack(next_states),
#             list(next_vector_maps)
#         )
#     def __len__(self):
#         return len(self.buffer)
#
# # ---------------------------------------------------------
# # Logging
# # ---------------------------------------------------------
# def setup_logger(log_dir: Path) -> logging.Logger:
#     logger = logging.getLogger("hybrid_ddpg_lowmem")
#     logger.setLevel(logging.INFO)
#     logger.handlers.clear()
#
#     fh = logging.FileHandler(log_dir / "train.log")
#     fh.setLevel(logging.INFO)
#
#     fmt = logging.Formatter(
#         "%(asctime)s | %(levelname)s | %(message)s",
#         datefmt="%Y-%m-%d %H:%M:%S",
#     )
#     fh.setFormatter(fmt)
#     logger.addHandler(fh)
#
#     logging.getLogger("ray").setLevel(logging.WARNING)
#     return logger
#
#
# def log_vmap_shapes(logger: logging.Logger, tag: str, vmap: dict):
#     for k, v in vmap.items():
#         logger.info(f"{tag} {k} shape: {tuple(v.shape)}")
#
# # ---------------------------------------------------------
# # Vector-map utils
# # ---------------------------------------------------------
# def extract_vector_map(scenario, ego_state, max_lanes=50):
#     map_api = scenario.map_api
#     ego_position = Point2D(ego_state.rear_axle.x, ego_state.rear_axle.y)
#     nearby = map_api.get_proximal_map_objects(point=ego_position, radius=100.0, layers=[SemanticMapLayer.LANE])
#     lanes = nearby.get(SemanticMapLayer.LANE, [])
#     lane_features, lane_meta, lane_centers = [], [], []
#     for lane in lanes[:max_lanes]:
#         path = lane.baseline_path.discrete_path
#         if len(path) < 2: continue
#         start = path[0].point; end = path[-1].point
#         center = np.array([(start.x + end.x) / 2, (start.y + end.y) / 2], dtype=np.float32)
#         direction = np.array([end.x - start.x, end.y - start.y], dtype=np.float32)
#         direction_norm = direction / (np.linalg.norm(direction) + 1e-5)
#         lane_features.append(direction_norm)              # [2]
#         lane_meta.append(np.zeros(6, dtype=np.float32))   # dummy 6D
#         lane_centers.append(center)                       # [2]
#     return {
#         'lane_features': np.array(lane_features, dtype=np.float32),   # [N,2]
#         'lane_meta': np.array(lane_meta, dtype=np.float32),           # [N,6]
#         'lane_centers': np.array(lane_centers, dtype=np.float32),     # [N,2]
#         'ego_position': np.array([ego_state.rear_axle.x, ego_state.rear_axle.y], dtype=np.float32),  # [2]
#     }
#
# def clean_vector_map(vmap: dict) -> dict:
#     cleaned = {}
#     for k, val in vmap.items():
#         tensor = torch.tensor(val, dtype=torch.float32)
#         while tensor.dim() > 2:  # remove accidental extra dims
#             tensor = tensor.squeeze(0)
#         cleaned[k] = tensor.to(device)
#     return cleaned
#
#
# def fd_wrap_angle(a: float) -> float:
#     # keep heading diffs stable
#     return (a + np.pi) % (2 * np.pi) - np.pi
#
# def compute_expert_controls_from_ego_seq(egos, dt: float, wheelbase: float, horizon: int):
#     """
#     Return [T,2] expert controls: [accel, steer] from ego states.
#     T = min(horizon, len(egos)-1)
#     """
#     T = min(horizon, len(egos) - 1)
#     out = np.zeros((T, 2), dtype=np.float32)
#     for t in range(T):
#         e0 = egos[t]
#         e1 = egos[t + 1]
#
#         v0 = np.hypot(e0.dynamic_car_state.rear_axle_velocity_2d.x,
#                       e0.dynamic_car_state.rear_axle_velocity_2d.y)
#         v1 = np.hypot(e1.dynamic_car_state.rear_axle_velocity_2d.x,
#                       e1.dynamic_car_state.rear_axle_velocity_2d.y)
#
#         # accel
#         a = (v1 - v0) / max(1e-3, dt)
#
#         # yaw rate
#         dpsi = fd_wrap_angle(e1.rear_axle.heading - e0.rear_axle.heading)
#         yaw_rate = dpsi / max(1e-3, dt)
#
#         # steering (bicycle: yaw_rate = v<REDACTED> * tan(delta))
#         if v0 < 1e-2:
#             steer = 0.0
#         else:
#             steer = np.arctan((yaw_rate * wheelbase) / max(1e-3, v0))
#
#         out[t, 0] = a
#         out[t, 1] = steer
#     return out
#
#
# # ---------------------------------------------------------
# # Kinematic rollout
# # ---------------------------------------------------------
# def rollout_kinematic(initial_state: EgoState, controls: npt.NDArray[np.float32], timestep=0.5) -> List[EgoState]:
#     vehicle_parameters = initial_state.car_footprint.vehicle_parameters
#     wheelbase = vehicle_parameters.wheel_base
#     state = initial_state
#     traj = []
#     for i in range(controls.shape[0]):
#         accel = float(controls[i, 0])
#         steering = float(controls[i, 1])
#         vel = np.hypot(
#             state.dynamic_car_state.rear_axle_velocity_2d.x,
#             state.dynamic_car_state.rear_axle_velocity_2d.y
#         )
#         yaw_rate = vel * np.tan(steering) / wheelbase
#         new_yaw = state.rear_axle.heading + yaw_rate * timestep
#         new_x = state.rear_axle.x + vel * np.cos(state.rear_axle.heading) * timestep
#         new_y = state.rear_axle.y + vel * np.sin(state.rear_axle.heading) * timestep
#         new_vel = max(0.0, vel + accel * timestep)
#         new_vel_x = new_vel * np.cos(new_yaw)
#         new_vel_y = new_vel * np.sin(new_yaw)
#         new_state = EgoState.build_from_rear_axle(
#             rear_axle_pose=StateSE2(new_x, new_y, new_yaw),
#             rear_axle_velocity_2d=StateVector2D(new_vel_x, new_vel_y),
#             rear_axle_acceleration_2d=StateVector2D(accel * np.cos(new_yaw), accel * np.sin(new_yaw)),
#             tire_steering_angle=steering,
#             time_point=TimePoint(state.time_point.time_us + int(timestep * 1e6)),
#             vehicle_parameters=vehicle_parameters,
#             angular_vel=yaw_rate,
#             angular_accel=0.0,
#             tire_steering_rate=0.0,
#         )
#         traj.append(new_state)
#         state = new_state
#     return traj
#
# # ---------------------------------------------------------
# # Reward (keeps agent stable, not too fast, no drift)
# # ---------------------------------------------------------
# def compute_enhanced_reward(ego_state, predicted_state, tracked_objects, lane_centers):
#     disp = np.array([predicted_state.rear_axle.x - ego_state.rear_axle.x,
#                      predicted_state.rear_axle.y - ego_state.rear_axle.y], dtype=np.float32)
#     forward = np.array([np.cos(ego_state.rear_axle.heading), np.sin(ego_state.rear_axle.heading)], dtype=np.float32)
#     progress = float(np.dot(disp, forward))
#     progress_reward = np.tanh(progress * 0.5)
#
#     lateral_dev = float(abs(np.cross(disp, forward)))
#     lateral_penalty = 0.8 * np.tanh(lateral_dev)
#
#     if lane_centers.size > 0:
#         pos = np.array([predicted_state.rear_axle.x, predicted_state.rear_axle.y], dtype=np.float32)
#         min_lane_dist = float(np.min(np.linalg.norm(pos - lane_centers, axis=1)))
#         lane_penalty = 0.6 * np.tanh(min_lane_dist)
#     else:
#         lane_penalty = 0.0
#
#     min_distance = float('inf')
#     for obj in tracked_objects.tracked_objects:
#         if obj.tracked_object_type in (TrackedObjectType.VEHICLE, TrackedObjectType.PEDESTRIAN):
#             d = float(np.hypot(obj.center.x - predicted_state.rear_axle.x,
#                                obj.center.y - predicted_state.rear_axle.y))
#             if d < min_distance:
#                 min_distance = d
#     collision_penalty = 0.0
#     safety_margin = 2.0
#     if min_distance < safety_margin:
#         collision_penalty = -3.0 * (1.0 - min_distance / safety_margin)
#
#     speed = float(np.hypot(predicted_state.dynamic_car_state.rear_axle_velocity_2d.x,
#                            predicted_state.dynamic_car_state.rear_axle_velocity_2d.y))
#     speed_limit_soft = 13.9  # ~50 km<REDACTED>
#     speed_penalty = 0.4 * np.tanh(max(0.0, speed - speed_limit_soft) / 5.0)
#     yaw_penalty = 0.1 * np.tanh(abs(predicted_state.dynamic_car_state.angular_velocity))
#
#     return float(2.0 * progress_reward - lateral_penalty - lane_penalty
#                  + collision_penalty - speed_penalty - yaw_penalty)
#
# # ---------------------------------------------------------
# # Expert utilities for supervised aux loss
# # ---------------------------------------------------------
# def get_expert_trajectory(scenario, start_idx: int, horizon: int = 12):
#     T = min(horizon, scenario.get_number_of_iterations() - (start_idx + 1))
#     traj = []
#     for j in range(start_idx + 1, start_idx + 1 + T):
#         ego = scenario.get_ego_state_at_iteration(j)
#         speed = np.hypot(ego.dynamic_car_state.rear_axle_velocity_2d.x,
#                          ego.dynamic_car_state.rear_axle_velocity_2d.y)
#         traj.append([ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading, speed])
#     return np.asarray(traj, dtype=np.float32)
#
# def states_to_xyhs(states: List[EgoState]) -> np.ndarray:
#     out = []
#     for s in states:
#         speed = np.hypot(s.dynamic_car_state.rear_axle_velocity_2d.x,
#                          s.dynamic_car_state.rear_axle_velocity_2d.y)
#         out.append([s.rear_axle.x, s.rear_axle.y, s.rear_axle.heading, speed])
#     return np.asarray(out, dtype=np.float32)
#
# def supervised_loss(pred_xyhs: torch.Tensor, expert_xyhs: torch.Tensor,
#                     w_pos=1.0, w_heading=0.5, w_speed=0.2):
#     B, Tp, _ = pred_xyhs.shape
#     Te = expert_xyhs.shape[1]
#     if Tp != Te:
#         if Tp < Te:
#             pad = torch.zeros((B, Te - Tp, 4), device=pred_xyhs.device, dtype=pred_xyhs.dtype)
#             pred_xyhs = torch.cat([pred_xyhs, pad], dim=1)
#         else:
#             pred_xyhs = pred_xyhs[:, :Te]
#     pos_loss = F.mse_loss(pred_xyhs[..., :2], expert_xyhs[..., :2])
#     head_loss = F.mse_loss(pred_xyhs[..., 2], expert_xyhs[..., 2])
#     spd_loss = F.mse_loss(pred_xyhs[..., 3], expert_xyhs[..., 3])
#     return w_pos * pos_loss + w_heading * head_loss + w_speed * spd_loss
#
# # ---------------------------------------------------------
# # Supervised pretraining (optional but recommended)
# # ---------------------------------------------------------
# def pretrain_actor_supervised(actor: nn.Module,
#                               optimizer: torch.optim.Optimizer,
#                               scenarios,
#                               raster_builder: RasterFeatureBuilder,
#                               logger: logging.Logger,
#                               epochs: int = 2,
#                               horizon: int = 12,
#                               dt: float = 0.5):
#     actor.train()
#     scaler = torch.amp.GradScaler('cuda', enabled=(device.type == "cuda"))
#
#     for ep in range(epochs):
#         running = []
#         for scenario in tqdm(scenarios, desc=f"[Supervised] Epoch {ep+1}<REDACTED>
#             num_iter = scenario.get_number_of_iterations()
#             rasters, vmaps, egos = [], [], []
#
#             # collect a short window of ego states to compute expert controls
#             for i in range(num_iter):
#                 raster = raster_builder.get_features_from_scenario(scenario).data  # HxWxC
#                 if raster.ndim == 2:
#                     raster = np.expand_dims(raster, axis=-1)
#                 rasters.append(raster)
#                 ego_s = scenario.get_ego_state_at_iteration(i)
#                 egos.append(ego_s)
#                 vmaps.append(extract_vector_map(scenario, ego_s))
#
#             # get wheelbase from the scenario vehicle
#             wheelbase = egos[0].car_footprint.vehicle_parameters.wheel_base
#
#             max_steps = max(0, min(20, num_iter - 1))
#             for i in range(max_steps):
#                 # Build expert controls from consecutive expert ego states
#                 expert_ctrl_np = compute_expert_controls_from_ego_seq(
#                     egos[i:i + horizon + 1], dt=dt, wheelbase=wheelbase, horizon=horizon
#                 )  # [T,2]
#                 if expert_ctrl_np.shape[0] == 0:
#                     continue
#
#                 # Model inputs
#                 state = torch.tensor(rasters[i], dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(device)
#                 state = state.to(memory_format=torch.channels_last)
#                 vmap = clean_vector_map(vmaps[i])
#
#                 expert_ctrl = torch.tensor(expert_ctrl_np, dtype=torch.float32, device=device).unsqueeze(0)  # [1,T,2]
#
#                 with torch.amp.autocast('cuda', enabled=(device.type == "cuda")):
#                     pred_ctrl = actor(state, vmap)  # [1,12,2]
#                     T = expert_ctrl.shape[1]
#                     pred_ctrl_T = pred_ctrl[:, :T, :]  # align lengths without changing shapes elsewhere
#                     loss_sup = F.mse_loss(pred_ctrl_T, expert_ctrl)
#
#                 optimizer.zero_grad(set_to_none=True)
#                 scaler.scale(loss_sup).backward()
#                 torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
#                 scaler.step(optimizer)
#                 scaler.update()
#
#                 running.append(float(loss_sup.item()))
#                 if (len(running) % 50) == 0:
#                     logger.info(
#                         f"[SUP] step={len(running)} loss={np.mean(running[-50:]):.4f} "
#                         f"state={tuple(state.shape)} pred_ctrl={tuple(pred_ctrl.shape)} expert_T={T}"
#                     )
#         if running:
#             logger.info(f"[SUP] Epoch {ep+1}: mean_loss={np.mean(running):.4f}")
#
#
# # ---------------------------------------------------------
# # Main training (low GPU memory)
# # ---------------------------------------------------------
# def train_ddpg_hybrid_lowmem():
#     base_dir = Path.home() / "nuplan"
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     out_dir = base_dir / "exp<REDACTED> / timestamp
#     out_dir.mkdir(parents=True, exist_ok=True)
#     logger = setup_logger(out_dir)
#     logger.info(f"Saving outputs to: {out_dir}")
#
#     # Hyperparams (reduced)
#     buffer_capacity = 20000
#     batch_size = 64
#     gamma = 0.99
#     tau = 0.005
#     rl_epochs = 20
#     pretrain_epochs = 2
#     exploration_noise = 0.1
#     noise_decay = 0.995
#     horizon = 12
#
#     torch.set_float32_matmul_precision('high')
#
#     # Models (ResNet18, frozen)
#     actor = ActorWithResNet().to(device)
#     critic = CriticWithResNet().to(device)
#     target_actor = ActorWithResNet().to(device)
#     target_critic = CriticWithResNet().to(device)
#     target_actor.load_state_dict(actor.state_dict())
#     target_critic.load_state_dict(critic.state_dict())
#
#     # Make sure backbones stay eval (BN frozen) and use channels_last memory format
#     actor.backbone.eval(); critic.backbone.eval()
#     actor.to(memory_format=torch.channels_last)
#     critic.to(memory_format=torch.channels_last)
#
#     # Optims + AMP scalers
#     actor_opt = torch.optim.Adam(actor.parameters(), lr=5e-4, weight_decay=1e-4)
#     critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3, weight_decay=1e-4)
#     scaler_actor = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
#     scaler_critic = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
#
#     # Replay
#     replay = HybridReplayBuffer(buffer_capacity)
#
#     # Scenarios
#     scenario_builder = NuPlanScenarioBuilder(
#         data_root=str(base_dir / "dataset"),
#         sensor_root=base_dir / "dataset<REDACTED>
#         map_root=str(base_dir / "dataset<REDACTED>
#         map_version="nuplan-maps-v1.0",
#         db_files=[str(p) for p in (base_dir / "dataset<REDACTED>
#         verbose=False,
#     )
#     scenario_filter = ScenarioFilter(
#         scenario_types=[
#             "changing_lane_to_right", "changing_lane_to_left", "changing_lane",
#             "following_lane_with_lead", "following_lane_without_lead"
#         ],
#         scenario_tokens=None,
#         log_names=None,
#         map_names=None,
#         num_scenarios_per_type=None,
#         limit_total_scenarios=.1,
#         timestamp_threshold_s=None,
#         ego_displacement_minimum_m=None,
#         ego_start_speed_threshold=None,
#         ego_stop_speed_threshold=None,
#         speed_noise_tolerance=None,
#         expand_scenarios=False,
#         remove_invalid_goals=False,
#         shuffle=True
#     )
#     worker = RayDistributed(debug_mode=False, log_to_driver=True, output_dir=str(out_dir), logs_subdir="ray_logs")
#     scenarios = scenario_builder.get_scenarios(scenario_filter, worker)
#
#     # Features (smaller raster 160×160)
#     raster_builder = RasterFeatureBuilder(
#         map_features={"LANE": 1},
#         num_input_channels=4,
#         target_width=160, target_height=160, target_pixel_size=0.2,
#         ego_width=2.3, ego_front_length=4.0, ego_rear_length=1.0,
#         ego_longitudinal_offset=0.25, baseline_path_thickness=1,
#     )
#
#     # -------- Supervised warmup (light) --------
#     logger.info("Starting supervised pretraining...")
#     pretrain_actor_supervised(actor, actor_opt, scenarios, raster_builder, logger,
#                               epochs=pretrain_epochs, horizon=horizon)
#     target_actor.load_state_dict(actor.state_dict())
#     target_critic.load_state_dict(critic.state_dict())
#
#     # -------- RL with auxiliary imitation --------
#     logger.info("Starting RL with auxiliary imitation (low-mem)...")
#     aux_lambda = 0.5
#     for epoch in range(rl_epochs):
#         epoch_reward, epoch_steps = 0.0, 0
#         for scenario in tqdm(scenarios, desc=f"[RL] Epoch {epoch+1}<REDACTED>
#             num_iter = scenario.get_number_of_iterations()
#             rasters, vmaps, egos = [], [], []
#             for i in range(num_iter):
#                 raster = raster_builder.get_features_from_scenario(scenario).data
#                 if raster.ndim == 2: raster = np.expand_dims(raster, axis=-1)
#                 rasters.append(raster)
#                 ego_s = scenario.get_ego_state_at_iteration(i)
#                 egos.append(ego_s)
#                 vmaps.append(extract_vector_map(scenario, ego_s))
#
#             max_steps = max(0, min(20, num_iter - 1))
#             for i in range(max_steps):
#                 state = rasters[i]
#                 next_state = rasters[i + 1]
#                 ego_state = egos[i]
#                 vmap = vmaps[i]
#                 next_vmap = vmaps[i + 1]
#
#                 state_t = torch.tensor(state, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(device)
#                 state_t = state_t.to(memory_format=torch.channels_last)
#                 vmap_t = clean_vector_map(vmap)
#
#                 with torch.no_grad(), torch.cuda.amp.autocast():
#                     controls = actor(state_t, vmap_t)  # [1,12,2]
#                     noisy_controls = controls + torch.randn_like(controls) * exploration_noise
#
#                 controls_np = noisy_controls.detach().cpu().numpy().squeeze(0)  # [12,2]
#                 traj = rollout_kinematic(ego_state, controls_np, timestep=0.5)
#                 predicted_final = traj[-1] if traj else ego_state
#
#                 tracked_objects = scenario.get_tracked_objects_at_iteration(i + 1)
#                 reward = compute_enhanced_reward(ego_state, predicted_final, tracked_objects, vmap['lane_centers'])
#                 epoch_reward += reward; epoch_steps += 1
#
#                 replay.add(state, vmap, controls_np.flatten(), reward, next_state, next_vmap)
#
#                 # === Updates ===
#                 if len(replay) > batch_size:
#                     s, vm, a, r, ns, nvm = replay.sample(batch_size)
#                     s_t = torch.tensor(s, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
#                     s_t = s_t.to(memory_format=torch.channels_last)
#                     a_t = torch.tensor(a, dtype=torch.float32, device=device)           # [B,24]
#                     r_t = torch.tensor(r, dtype=torch.float32, device=device)           # [B]
#                     ns_t = torch.tensor(ns, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
#                     ns_t = ns_t.to(memory_format=torch.channels_last)
#                     vm_t = [clean_vector_map(vv) for vv in vm]
#                     nvm_t = [clean_vector_map(vv) for vv in nvm]
#
#                     # ---- Target Q ----
#                     with torch.no_grad(), torch.cuda.amp.autocast():
#                         next_actions = torch.cat([target_actor(ns_t[i:i+1], nvm_t[i]) for i in range(batch_size)], dim=0)
#                         target_q = torch.stack([
#                             target_critic(ns_t[i:i+1], nvm_t[i], next_actions[i:i+1]).squeeze()
#                             for i in range(batch_size)
#                         ])
#                         target_q = r_t + gamma * target_q
#
#                     # ---- Critic update (AMP) ----
#                     critic_opt.zero_grad(set_to_none=True)
#                     with torch.cuda.amp.autocast():
#                         current_q = torch.stack([
#                             critic(s_t[i:i+1], vm_t[i], a_t[i:i+1]).squeeze()
#                             for i in range(batch_size)
#                         ])
#                         critic_loss = F.mse_loss(current_q, target_q)
#                     scaler_critic.scale(critic_loss).backward()
#                     scaler_critic.unscale_(critic_opt)
#                     torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
#                     scaler_critic.step(critic_opt)
#                     scaler_critic.update()
#
#                     # ---- Actor update (AMP) + auxiliary imitation ----
#                     actor_opt.zero_grad(set_to_none=True)
#                     with torch.cuda.amp.autocast():
#                         current_actions = torch.cat([actor(s_t[i:i+1], vm_t[i]) for i in range(batch_size)], dim=0)
#                         rl_term = -torch.stack([
#                             critic(s_t[i:i+1], vm_t[i], current_actions[i:i+1]).mean()
#                             for i in range(batch_size)
#                         ]).mean()
#
#                         # quick online supervised anchor from this step
#                         expert_xyhs_np = get_expert_trajectory(scenario, i, horizon=horizon)
#                         if expert_xyhs_np.shape[0] > 0:
#                             expert_xyhs = torch.tensor(expert_xyhs_np, dtype=torch.float32, device=device).unsqueeze(0)
#                             with torch.no_grad(), torch.cuda.amp.autocast():
#                                 cur_state_t = state_t
#                                 cur_vmap_t = vmap_t
#                                 cur_pred_ctrl = actor(cur_state_t, cur_vmap_t)  # [1,12,2]
#                             cur_pred_states = rollout_kinematic(ego_state, cur_pred_ctrl.detach().cpu().numpy().squeeze(0), 0.5)
#                             cur_pred_xyhs = torch.tensor(states_to_xyhs(cur_pred_states), dtype=torch.float32, device=device).unsqueeze(0)
#                             sup_term = supervised_loss(cur_pred_xyhs, expert_xyhs)
#                         else:
#                             sup_term = torch.tensor(0.0, device=device)
#
#                         actor_loss = rl_term + aux_lambda * sup_term
#
#                     scaler_actor.scale(actor_loss).backward()
#                     scaler_actor.unscale_(actor_opt)
#                     torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
#                     scaler_actor.step(actor_opt)
#                     scaler_actor.update()
#
#                     # ---- Soft updates ----
#                     with torch.no_grad():
#                         for t, s_ in zip(target_actor.parameters(), actor.parameters()):
#                             t.data.lerp_(s_.data, tau)
#                         for t, s_ in zip(target_critic.parameters(), critic.parameters()):
#                             t.data.lerp_(s_.data, tau)
#
#                     # ---- Logging & hygiene ----
#                     if epoch_steps % 50 == 0:
#                         logger.info(
#                             f"[RL] ep={epoch+1} step={epoch_steps} reward={reward:.3f} "
#                             f"critic_loss={float(critic_loss.item()):.4f} actor_loss={float(actor_loss.item()):.4f} "
#                             f"rl={float(rl_term.item()):.4f} sup={float(sup_term.item()):.4f} "
#                             f"s_t={tuple(s_t.shape)}"
#                         )
#                     if epoch_steps % 100 == 0 and device.type == "cuda":
#                         torch.cuda.empty_cache()
#
#         exploration_noise *= noise_decay
#         aux_lambda = max(0.1, aux_lambda * 0.9)
#         mean_reward = epoch_reward / max(1, epoch_steps)
#         logger.info(f"[RL] Epoch {epoch+1}: mean_reward={mean_reward:.3f} buffer={len(replay)} "
#                     f"noise={exploration_noise:.3f} aux_lambda={aux_lambda:.3f}")
#         torch.save(actor.state_dict(), out_dir / f"actor_epoch{epoch+1}.pth")
#         torch.save(critic.state_dict(), out_dir / f"critic_epoch{epoch+1}.pth")
#
#     worker.shutdown()
#     logger.info("Training finished.")
#
# if __name__ == "__main__":
#     # Optional: reduce fragmentation (set before running python):
#     # export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
#     train_ddpg_hybrid_lowmem()
