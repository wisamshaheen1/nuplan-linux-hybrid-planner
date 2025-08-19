import os
import random
from datetime import datetime
import numpy as np
from pathlib import Path
import torch
from tqdm import tqdm
from collections import deque
import numpy.typing as npt
import torch.nn.functional as F
from nuplan.common.actor_state.state_representation import Point2D, StateSE2
from nuplan.planning.training.preprocessing.feature_builders.vector_map_feature_builder import VectorMapFeatureBuilder
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
from nuplan.planning.training.modeling.models.strightModel import EnhancedDDPGActor, \
    EnhancedDDPGCritic
from nuplan.planning.training.preprocessing.feature_builders.raster_feature_builder import RasterFeatureBuilder
from nuplan.planning.utils.multithreading.worker_ray import RayDistributed
from nuplan.planning.simulation.planner.ml_planner.transform_utils import transform_predictions_to_states
from nuplan.common.actor_state.state_representation import StateSE2 , StateVector2D
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import TimePoint


# Set up device
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


class HybridReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def add(self, state, vector_map, action, reward, next_state, next_vector_map):
        self.buffer.append((state, vector_map, action, reward, next_state, next_vector_map))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, vector_maps, actions, rewards, next_states, next_vector_maps = zip(*batch)
        return (
            np.stack(states),
            list(vector_maps),
            np.stack(actions),
            np.array(rewards),
            np.stack(next_states),
            list(next_vector_maps)
        )

    def __len__(self):
        return len(self.buffer)


import logging

def setup_logger(log_dir: Path) -> logging.Logger:
    logger = logging.getLogger("ddpg_train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fh = logging.FileHandler(log_dir / "shapes.log")
    fh.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Optional: silence tqdm’s extra logs
    logging.getLogger("ray").setLevel(logging.WARNING)
    return logger

def log_vmap_shapes(logger: logging.Logger, tag: str, vmap: dict):
    for k, v in vmap.items():
        logger.info(f"{tag} {k} shape: {tuple(v.shape)}")


def compute_enhanced_reward(ego_state, predicted_state, tracked_objects, lane_centers):
    displacement_vector = np.array([
        predicted_state.rear_axle.x - ego_state.rear_axle.x,
        predicted_state.rear_axle.y - ego_state.rear_axle.y
    ])
    heading = ego_state.rear_axle.heading
    heading_vector = np.array([np.cos(heading), np.sin(heading)])
    progress = np.dot(displacement_vector, heading_vector)
    progress_reward = np.sign(progress) * np.log1p(abs(progress))

    # Lateral deviation penalty
    lateral_dev = abs(np.cross(displacement_vector, heading_vector))
    lateral_penalty = 0.5 * lateral_dev

    # Lane deviation penalty
    if lane_centers.size > 0:
        dist_to_lane = np.linalg.norm(
            np.array([predicted_state.rear_axle.x, predicted_state.rear_axle.y]) - lane_centers,
            axis=1
        )
        min_lane_dist = np.min(dist_to_lane)
        lane_penalty = 0.3 * min_lane_dist
    else:
        lane_penalty = 0.0

    # Collision penalty
    min_distance = float('inf')
    for obj in tracked_objects.tracked_objects:
        if obj.tracked_object_type in (TrackedObjectType.VEHICLE, TrackedObjectType.PEDESTRIAN):
            dx = obj.center.x - predicted_state.rear_axle.x
            dy = obj.center.y - predicted_state.rear_axle.y
            dist = np.sqrt(dx**2 + dy**2)
            if dist < min_distance:
                min_distance = dist

    collision_penalty = 0

    SAFETY_MARGIN = 1.0
    if min_distance < SAFETY_MARGIN:
        collision_penalty = (-10 * (SAFETY_MARGIN - min_distance)) / SAFETY_MARGIN

    return float((10 * progress_reward) - lateral_penalty - lane_penalty + collision_penalty)

def rollout_kinematic(initial_state, controls, timestep=0.5):
    """Rollout trajectory using kinematic model with proper EgoState construction"""
    # Extract vehicle parameters from initial state
    vehicle_parameters = initial_state.car_footprint.vehicle_parameters
    wheelbase = vehicle_parameters.wheel_base
    state = initial_state
    trajectory = []

    for i in range(controls.shape[0]):
        # Kinematic bicycle model (rear axle)
        vel = np.linalg.norm([
            state.dynamic_car_state.rear_axle_velocity_2d.x,
            state.dynamic_car_state.rear_axle_velocity_2d.y
        ])

        steering = controls[i, 1]
        accel = controls[i, 0]

        # Calculate new state components
        yaw_rate = vel * np.tan(steering) / wheelbase
        new_yaw = state.rear_axle.heading + yaw_rate * timestep
        new_x = state.rear_axle.x + vel * np.cos(state.rear_axle.heading) * timestep
        new_y = state.rear_axle.y + vel * np.sin(state.rear_axle.heading) * timestep
        new_vel = vel + accel * timestep
        new_vel_x = new_vel * np.cos(new_yaw)
        new_vel_y = new_vel * np.sin(new_yaw)

        # Create new state using factory method
        new_state = EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(new_x, new_y, new_yaw),
            rear_axle_velocity_2d=StateVector2D(new_vel_x, new_vel_y),
            rear_axle_acceleration_2d=StateVector2D(
                accel * np.cos(new_yaw),
                accel * np.sin(new_yaw)
            ),
            tire_steering_angle=steering,
            time_point=TimePoint(state.time_point.time_us + int(timestep * 1e6)),
            vehicle_parameters=vehicle_parameters,
            angular_vel=yaw_rate,
            angular_accel=0.0,  # Approximate as zero
            tire_steering_rate=0.0  # Approximate as zero
        )
        trajectory.append(new_state)
        state = new_state

    return trajectory

def extract_vector_map(scenario, ego_state, max_lanes=50):
    """Extract simplified vectorized map features around ego for LaneGCN-compatible model."""
    map_api = scenario.map_api
    ego_position = Point2D(ego_state.rear_axle.x, ego_state.rear_axle.y)

    nearby = map_api.get_proximal_map_objects(
        point=ego_position,
        radius=100.0,
        layers=[SemanticMapLayer.LANE],
    )

    lanes = nearby.get(SemanticMapLayer.LANE, [])

    lane_features = []
    lane_meta = []
    lane_centers = []

    for lane in lanes[:max_lanes]:
        path = lane.baseline_path.discrete_path
        if len(path) < 2:
            continue

        start = path[0].point
        end = path[-1].point
        center = np.array([(start.x + end.x) / 2, (start.y + end.y) / 2])
        direction = np.array([end.x - start.x, end.y - start.y])
        direction_norm = direction / (np.linalg.norm(direction) + 1e-5)

        lane_features.append(direction_norm)
        lane_meta.append(np.zeros(6))  # Dummy 6D meta vector (to match LaneGCN expectation)
        lane_centers.append(center)

    return {
        'lane_features': np.array(lane_features, dtype=np.float32),
        'lane_meta': np.array(lane_meta, dtype=np.float32),
        'lane_centers': np.array(lane_centers, dtype=np.float32),
        'ego_position': np.array([ego_state.rear_axle.x, ego_state.rear_axle.y], dtype=np.float32),
    }


# class ReplayBuffer:
#     def __init__(self, capacity):
#         self.buffer = deque(maxlen=capacity)
#
#     def add(self, state, action, reward, next_state):
#         self.buffer.append((state, action, reward, next_state))
#
#     def sample(self, batch_size):
#         batch = random.sample(self.buffer, batch_size)
#         states, actions, rewards, next_states = zip(*batch)
#         return np.stack(states), np.stack(actions), np.array(rewards), np.stack(next_states)
#
#     def __len__(self):
#         return len(self.buffer)
#
#
# def compute_reward(ego_state: EgoState, predicted_state: EgoState, tracked_objects) -> float:
#     displacement_vector = np.array([
#         predicted_state.rear_axle.x - ego_state.rear_axle.x,
#         predicted_state.rear_axle.y - ego_state.rear_axle.y
#     ])
#     heading = ego_state.rear_axle.heading
#     heading_vector = np.array([np.cos(heading), np.sin(heading)])
#     progress = np.dot(displacement_vector, heading_vector)
#     progress_reward = np.sign(progress) * np.log1p(abs(progress))
#     lateral_dev = abs(np.cross(displacement_vector, heading_vector))
#     lateral_penalty = 0.5 * lateral_dev
#
#     min_distance = float('inf')
#     for obj in tracked_objects.tracked_objects:
#         if obj.tracked_object_type in (TrackedObjectType.VEHICLE, TrackedObjectType.PEDESTRIAN):
#             dx = obj.center.x - predicted_state.rear_axle.x
#             dy = obj.center.y - predicted_state.rear_axle.y
#             dist = np.sqrt(dx**2 + dy**2)
#             if dist < min_distance:
#                 min_distance = dist
#
#     collision_penalty = 0
#     SAFETY_MARGIN = 1.0
#     if min_distance < SAFETY_MARGIN:
#         collision_penalty = (-10 * (SAFETY_MARGIN - min_distance) )/ SAFETY_MARGIN
#
#     return float((10 * progress_reward) - (lateral_penalty) + (collision_penalty))


def clean_vector_map(vmap: dict) -> dict:
    cleaned = {}
    for k, val in vmap.items():
        tensor = torch.tensor(val, dtype=torch.float32)
        # Remove singleton dimensions
        while tensor.dim() > 2:
            tensor = tensor.squeeze(0)
        cleaned[k] = tensor.to(device)
    return cleaned


from torch.utils.tensorboard import SummaryWriter

def train_enhanced_ddpg():
    base_dir = Path.home() / "nuplan"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_dir = base_dir / "exp<REDACTED> / timestamp
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(checkpoint_dir)
    writer = SummaryWriter(log_dir=str(checkpoint_dir / "tb"))
    print(f"Saving checkpoints to: {checkpoint_dir}")

    # Hyperparameters
    buffer_capacity = 10000
    batch_size = 256
    gamma = 0.99
    tau = 0.005
    num_epochs = 100
    exploration_noise = 0.1
    noise_decay = 0.995
    LOG_EVERY = 50  # steps

    torch.set_float32_matmul_precision('high')

    # Initialize models (your Enhanced* already uses ResNet-50 backbone)
    actor = EnhancedDDPGActor().to(device)
    critic = EnhancedDDPGCritic().to(device)
    target_actor = EnhancedDDPGActor().to(device)
    target_critic = EnhancedDDPGCritic().to(device)
    target_actor.load_state_dict(actor.state_dict())
    target_critic.load_state_dict(critic.state_dict())

    # Optimizers
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=5e-4, weight_decay=1e-4)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=1e-3, weight_decay=1e-4)

    # Replay buffer
    replay_buffer = HybridReplayBuffer(buffer_capacity)

    # Scenario setup
    scenario_builder = NuPlanScenarioBuilder(
        data_root=str(base_dir / "dataset"),
        sensor_root=base_dir / "dataset<REDACTED>
        map_root=str(base_dir / "dataset<REDACTED>
        map_version="nuplan-maps-v1.0",
        db_files=[str(p) for p in (base_dir / "dataset<REDACTED>
        verbose=False,
    )

    scenario_filter = ScenarioFilter(
        scenario_types=[
            "changing_lane_to_right", "changing_lane_to_left", "changing_lane",
            "following_lane_with_lead", "following_lane_without_lead"
        ],
        scenario_tokens=None,
        log_names=None,
        map_names=None,
        num_scenarios_per_type=None,
        limit_total_scenarios=.1,
        timestamp_threshold_s=None,
        ego_displacement_minimum_m=None,
        ego_start_speed_threshold=None,
        ego_stop_speed_threshold=None,
        speed_noise_tolerance=None,
        expand_scenarios=False,
        remove_invalid_goals=False,
        shuffle=True
    )

    worker = RayDistributed(
        debug_mode=False,
        log_to_driver=True,
        output_dir=str(checkpoint_dir),
        logs_subdir="ray_logs",
    )
    scenarios = scenario_builder.get_scenarios(scenario_filter, worker)

    # Feature builders
    raster_builder = RasterFeatureBuilder(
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

    global_step = 0

    # Training loop
    for epoch in range(num_epochs):
        epoch_reward = 0.0
        epoch_steps = 0

        for scenario in tqdm(scenarios, desc=f"Epoch {epoch+1}<REDACTED>
            num_iterations = scenario.get_number_of_iterations()
            raster_sequence, vector_sequence, ego_sequence = [], [], []

            for i in range(num_iterations):
                raster = raster_builder.get_features_from_scenario(scenario).data
                if raster.ndim == 2:
                    raster = np.expand_dims(raster, axis=-1)
                raster_sequence.append(raster)
                ego_sequence.append(scenario.get_ego_state_at_iteration(i))
                vector_sequence.append(extract_vector_map(scenario, ego_sequence[-1]))

            max_steps = min(20, len(raster_sequence) - 1)

            for i in range(max_steps):
                state = raster_sequence[i]
                vector_map = vector_sequence[i]
                next_state = raster_sequence[i + 1]
                next_vector_map = vector_sequence[i + 1]
                ego_state = ego_sequence[i]

                # ---- tensors
                state_tensor = torch.tensor(state, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(device)
                vector_tensor = clean_vector_map(vector_map)

                # Shape logs (cheap)
                if global_step % LOG_EVERY == 0:
                    logger.info(f"state_tensor: {tuple(state_tensor.shape)} (B,4,H,W)")
                    log_vmap_shapes(logger, "vector_map", vector_map)

                # ---- policy action + exploration
                with torch.no_grad():
                    controls = actor(state_tensor, vector_tensor)           # [1,12,2]
                    noise = torch.randn_like(controls) * exploration_noise
                    noisy_controls = controls + noise

                # ---- rollout & reward
                controls_np = noisy_controls.cpu().numpy().squeeze(0)       # [12,2]
                trajectory = rollout_kinematic(ego_state, controls_np, timestep=0.5)
                predicted_final = trajectory[-1] if trajectory else ego_state

                tracked_objects = scenario.get_tracked_objects_at_iteration(i + 1)
                reward = compute_enhanced_reward(
                    ego_state, predicted_final, tracked_objects, vector_map['lane_centers']
                )

                # Buffer add (flatten action to 24)
                replay_buffer.add(state, vector_map, controls_np.flatten(), reward, next_state, next_vector_map)

                # Logging reward
                epoch_reward += reward
                epoch_steps += 1
                writer.add_scalar("reward<REDACTED> reward, global_step)
                if global_step % LOG_EVERY == 0:
                    logger.info(f"step={global_step} reward={reward:.4f} buf={len(replay_buffer)}")

                # ---- updates
                if len(replay_buffer) > batch_size:
                    s, vm, a, r, ns, nvm = replay_buffer.sample(batch_size)

                    s_tensor = torch.tensor(s, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
                    a_tensor = torch.tensor(a, dtype=torch.float32).to(device)
                    r_tensor = torch.tensor(r, dtype=torch.float32).to(device)
                    ns_tensor = torch.tensor(ns, dtype=torch.float32).permute(0, 3, 1, 2).to(device)

                    vm_tensors = [clean_vector_map(vmap) for vmap in vm]
                    nvm_tensors = [clean_vector_map(vmap) for vmap in nvm]

                    # ---- target Q
                    with torch.no_grad():
                        next_actions = torch.cat([
                            target_actor(ns_tensor[i:i+1], nvm_tensors[i]) for i in range(batch_size)
                        ], dim=0)                                                                 # [B,12,2]
                        target_q = torch.stack([
                            target_critic(ns_tensor[i:i+1], nvm_tensors[i], next_actions[i:i+1]).squeeze()
                            for i in range(batch_size)
                        ])                                                                         # [B]
                        target_q = r_tensor + gamma * target_q

                    # ---- critic update
                    current_q = torch.stack([
                        critic(s_tensor[i:i+1], vm_tensors[i], a_tensor[i:i+1]).squeeze()
                        for i in range(batch_size)
                    ])
                    critic_loss = F.mse_loss(current_q, target_q)

                    critic_optimizer.zero_grad()
                    critic_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    critic_optimizer.step()

                    # ---- actor update
                    current_actions = torch.cat([
                        actor(s_tensor[i:i+1], vm_tensors[i]) for i in range(batch_size)
                    ], dim=0)
                    actor_loss = -torch.stack([
                        critic(s_tensor[i:i+1], vm_tensors[i], current_actions[i:i+1]).mean()
                        for i in range(batch_size)
                    ]).mean()

                    actor_optimizer.zero_grad()
                    actor_loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                    actor_optimizer.step()

                    # ---- target soft update
                    with torch.no_grad():
                        for t, s_ in zip(target_actor.parameters(), actor.parameters()):
                            t.data.mul_(1.0 - tau).add_(tau * s_.data)
                        for t, s_ in zip(target_critic.parameters(), critic.parameters()):
                            t.data.mul_(1.0 - tau).add_(tau * s_.data)

                    # ---- loss logs
                    writer.add_scalar("loss<REDACTED> critic_loss.item(), global_step)
                    writer.add_scalar("loss<REDACTED> actor_loss.item(), global_step)
                    if global_step % LOG_EVERY == 0:
                        logger.info(f"step={global_step} critic_loss={critic_loss.item():.5f} "
                                    f"actor_loss={actor_loss.item():.5f}")

                global_step += 1

        # epoch logs<REDACTED>
        avg_reward = epoch_reward / max(1, epoch_steps)
        writer.add_scalar("reward<REDACTED> avg_reward, epoch)
        torch.save(actor.state_dict(), checkpoint_dir / f"actor_epoch{epoch+1}.pth")
        torch.save(critic.state_dict(), checkpoint_dir / f"critic_epoch{epoch+1}.pth")
        print(f"Epoch {epoch+1} | avg reward: {avg_reward:.3f} | buffer: {len(replay_buffer)}")

        exploration_noise *= noise_decay

    worker.shutdown()
    writer.close()
    # logging module has no .shutdown; handlers close on program exit


if __name__ == "__main__":
    train_enhanced_ddpg()
