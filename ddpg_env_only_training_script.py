import os
import ray
import torch
import torch.optim as optim
import numpy as np
import random
from pathlib import Path
from datetime import datetime
from torch.nn import functional as F

from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.planning.script.builders import feature_builder
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.training.modeling.models.ddpg_env_model import DDPGEnvModelWrapper
from nuplan.planning.training.modeling.models.ddpg_env_trainer import DDPGEnvironmentReward
from nuplan.planning.training.preprocessing.feature_builders.raster_feature_builder import RasterFeatureBuilder
from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter

# Setup paths
base_path = Path.home() / "nuplan"
os.environ.update({
    'NUPLAN_DATA_ROOT': str(base_path / "dataset"),
    'NUPLAN_EXP_ROOT': str(base_path / "exp"),
    'NUPLAN_DB_FILES': str(base_path / "dataset<REDACTED>
    'NUPLAN_MAPS_ROOT': str(base_path / "dataset<REDACTED>
    'NUPLAN_MAP_VERSION': "nuplan-maps-v1.0",
    'NUPLAN_SENSOR_DATA_ROOT': str(base_path / "dataset<REDACTED>
    'PL_TORCH_DISTRIBUTED_BACKEND': 'gloo'
})
def get_relative_state(scenario, iteration, feature_builder):
    """Get current state relative to ego's position at this iteration"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ego_state = scenario.get_ego_state_at_iteration(iteration)
    ego_pose = ego_state.rear_axle

    # Raster feature (already relative to ego)
    feat = feature_builder.get_features_from_scenario(scenario)
    img = torch.FloatTensor(feat.data).permute(2, 0, 1).unsqueeze(0).to(device)

    # Kinematics (already in ego frame)
    ego_velocity = ego_state.dynamic_car_state.center_velocity_2d
    ego_acceleration = ego_state.dynamic_car_state.center_acceleration_2d
    ego_yaw_rate = ego_state.dynamic_car_state.angular_velocity
    kinematics = torch.tensor([[ego_velocity.x, ego_acceleration.x, ego_yaw_rate]],
                              dtype=torch.float32, device=device)

    # Agents - relative to ego
    tracked_objects = scenario.get_tracked_objects_at_iteration(iteration)
    agents = []

    for agent in tracked_objects.tracked_objects:
        if agent.tracked_object_type in [
            TrackedObjectType.VEHICLE, TrackedObjectType.PEDESTRIAN, TrackedObjectType.BICYCLE
        ]:
            dx = agent.center.x - ego_pose.x
            dy = agent.center.y - ego_pose.y

            angle = -ego_pose.heading
            rx = dx * np.cos(angle) - dy * np.sin(angle)
            ry = dx * np.sin(angle) + dy * np.cos(angle)

            vx = agent.velocity.x - ego_velocity.x
            vy = agent.velocity.y - ego_velocity.y
            rvx = vx * np.cos(angle) - vy * np.sin(angle)
            rvy = vx * np.sin(angle) + vy * np.cos(angle)

            agents.append([rx, ry, rvx, rvy])

    # Pad or truncate to 10 agents
    max_agents = 10
    if len(agents) < max_agents:
        agents.extend([[0, 0, 0, 0]] * (max_agents - len(agents)))
    else:
        agents = agents[:max_agents]

    agents = torch.tensor([agents], dtype=torch.float32, device=device)

    return img, kinematics, agents

def get_relative_trajectory(scenario, start_iter, num_poses):
    """Get future trajectory relative to ego's position at start_iter"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_pose = scenario.get_ego_state_at_iteration(start_iter).rear_axle
    gt = []

    for j in range(num_poses):
        idx = min(start_iter + j, scenario.get_number_of_iterations() - 1)
        ego = scenario.get_ego_state_at_iteration(idx).rear_axle

        # Calculate relative position
        dx = ego.x - base_pose.x
        dy = ego.y - base_pose.y

        # Rotate into base frame
        angle = -base_pose.heading
        rx = dx * np.cos(angle) - dy * np.sin(angle)
        ry = dx * np.sin(angle) + dy * np.cos(angle)

        # Relative heading
        dheading = ego.heading - base_pose.heading
        # Normalize to [-π, π]
        dheading = (dheading + np.pi) % (2 * np.pi) - np.pi

        gt.extend([rx, ry, dheading])

    return torch.tensor(gt, device=device).view(1, num_poses, 3)

def calculate_reward(pred_traj, gt_traj):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    """Improved reward function using relative coordinates"""
    # Position error (L2 distance)
    pos_error = torch.norm(pred_traj[..., :2] - gt_traj[..., :2], dim=-1)

    # Heading error (angular difference)
    heading_diff = pred_traj[..., 2] - gt_traj[..., 2]
    heading_error = torch.atan2(torch.sin(heading_diff), torch.cos(heading_diff)).abs()

    # Progress reward (distance traveled)
    progress = torch.norm(pred_traj[:, -1, :2], dim=1)

    # Comfort penalty (acceleration and jerk)
    # First derivative (velocity)
    vel = torch.diff(pred_traj[:, :, :2], dim=1)
    # Second derivative (acceleration)
    accel = torch.diff(vel, dim=1).norm(dim=2)
    # Third derivative (jerk)
    jerk = torch.diff(accel, dim=1)

    # Angular acceleration
    ang_vel = torch.diff(pred_traj[:, :, 2], dim=1)
    ang_accel = torch.diff(ang_vel, dim=1).abs()

    # Combined reward
    reward = (
        1.0 * progress +
        -0.5 * pos_error.mean(dim=1) +
        -0.2 * heading_error.mean(dim=1) +
        -0.01 * accel.mean(dim=1) +
        -0.001 * jerk.mean(dim=1) +
        -0.005 * ang_accel.mean(dim=1)
    )

    return reward
def main():
    NUM_EPISODES = 100
    BATCH_SIZE = 32
    BUFFER_SIZE = 10000
    TAU = 0.005
    GAMMA = 0.99
    LR = 3e-4
    NOISE_STD = 0.2
    NUM_POSES = 16

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = base_path / "exp" / "ddpg_env_model" / timestamp
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "training.log"

    def log(msg):
        print(msg)
        with open(log_file, "a") as f:
            f.write(msg + "\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Using device: {device}")

    # Models
    ts = TrajectorySampling(time_horizon=NUM_POSES * 0.5, num_poses=NUM_POSES)
    model = DDPGEnvModelWrapper([], [], ts).to(device)
    target = DDPGEnvModelWrapper([], [], ts).to(device)
    target.load_state_dict(model.state_dict())
    target.eval()

    reward_fn = DDPGEnvironmentReward()
    optim_ = optim.Adam(model.parameters(), lr=LR)
    buffer = []

    # Scenario setup
    ray.init(ignore_reinit_error=True)
    builder = NuPlanScenarioBuilder(
        data_root=os.environ["NUPLAN_DATA_ROOT"],
        sensor_root=os.environ["NUPLAN_SENSOR_DATA_ROOT"],
        map_root=os.environ["NUPLAN_MAPS_ROOT"],
        map_version=os.environ["NUPLAN_MAP_VERSION"],
        db_files=[str(p) for p in Path(os.environ["NUPLAN_DB_FILES"]).glob("*.db")],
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
        limit_total_scenarios=.9,
        timestamp_threshold_s=None,
        ego_displacement_minimum_m=None,
        ego_start_speed_threshold=None,
        ego_stop_speed_threshold=None,
        speed_noise_tolerance=None,
        expand_scenarios=False,
        remove_invalid_goals=False,
        shuffle=True
    )

    scenarios = builder.get_scenarios(scenario_filter, SingleMachineParallelExecutor(use_process_pool=False))
    feature_builder = RasterFeatureBuilder(
        map_features={"LANE": 1, "INTERSECTION": 2, "STOP_LINE": 3},
        num_input_channels=4,
        target_width=224,
        target_height=224,
        target_pixel_size=0.2,
        ego_width=2.297,
        ego_front_length=4.049,
        ego_rear_length=1.127,
        ego_longitudinal_offset=0.25,
        baseline_path_thickness=1
    )

    log(f"Loaded {len(scenarios)} scenarios")

    for ep in range(NUM_EPISODES):
        scenario = scenarios[ep % len(scenarios)]

        log(f"\n=== Episode {ep+1}<REDACTED> === | Scenario: {scenario.scenario_name}")
        total_reward = 0

        base_pose = scenario.get_ego_state_at_iteration(0).rear_axle
        for i in range(scenario.get_number_of_iterations() - 1):
            # 1. Get current state (relative coordinates)
            img, kinematics, agents = get_relative_state(scenario, i, feature_builder)


            # 2. Predict action (with exploration noise)
            with torch.no_grad():
                pred = model.actor(img, kinematics, agents)
                noise = torch.randn_like(pred) * NOISE_STD
                action = pred + noise

            # 3. Get ground truth trajectory (relative to current position)
            gt = get_relative_trajectory(scenario, i, NUM_POSES)

            # 4. Calculate reward
            # Reshape action to match gt dimensions [1, NUM_POSES, 3]
            action_traj = action.view(1, NUM_POSES, 3)
            reward = calculate_reward(action_traj, gt)
            total_reward += reward.item()

            # 5. Store experience
            buffer.append((
                img.cpu(),
                kinematics.cpu(),
                agents.cpu(),
                action.cpu(),  # The noisy action we actually took
                reward.item()
            ))

            # 6. Train when buffer is full
            if len(buffer) > BATCH_SIZE:
                batch = random.sample(buffer, BATCH_SIZE)
                imgs, kinematics_b, agents_b, actions, rewards = zip(*batch)

                # Convert to tensors
                imgs = torch.cat(imgs).to(device)
                kinematics_b = torch.cat(kinematics_b).to(device)
                agents_b = torch.cat(agents_b).to(device)
                actions = torch.cat(actions).to(device)
                rews = torch.tensor(rewards, device=device).unsqueeze(1)

                # Pass ALL THREE inputs to the actor
                pred_acts = model.actor(imgs, kinematics_b, agents_b)

                # Calculate policy loss + regularization
                policy_loss = -rews.mean()  # We want to maximize reward
                mse_loss = F.mse_loss(pred_acts, actions)  # Regularization
                loss = policy_loss + 0.1 * mse_loss

                optim_.zero_grad()
                loss.backward()
                optim_.step()

                # Target update
                for p, t in zip(model.parameters(), target.parameters()):
                    t.data.copy_(TAU * p.data + (1 - TAU) * t.data)

            if i % 10 == 0:
                log(f"[Step {i}] Reward: {reward.item():.4f}")

        log(f"Episode {ep+1} reward: {total_reward:.2f}")

        # Save every 10 episodes
        if (ep + 1) % 10 == 0:
            path = log_dir / f"model_ep{ep+1}.pth"
            torch.save(model.state_dict(), path)
            log(f"Saved checkpoint: {path}")

    torch.save(model.state_dict(), log_dir / "final_model.pth")
    log("Training done!")


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    torch.cuda.empty_cache()
    main()
