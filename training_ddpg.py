import os
import ray
import torch
import torch.optim as optim
import numpy as np
import random
from pathlib import Path
from datetime import datetime
from torch.nn import functional as F

from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.training.preprocessing.feature_builders.raster_feature_builder import RasterFeatureBuilder
from nuplan.planning.training.preprocessing.target_builders.ego_trajectory_target_builder import EgoTrajectoryTargetBuilder
from nuplan.planning.training.modeling.models.ddpg_model import DDPGModelWrapper
from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
from nuplan.planning.utils.multithreading.worker_ray import RayDistributed
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

torch.backends.cudnn.benchmark = True
torch.autograd.set_detect_anomaly(True)
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

# --- Setup ---
base_path = Path.home() / "nuplan"
os.environ.update({
    'NUPLAN_DATA_ROOT': str(base_path / "dataset"),
    'NUPLAN_EXP_ROOT': str(base_path / "exp"),
    'NUPLAN_DB_FILES': str(base_path / "dataset<REDACTED>
    'NUPLAN_MAPS_ROOT': str(base_path / "dataset<REDACTED>
    'NUPLAN_MAP_VERSION': "nuplan-maps-v1.0",
    'PL_TORCH_DISTRIBUTED_BACKEND': 'gloo',
    'NUPLAN_SENSOR_DATA_ROOT': str(base_path / "dataset<REDACTED>
})

# # --- Dynamic Hyperparameter Templates ---
# INIT_HYPERPARAMS = {
#     'ACTOR_LR': .005,
#     'CRITIC_LR': .005,
#     'GAMMA': 0.95,
#     'TAU': 0.001,
#     'NOISE_DECAY': 0.995
# }

# def dynamic_hyperparams(loss, episode):
#     return {
#         'ACTOR_LR': max(1e-6, INIT_HYPERPARAMS['ACTOR_LR'] * (0.95 ** (episode <REDACTED> 20))),
#         'CRITIC_LR': max(1e-5, INIT_HYPERPARAMS['CRITIC_LR'] * (0.95 ** (episode <REDACTED> 20))),
#         'GAMMA': INIT_HYPERPARAMS['GAMMA'] - min(0.3, loss * 0.01),
#         'TAU': INIT_HYPERPARAMS['TAU'],
#         'NOISE_DECAY': INIT_HYPERPARAMS['NOISE_DECAY'] * (0.99 ** (episode <REDACTED> 10)),
#     }

def print_pose_table(pred, expert, episode_num):
    print(f"\nEpisode {episode_num} Pose Comparison:")
    print(f"{'Index':<5} | {'Expert_x':>8} | {'Expert_y':>8} | {'Expert_θ':>8} || {'Pred_x':>8} | {'Pred_y':>8} | {'Pred_θ':>8}")
    print("-" * 70)
    for i, (e, p) in enumerate(zip(expert, pred)):
        print(f"{i:<5} | {e[0]:>8.3f} | {e[1]:>8.3f} | {e[2]:>8.3f} || {p[0]:>8.3f} | {p[1]:>8.3f} | {p[2]:>8.3f}")

class ReplayBuffer:
    def __init__(self, capacity): self.capacity, self.buffer, self.position = capacity, [], 0
    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity: self.buffer.append(None)
        self.buffer[self.position] = (state.copy(), action.copy(), reward, next_state.copy(), done)
        self.position = (self.position + 1) % self.capacity
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        return tuple(np.array(x) for x in zip(*batch))
    def __len__(self): return len(self.buffer)
    def shrink(self, retain_ratio=0.1):
        retain = int(len(self.buffer) * retain_ratio)
        self.buffer = random.sample(self.buffer, retain)
        self.position = retain % self.capacity

# class OUNoise:
#     def __init__(self, dim, mu=0.0, theta=0.15, sigma=0.5):
#         self.action_dim, self.mu, self.theta = dim, mu, theta
#         self.initial_sigma = sigma
#         self.sigma = sigma
#         self.reset()
#
#     def reset(self):
#         self.state = np.ones(self.action_dim) * self.mu
#
#     def sample(self):
#         dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(self.action_dim)
#         self.state += dx
#         return self.state.reshape(-1, 3)

# Dynamic reward weights based on episode
#def get_reward_weights(episode):
#    # Linearly shift emphasis from imitation (deviation) to steering penalty as episodes progress
#    w_deviation = max(0.1, 0.5 - 0.01 * (episode <REDACTED> 10))
#    w_heading = min(0.5, 0.3 + 0.01 * (episode <REDACTED> 10))
#    w_speed = 0.2
#    w_steering_penalty = min(0.3, 0.05 * (episode <REDACTED> 10))
#    return w_deviation, w_heading, w_speed, w_steering_penalty

# Reward with penalty integration
#def calculate_total_reward(action, expert_traj, episode):
#    w_dev, w_head, w_spd, w_steer = get_reward_weights(episode)

#    deviation = np.linalg.norm(action[:, :2] - expert_traj[:, :2], axis=1).mean()
#    heading_diff = action[:, 2] - expert_traj[:, 2]
#    heading_error = np.abs(np.arctan2(np.sin(heading_diff), np.cos(heading_diff))).mean()
#    speed = np.linalg.norm(action[-1, :2])
#    speed_error = np.abs(speed - 13.0)  # target speed 13 m<REDACTED>

    # Penalty for abrupt steering (change in heading between steps)
#    steering_changes = np.diff(action[:, 2])
#    steering_penalty = np.mean(np.abs(steering_changes)) if len(steering_changes) > 1 else 0

#    total = - (w_dev * deviation + w_head * heading_error + w_spd * speed_error + w_steer * steering_penalty)
#    return float(np.clip(total, -10, 1))

def reward_function(ego_state, lead_state ,log_fn=None):  #, params):
    # Inputs
    ego_x, ego_y, ego_v = ego_state['x'], ego_state['y'], ego_state['v']
    lead_x, lead_y, lead_v = lead_state['x'], lead_state['y'], lead_state['v']

    delta_x = lead_x - ego_x
    delta_y = lead_y - ego_y

    desired_distance = 1 # params["desired_distance"]      # e.g., 10 meters
    # safe_distance_margin = params["distance_margin"]   # e.g., ±2 meters

    # Calculate longitudinal distance between vehicles
    delta_x = lead_x - ego_x
    distance_error = abs(delta_x - desired_distance)
    print(f"lead_x : {lead_x}, ego_x : {ego_x}, delta_x : {delta_x}, distance_error : {distance_error}")

    # Calculate speed error
    speed_error = abs(ego_v - lead_v)
    print(f"lead_v : {lead_v}, ego_v : {ego_v}, speed_error : {speed_error}")
    # Lateral deviation (for straight-line, lateral is y)
    # lateral_deviation = abs(ego_y - lead_y)

    # Penalize high acceleration (smooth driving)
    #  acc_penalty = abs(ego_acc)

    # Collision penalty
    # collision = delta_x < 1.0  # consider collision if too close

    # Reward components
    distance_reward = -distance_error  # closer to desired distance is better
    speed_reward = -speed_error

    # lateral_penalty = -5.0 * lateral_deviation
    # acc_penalty = -0.1 * acc_penalty
    # collision_penalty = -100.0 if collision else 0.0

    if log_fn:
        log_fn(f"lead_x: {lead_x:.3f}, ego_x: {ego_x:.3f}, delta_x: {delta_x:.3f}, distance_error: {distance_error:.3f}")
        log_fn(f"lead_v: {lead_v:.3f}, ego_v: {ego_v:.3f}, speed_error: {speed_error:.3f}")

    # Total reward
    reward = distance_reward + speed_reward  # + lateral_penalty # + acc_penalty + collision_penalty

    return reward

def get_true_expert_trajectory(scenario, iteration):
    """Get the ego's OWN future trajectory as expert"""
    expert = []
    for i in range(12):  # Next 12 steps
        idx = min(iteration + i, scenario.get_number_of_iterations() - 1)
        state = scenario.get_ego_state_at_iteration(idx)
        expert.append({
            'x': state.rear_axle.x,
            'y': state.rear_axle.y,
            'v': state.dynamic_car_state.speed
        })
    return expert

def get_ego_state(scenario, iteration: int) -> dict:
    """Simplest possible ego state (x,y,v)"""
    state = scenario.get_ego_state_at_iteration(iteration)
    return {
        'x': state.rear_axle.x,  # Confirm local coordinates
        'y': state.rear_axle.y,
        'v': state.dynamic_car_state.speed
        # 'heading': state.rear_axle.heading
    }

# def log_action_and_expert(log_fn, action, expert, iteration):
#     """Handles both EgoState objects and dictionary formats properly"""
#     # Get initial state (handling both formats)
#     if isinstance(expert[0], dict):
#         current_ego_x = expert[0]['x']
#         current_ego_y = expert[0]['y']
#         current_ego_v = expert[0]['v']
#     else:  # EgoState object
#         current_ego_x = expert[0].rear_axle.x
#         current_ego_y = expert[0].rear_axle.y
#         current_ego_v = expert[0].dynamic_car_state.speed
#
#     log_lines = [
#         f"[Step {iteration}] Predicted vs Expert Trajectory:",
#         "Idx   |   Pred_x |   Pred_y |   Pred_v ||    Exp_x |    Exp_y |    Exp_v |   ΔDist",
#         "-" * 80
#     ]
#
#     for i in range(len(action)):
#         # Predicted state (relative to current)
#         pred_x = current_ego_x + action[i][0]
#         pred_y = current_ego_y + action[i][1]
#         pred_v = current_ego_v + action[i][2]
#
#         # Expert state (handle both formats)
#         if isinstance(expert[i], dict):
#             exp_x = expert[i]['x']
#             exp_y = expert[i]['y']
#             exp_v = expert[i]['v']
#         else:  # EgoState object
#             exp_x = expert[i].rear_axle.x
#             exp_y = expert[i].rear_axle.y
#             exp_v = expert[i].dynamic_car_state.speed
#
#         dist_error = np.sqrt((pred_x-exp_x)**2 + (pred_y-exp_y)**2)
#
#         log_lines.append(
#             f"{i:<5} | {pred_x:>8.2f} | {pred_y:>8.2f} | {pred_v:>8.2f} || "
#             f"{exp_x:>8.2f} | {exp_y:>8.2f} | {exp_v:>8.2f} | {dist_error:>8.2f}"
#         )
#
#     # Handle output
#     if hasattr(log_fn, 'write'):
#         log_fn.write("\n".join(log_lines) + "\n")
#     else:
#         log_fn("\n".join(log_lines))

# def improved_reward(action, expert_traj, episode):
#     # Normalize expert trajectory
#     # expert_traj[:, :2] *= 1.0 / 50.0  # assuming map range
#     # expert_traj[:, 2] *= 1.0 / np.pi
#
#     # action[:, :2] *= 1.0 / 50.0
#     # action[:, 2] *= 1.0 / np.pi
#     progress = np.linalg.norm(action[-1, :2]) / (np.linalg.norm(expert_traj[-1, :2]) + 1e-6)
#     print(f"action[:,2] , expert_traj[:, 2] , action[:, 2] - expert_traj[:, 2] , np.cos(action[:, 2] - expert_traj[:, 2])")
#     heading_reward = np.cos(action[:, 2] - expert_traj[:, 2]).mean()
#     speed = np.linalg.norm(action[-1, :2])
#     speed_reward = 1 - np.minimum(1, np.abs(speed - 13.0) / 5.0)
#     steering_changes = np.diff(action[:, 2])
#     smoothness = np.exp(-0.5 * np.mean(steering_changes**2)) if len(steering_changes) > 0 else 1.0
#
#     # if episode < 100:
#     #     reward = progress + 0.5 * speed_reward
#     # elif episode < 300:
#     #     reward = 0.6 * progress + 0.3 * heading_reward + 0.1 * speed_reward
#     # else:
#     #     reward = 0.4 * progress + 0.3 * heading_reward + 0.2 * speed_reward + 0.1 * smoothness
#     reward = 0.4 * progress + 0.3 * heading_reward  # + 0.2 * speed_reward  # + 0.1 * smoothness
#
#     # Clip final reward to prevent explosion
#     return float(np.clip(reward, -10, 2))  # Adjust as needed


def run_sanity_checks(scenario, iteration, action):
    """Completely type-safe sanity checks for NuPlan trajectories"""
    # Get current ego state (always EgoState object)
    current_ego = scenario.get_ego_state_at_iteration(iteration)

    # Get expert trajectory - handle both generator and list cases
    try:
        expert_traj = list(scenario.get_expert_ego_trajectory())
    except AttributeError:
        expert_traj = scenario.expert_trajectory  # Fallback if different API

    # Convert first expert state to dict safely
    expert_start = {
        'x': getattr(expert_traj[0], 'rear_axle', expert_traj[0]).x,
        'y': getattr(expert_traj[0], 'rear_axle', expert_traj[0]).y,
        'v': getattr(getattr(expert_traj[0], 'dynamic_car_state', expert_traj[0]), 'speed', 0.0)
    }

    print("\n=== SANITY CHECK 1: Ego vs Expert (t=0) ===")
    print(f"Ego Position:  ({current_ego.rear_axle.x:.2f}, {current_ego.rear_axle.y:.2f})")
    print(f"Expert t=0:    ({expert_start['x']:.2f}, {expert_start['y']:.2f})")
    print(f"Are equal?     {abs(current_ego.rear_axle.x - expert_start['x']) < 0.01}")

    print("\n=== SANITY CHECK 2: Expert Trajectory Progression ===")
    for i in range(min(3, len(expert_traj)-1)):
        try:
            current = expert_traj[i]
            next_state = expert_traj[i+1]

            dx = next_state.rear_axle.x - current.rear_axle.x
            dy = next_state.rear_axle.y - current.rear_axle.y
            dist = (dx**2 + dy**2)**0.5
            speed = current.dynamic_car_state.speed

            print(f"Expert t={i}→{i+1}: Δ={dist:.2f}m | Speed={speed:.2f}m<REDACTED>
        except AttributeError as e:
            print(f"Error at step {i}: {str(e)}")
            break

    print("\n=== SANITY CHECK 3: Action vs Expert ===")
    try:
        pred_x = current_ego.rear_axle.x + action[0][0]
        pred_y = current_ego.rear_axle.y + action[0][1]
        expert_next = expert_traj[1]
        expert_x = expert_next.rear_axle.x
        expert_y = expert_next.rear_axle.y
        error = ((pred_x-expert_x)**2 + (pred_y-expert_y)**2)**0.5

        print(f"Predicted: ({pred_x:.2f}, {pred_y:.2f})")
        print(f"Expert:    ({expert_x:.2f}, {expert_y:.2f})")
        print(f"Error:     {error:.2f}m")
    except Exception as e:
        print(f"Comparison failed: {str(e)}")

def main():

    NUM_EPISODES = 10
    BATCH_SIZE = 32
    BUFFER_SIZE = int(1e6)
    # WARMUP_STEPS = 100
    ACTOR_LR = .005
    CRITIC_LR = .005
    GAMMA = 0.95
    TAU = 0.001
    # NOISE_DECAY = 0.995
    # XY_SCALE = 5.0
    # HEADING_SCALE = np.pi
    # DESIRED_DISTANCE = 1.0

    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    EXP_ROOT = base_path / "exp" / "training" / "ddpg_training_run" / timestamp
    CHECKPOINTS = EXP_ROOT / "checkpoints"
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    LOG_FILE = EXP_ROOT / "training_log.txt"
    log_writer = open(LOG_FILE, "w")

    def log(msg):
        print(msg)
        log_writer.write(msg + "\n")
        log_writer.flush()

    try:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        log(f"Using device: {device}")
        if torch.cuda.is_available():
            log(f"CUDA: {torch.cuda.get_device_name(0)}")

        # Initialize training components
        future_sampling = TrajectorySampling(time_horizon=6.0, num_poses=12)
        feature_builders = [RasterFeatureBuilder(
            map_features={"LANE": 1, "INTERSECTION": 1.0, "STOP_LINE": 0.5, "CROSSWALK": 0.5},
            num_input_channels=4, target_width=224, target_height=224, target_pixel_size=0.5,
            ego_width=2.297, ego_front_length=4.049, ego_rear_length=1.127,
            ego_longitudinal_offset=0.0, baseline_path_thickness=1)]
        target_builders = [EgoTrajectoryTargetBuilder(future_sampling)]

        model = DDPGModelWrapper(future_sampling, feature_builders, target_builders, 512, 512, 256, 3, True, 'resnet18').to(device)
        target_model = DDPGModelWrapper(future_sampling, feature_builders, target_builders, 512, 512, 256, 3, False, 'resnet18').to(device)
        target_model.load_state_dict(model.state_dict())
        target_model.eval()

        # Initial optimizer with default LR
        actor_optimizer = optim.Adam(model.actor.parameters(), lr=ACTOR_LR)
        critic_optimizer = optim.Adam(model.critic.parameters(), lr=CRITIC_LR)

        ray.init(ignore_reinit_error=True)
        builder = NuPlanScenarioBuilder(
            data_root=os.environ["NUPLAN_DATA_ROOT"],
            sensor_root=os.environ["NUPLAN_SENSOR_DATA_ROOT"],
            map_root=os.environ["NUPLAN_MAPS_ROOT"],
            map_version=os.environ["NUPLAN_MAP_VERSION"],
            db_files=[str(p) for p in (Path(os.environ["NUPLAN_DB_FILES"])).glob("*.db")],
            verbose=True,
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
        scenario_worker = SingleMachineParallelExecutor(max_workers=2, use_process_pool=False)
        scenarios = builder.get_scenarios(scenario_filter, scenario_worker)

        if not scenarios:
            log("No scenarios matched the filter.")
            return

        log(f"{len(scenarios)} scenarios loaded for training.")

        # Initialize state
        replay_buffer = ReplayBuffer(BUFFER_SIZE)
        #noise = OUNoise(dim=future_sampling.num_poses * 3)
        global_step = 0
        best_reward = float("-inf")

        # Start training episodes
        for episode in range(NUM_EPISODES):
            log(f"\nStarting Episode {episode+1}")
            scenario = scenarios[episode % len(scenarios)]
            state = feature_builders[0].get_features_from_scenario(scenario).data
            total_reward, episode_losses = 0, []
            #noise.reset()


            # Update exploration noise per episode
            #noise.sigma = max(0.1, noise.initial_sigma * (NOISE_DECAY ** episode))
            #log(f"Exploration sigma set to: {noise.sigma:.4f}")


            # Initialize vehicle parameters (these are standard NuPlan parameters)

            for iteration in range(scenario.get_number_of_iterations() - 1):
                global_step += 1
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device).permute(0, 3, 1, 2)


                # expert_traj = np.array([
                #     [
                #         scenario.get_ego_state_at_iteration(min(iteration + i, scenario.get_number_of_iterations() - 1)).rear_axle.x - ego_ref.x,
                #         scenario.get_ego_state_at_iteration(min(iteration + i, scenario.get_number_of_iterations() - 1)).rear_axle.y - ego_ref.y,
                #         scenario.get_ego_state_at_iteration(min(iteration + i, scenario.get_number_of_iterations() - 1)).rear_axle.heading - ego_ref.heading
                #     ] for i in range(future_sampling.num_poses)
                # ])
                #
                # # Action selection
                # with torch.no_grad():
                #     if global_step < WARMUP_STEPS:
                #         action = expert_traj
                #     else:
                #         features = {"raster": type('obj', (object,), {"data": state_tensor})()}
                #         raw_action = model.actor(model.cnn_encoder(features["raster"].data))
                #         action = raw_action.cpu().numpy()[0].reshape(future_sampling.num_poses, 3)
                #         #action += noise.sample() * max(0.1, NOISE_DECAY ** global_step)
                #
                #         action[:, :2] *= XY_SCALE
                #         action[:, 2] *= HEADING_SCALE
                # # Calculate reward
                # reward = reward_function(action, expert_traj)


                with torch.no_grad():
                    # Get model action
                    features = {"raster": type('obj', (object,), {"data": state_tensor})()}
                    encoded = model.cnn_encoder(features["raster"].data)
                    raw_action = model.actor(encoded)
                    action = raw_action.cpu().numpy()[0].reshape(future_sampling.num_poses, 3)

                    # Get states
                    # current_ego = scenario.get_ego_state_at_iteration(iteration)
                    next_state = feature_builders[0].get_features_from_scenario(scenario).data
                    done = iteration >= scenario.get_number_of_iterations() - 2

                    # Run checks
                    run_sanity_checks(scenario, iteration, action)

                    # Calculate reward (use proper expert state)
                    # expert_state = get_expert_traj_dict(scenario, iteration, 1)[0]

                    # reward = reward_function(
                    #     {'x': current_ego.rear_axle.x, 'y': current_ego.rear_axle.y, 'v': current_ego.dynamic_car_state.speed},
                    #     expert_state,
                    #     log_fn=log
                    # )

                    # In your training loop:
                    current_ego = scenario.get_ego_state_at_iteration(iteration)
                    expert_traj = get_true_expert_trajectory(scenario, iteration)

                    # Verify alignment
                    print(f"Current Ego: ({current_ego.rear_axle.x:.2f}, {current_ego.rear_axle.y:.2f})")
                    print(f"Expert t=0: ({expert_traj[0]['x']:.2f}, {expert_traj[0]['y']:.2f})")

                    # Calculate reward using proper expert
                    reward = reward_function(
                        {'x': current_ego.rear_axle.x, 'y': current_ego.rear_axle.y, 'v': current_ego.dynamic_car_state.speed},
                        expert_traj[0],  # First future state
                        log_fn=log
                    )

                    # Store in buffer
                    replay_buffer.push(state, action, reward, next_state, done)
                    total_reward += reward
                # # --- Imitation Learning ---
                # if global_step < WARMUP_STEPS:
                #     #actor_optimizer.zero_grad()
                #     #predicted = model.actor(model.cnn_encoder(state_tensor)).view(1, -1)
                #     #target_scaled = expert_traj.copy()
                #     #target_scaled[:, :2] <REDACTED> XY_SCALE
                #     #target_scaled[:, 2] <REDACTED> HEADING_SCALE
                #     #target = torch.FloatTensor(target_scaled.reshape(1, -1)).to(device)
                #     #imitation_loss = F.mse_loss(predicted, target)
                #     #imitation_loss.backward()
                #     #torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 0.5)
                #     #actor_optimizer.step()
                #     #log(f"Imitation step {global_step} | Loss: {imitation_loss.item():.4f}")
                #     #continue
                #
                #     IM_EPI = 20
                #     BLEND_EPI = 50
                #
                #     if episode < IM_EPI:
                #         # Pure imitation
                #         actor_optimizer.zero_grad()
                #         predicted = model.actor(model.cnn_encoder(state_tensor)).view(1, -1)
                #         target_scaled = expert_traj.copy()
                #         target_scaled[:, :2] <REDACTED> XY_SCALE
                #         target_scaled[:, 2] <REDACTED> HEADING_SCALE
                #         target = torch.FloatTensor(target_scaled.reshape(1, -1)).to(device)
                #         imitation_loss = F.mse_loss(predicted, target)
                #         imitation_loss.backward()
                #         torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 0.5)
                #         actor_optimizer.step()
                #         log(f"Imitation (pure) step {global_step} | Loss: {imitation_loss.item():.4f}")
                #         continue
                #
                #     elif IM_EPI <= episode < BLEND_EPI:
                #         # Blended IL + RL
                #         blend_ratio = (episode - IM_EPI) / (BLEND_EPI - IM_EPI)
                #         predicted = model.actor(model.cnn_encoder(state_tensor)).view(1, -1)
                #         target_scaled = expert_traj.copy()
                #         target_scaled[:, :2] <REDACTED> XY_SCALE
                #         target_scaled[:, 2] <REDACTED> HEADING_SCALE
                #         target = torch.FloatTensor(target_scaled.reshape(1, -1)).to(device)
                #         imitation_loss = F.mse_loss(predicted, target)
                #
                #         rl_loss = -model.critic_forward({"raster": type('obj', (object,), {"data": state_tensor})()}, predicted).mean()
                #
                #         total_loss = (1 - blend_ratio) * imitation_loss + blend_ratio * rl_loss
                #
                #         actor_optimizer.zero_grad()
                #         total_loss.backward()
                #         torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 0.5)
                #         actor_optimizer.step()
                #
                #         log(f"Imitation+RL step {global_step} | IL: {imitation_loss.item():.4f}, RL: {rl_loss.item():.4f}, Blend: {blend_ratio:.2f}")
                #         continue


                # ---  RL  ---

                if len(replay_buffer) > BATCH_SIZE:
                    torch.cuda.empty_cache()
                    states, actions, rewards, next_states, dones = replay_buffer.sample(BATCH_SIZE)
                    states_tensor = torch.FloatTensor(states).permute(0, 3, 1, 2).to(device)
                    actions_tensor = torch.FloatTensor(actions).view(BATCH_SIZE, -1).to(device)
                    rewards_tensor = torch.FloatTensor(rewards).unsqueeze(1).to(device)
                    dones_tensor = torch.FloatTensor(dones).unsqueeze(1).to(device)
                    next_states_tensor = torch.FloatTensor(next_states).permute(0, 3, 1, 2).to(device)

                    with torch.no_grad():
                        next_features = {"raster": type('obj', (object,), {"data": next_states_tensor})()}
                        next_actions = target_model(next_features)["action"].view(BATCH_SIZE, -1)
                        target_q = target_model.critic_forward(next_features, next_actions)
                        target_q = rewards_tensor + GAMMA * (1 - dones_tensor) * target_q

                    current_features = {"raster": type('obj', (object,), {"data": states_tensor})()}
                    current_q = model.critic_forward(current_features, actions_tensor)
                    critic_loss = F.mse_loss(current_q, target_q)

                    if torch.isnan(critic_loss).any():
                        log(f"NaN in loss, skipping iteration {iteration}")
                        continue

                    critic_optimizer.zero_grad()
                    critic_loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.critic.parameters(), 0.5)
                    critic_optimizer.step()

                    if global_step % 2 == 0:
                        pred_actions = model.actor(model.cnn_encoder(current_features["raster"].data)).view(BATCH_SIZE, -1)
                        actor_loss = -model.critic_forward(current_features, pred_actions).mean()
                        actor_optimizer.zero_grad()
                        actor_loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 0.5)
                        actor_optimizer.step()

                        # Soft update target model
                        for t_param, param in zip(target_model.parameters(), model.parameters()):
                            t_param.data.copy_(TAU * param.data + (1 - TAU) * t_param.data)

                    # # Print states and rewards periodically
                    # if iteration % 10 == 0:
                    #     print(f"\nStep {iteration}:")
                    #     print(f"Ego: ({ego['x']:.1f}, {ego['y']:.1f}) @ {ego['v']:.1f}m<REDACTED>
                    #     print(f"Target: ({target['x']:.1f}, {target['y']:.1f}) @ {target['v']:.1f}m<REDACTED>
                    #     print(f"Reward: {reward:.2f}")
                    #
                    #     # Calculate and print reward components
                    #     position_error = np.linalg.norm(np.array(ego['x']) - np.array(target['x']))
                    #     heading_diff = abs(ego['y'] - target['y'])
                    #     heading_error = np.arctan2(np.sin(heading_diff), np.cos(heading_diff))
                    #     velocity_error = abs(ego['v'] - target['v'])
                    #
                    #     log("\nReward Components:")
                    #     log(f"Position Error: {position_error:.4f}")
                    #     log(f"Heading Error: {heading_error:.4f}")
                    #     log(f"Velocity Error: {velocity_error:.4f}")

                    episode_losses.append(critic_loss.item())

                # --- Episode Summary ---
                avg_loss = np.mean(episode_losses) if episode_losses else 0
                log(f"\nEpisode {episode + 1} Summary:")
                log(f"Total Reward: {total_reward:.2f}")
                log(f"Avg Loss: {avg_loss:.4f}")
                #log(f"Exploration Noise: {noise.sigma:.4f}")
                log(f"Buffer Size: {len(replay_buffer)}")

            # --- Dynamic learning rates ---
            # updated_params = dynamic_hyperparams(avg_loss, episode)
            # new_actor_lr = updated_params['ACTOR_LR']
            # new_critic_lr = updated_params['CRITIC_LR']
            # GAMMA = updated_params['GAMMA']
            # TAU = updated_params['TAU']
            # NOISE_DECAY = updated_params['NOISE_DECAY']
            #
            # for param_group in actor_optimizer.param_groups:
            #     param_group["lr"] = new_actor_lr
            # for param_group in critic_optimizer.param_groups:
            #     param_group["lr"] = new_critic_lr
            #
            # log(f"Adjusted hyperparameters at Episode {episode + 1}:")
            # log(f"  ACTOR_LR: {new_actor_lr:.6f}, CRITIC_LR: {new_critic_lr:.6f}")
            # log(f"  GAMMA: {GAMMA:.4f}, TAU: {TAU:.4f}, NOISE_DECAY: {NOISE_DECAY:.6f}")

            #--- Log best model ---
            if total_reward > best_reward:
                best_reward = total_reward
                torch.save(model.state_dict(), CHECKPOINTS / f"ddpg_best.pth")
                log(f"New best model saved! episode {episode + 1} reward {int(total_reward)}")

            # --- Save checkpoint every 5 episodes ---
            if (episode + 1) % 5 == 0:
                save_path = CHECKPOINTS / f"ddpg_r{int(total_reward)}_ep{episode + 1}.pth"
                torch.save(model.state_dict(), save_path)
                log(f"Checkpoint saved: {save_path}")

            # --- Pose table log every 50 episodes ---
            # if (episode + 1) % 1 == 0:
            #     log("Logging predicted vs expert poses:")
            #     print_pose_table(action, expert_traj, episode + 1)

            # --- Post episode cleanup ---
            torch.cuda.empty_cache()
            replay_buffer.shrink(retain_ratio=0.2)

    except Exception as e:
        log(f"ERROR: {str(e)}")

    finally:
        if ray.is_initialized():
            ray.shutdown()
        log_writer.close()


if __name__ == "__main__":
    main()
import os
import ray
import torch
import torch.optim as optim
import numpy as np
import random
from pathlib import Path
from datetime import datetime
from torch.nn import functional as F

from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.training.preprocessing.feature_builders.raster_feature_builder import RasterFeatureBuilder
from nuplan.planning.training.preprocessing.target_builders.ego_trajectory_target_builder import EgoTrajectoryTargetBuilder
from nuplan.planning.training.modeling.models.ddpg_model import DDPGModelWrapper
from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
from nuplan.planning.utils.multithreading.worker_ray import RayDistributed
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

torch.backends.cudnn.benchmark = True
torch.autograd.set_detect_anomaly(True)
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

# --- Setup ---
base_path = Path.home() / "nuplan"
os.environ.update({
    'NUPLAN_DATA_ROOT': str(base_path / "dataset"),
    'NUPLAN_EXP_ROOT': str(base_path / "exp"),
    'NUPLAN_DB_FILES': str(base_path / "dataset<REDACTED>
    'NUPLAN_MAPS_ROOT': str(base_path / "dataset<REDACTED>
    'NUPLAN_MAP_VERSION': "nuplan-maps-v1.0",
    'PL_TORCH_DISTRIBUTED_BACKEND': 'gloo',
    'NUPLAN_SENSOR_DATA_ROOT': str(base_path / "dataset<REDACTED>
})

# # --- Dynamic Hyperparameter Templates ---
# INIT_HYPERPARAMS = {
#     'ACTOR_LR': .005,
#     'CRITIC_LR': .005,
#     'GAMMA': 0.95,
#     'TAU': 0.001,
#     'NOISE_DECAY': 0.995
# }

# def dynamic_hyperparams(loss, episode):
#     return {
#         'ACTOR_LR': max(1e-6, INIT_HYPERPARAMS['ACTOR_LR'] * (0.95 ** (episode <REDACTED> 20))),
#         'CRITIC_LR': max(1e-5, INIT_HYPERPARAMS['CRITIC_LR'] * (0.95 ** (episode <REDACTED> 20))),
#         'GAMMA': INIT_HYPERPARAMS['GAMMA'] - min(0.3, loss * 0.01),
#         'TAU': INIT_HYPERPARAMS['TAU'],
#         'NOISE_DECAY': INIT_HYPERPARAMS['NOISE_DECAY'] * (0.99 ** (episode <REDACTED> 10)),
#     }

def print_pose_table(pred, expert, episode_num):
    print(f"\nEpisode {episode_num} Pose Comparison:")
    print(f"{'Index':<5} | {'Expert_x':>8} | {'Expert_y':>8} | {'Expert_θ':>8} || {'Pred_x':>8} | {'Pred_y':>8} | {'Pred_θ':>8}")
    print("-" * 70)
    for i, (e, p) in enumerate(zip(expert, pred)):
        print(f"{i:<5} | {e[0]:>8.3f} | {e[1]:>8.3f} | {e[2]:>8.3f} || {p[0]:>8.3f} | {p[1]:>8.3f} | {p[2]:>8.3f}")

class ReplayBuffer:
    def __init__(self, capacity): self.capacity, self.buffer, self.position = capacity, [], 0
    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity: self.buffer.append(None)
        self.buffer[self.position] = (state.copy(), action.copy(), reward, next_state.copy(), done)
        self.position = (self.position + 1) % self.capacity
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        return tuple(np.array(x) for x in zip(*batch))
    def __len__(self): return len(self.buffer)
    def shrink(self, retain_ratio=0.1):
        retain = int(len(self.buffer) * retain_ratio)
        self.buffer = random.sample(self.buffer, retain)
        self.position = retain % self.capacity

# class OUNoise:
#     def __init__(self, dim, mu=0.0, theta=0.15, sigma=0.5):
#         self.action_dim, self.mu, self.theta = dim, mu, theta
#         self.initial_sigma = sigma
#         self.sigma = sigma
#         self.reset()
#
#     def reset(self):
#         self.state = np.ones(self.action_dim) * self.mu
#
#     def sample(self):
#         dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(self.action_dim)
#         self.state += dx
#         return self.state.reshape(-1, 3)

# Dynamic reward weights based on episode
#def get_reward_weights(episode):
#    # Linearly shift emphasis from imitation (deviation) to steering penalty as episodes progress
#    w_deviation = max(0.1, 0.5 - 0.01 * (episode <REDACTED> 10))
#    w_heading = min(0.5, 0.3 + 0.01 * (episode <REDACTED> 10))
#    w_speed = 0.2
#    w_steering_penalty = min(0.3, 0.05 * (episode <REDACTED> 10))
#    return w_deviation, w_heading, w_speed, w_steering_penalty

# Reward with penalty integration
#def calculate_total_reward(action, expert_traj, episode):
#    w_dev, w_head, w_spd, w_steer = get_reward_weights(episode)

#    deviation = np.linalg.norm(action[:, :2] - expert_traj[:, :2], axis=1).mean()
#    heading_diff = action[:, 2] - expert_traj[:, 2]
#    heading_error = np.abs(np.arctan2(np.sin(heading_diff), np.cos(heading_diff))).mean()
#    speed = np.linalg.norm(action[-1, :2])
#    speed_error = np.abs(speed - 13.0)  # target speed 13 m<REDACTED>

    # Penalty for abrupt steering (change in heading between steps)
#    steering_changes = np.diff(action[:, 2])
#    steering_penalty = np.mean(np.abs(steering_changes)) if len(steering_changes) > 1 else 0

#    total = - (w_dev * deviation + w_head * heading_error + w_spd * speed_error + w_steer * steering_penalty)
#    return float(np.clip(total, -10, 1))

def reward_function(ego_state, lead_state ,log_fn=None):  #, params):
    # Inputs
    ego_x, ego_y, ego_v = ego_state['x'], ego_state['y'], ego_state['v']
    lead_x, lead_y, lead_v = lead_state['x'], lead_state['y'], lead_state['v']

    delta_x = lead_x - ego_x
    delta_y = lead_y - ego_y

    desired_distance = 1 # params["desired_distance"]      # e.g., 10 meters
    # safe_distance_margin = params["distance_margin"]   # e.g., ±2 meters

    # Calculate longitudinal distance between vehicles
    delta_x = lead_x - ego_x
    distance_error = abs(delta_x - desired_distance)
    print(f"lead_x : {lead_x}, ego_x : {ego_x}, delta_x : {delta_x}, distance_error : {distance_error}")

    # Calculate speed error
    speed_error = abs(ego_v - lead_v)
    print(f"lead_v : {lead_v}, ego_v : {ego_v}, speed_error : {speed_error}")
    # Lateral deviation (for straight-line, lateral is y)
    # lateral_deviation = abs(ego_y - lead_y)

    # Penalize high acceleration (smooth driving)
    #  acc_penalty = abs(ego_acc)

    # Collision penalty
    # collision = delta_x < 1.0  # consider collision if too close

    # Reward components
    distance_reward = -distance_error  # closer to desired distance is better
    speed_reward = -speed_error

    # lateral_penalty = -5.0 * lateral_deviation
    # acc_penalty = -0.1 * acc_penalty
    # collision_penalty = -100.0 if collision else 0.0

    if log_fn:
        log_fn(f"lead_x: {lead_x:.3f}, ego_x: {ego_x:.3f}, delta_x: {delta_x:.3f}, distance_error: {distance_error:.3f}")
        log_fn(f"lead_v: {lead_v:.3f}, ego_v: {ego_v:.3f}, speed_error: {speed_error:.3f}")

    # Total reward
    reward = distance_reward + speed_reward  # + lateral_penalty # + acc_penalty + collision_penalty

    return reward

def get_expert_traj_dict(scenario, iteration: int, num_poses: int):
    expert_states = []
    for i in range(num_poses):
        idx = min(iteration + i, scenario.get_number_of_iterations() - 1)
        state = scenario.get_ego_state_at_iteration(idx)
        expert_states.append({
            'x': state.rear_axle.x,  # Confirm if these are local coordinates
            'y': state.rear_axle.y,
            'v': state.dynamic_car_state.speed  # Use actual speed
            # 'heading': state.rear_axle.heading
        })
    return expert_states

def get_ego_state(scenario, iteration: int) -> dict:
    """Simplest possible ego state (x,y,v)"""
    state = scenario.get_ego_state_at_iteration(iteration)
    return {
        'x': state.rear_axle.x,  # Confirm local coordinates
        'y': state.rear_axle.y,
        'v': state.dynamic_car_state.speed
        # 'heading': state.rear_axle.heading
    }

# def log_action_and_expert(log_fn, action, expert, iteration):
#     """Handles both EgoState objects and dictionary formats properly"""
#     # Get initial state (handling both formats)
#     if isinstance(expert[0], dict):
#         current_ego_x = expert[0]['x']
#         current_ego_y = expert[0]['y']
#         current_ego_v = expert[0]['v']
#     else:  # EgoState object
#         current_ego_x = expert[0].rear_axle.x
#         current_ego_y = expert[0].rear_axle.y
#         current_ego_v = expert[0].dynamic_car_state.speed
#
#     log_lines = [
#         f"[Step {iteration}] Predicted vs Expert Trajectory:",
#         "Idx   |   Pred_x |   Pred_y |   Pred_v ||    Exp_x |    Exp_y |    Exp_v |   ΔDist",
#         "-" * 80
#     ]
#
#     for i in range(len(action)):
#         # Predicted state (relative to current)
#         pred_x = current_ego_x + action[i][0]
#         pred_y = current_ego_y + action[i][1]
#         pred_v = current_ego_v + action[i][2]
#
#         # Expert state (handle both formats)
#         if isinstance(expert[i], dict):
#             exp_x = expert[i]['x']
#             exp_y = expert[i]['y']
#             exp_v = expert[i]['v']
#         else:  # EgoState object
#             exp_x = expert[i].rear_axle.x
#             exp_y = expert[i].rear_axle.y
#             exp_v = expert[i].dynamic_car_state.speed
#
#         dist_error = np.sqrt((pred_x-exp_x)**2 + (pred_y-exp_y)**2)
#
#         log_lines.append(
#             f"{i:<5} | {pred_x:>8.2f} | {pred_y:>8.2f} | {pred_v:>8.2f} || "
#             f"{exp_x:>8.2f} | {exp_y:>8.2f} | {exp_v:>8.2f} | {dist_error:>8.2f}"
#         )
#
#     # Handle output
#     if hasattr(log_fn, 'write'):
#         log_fn.write("\n".join(log_lines) + "\n")
#     else:
#         log_fn("\n".join(log_lines))

# def improved_reward(action, expert_traj, episode):
#     # Normalize expert trajectory
#     # expert_traj[:, :2] *= 1.0 / 50.0  # assuming map range
#     # expert_traj[:, 2] *= 1.0 / np.pi
#
#     # action[:, :2] *= 1.0 / 50.0
#     # action[:, 2] *= 1.0 / np.pi
#     progress = np.linalg.norm(action[-1, :2]) / (np.linalg.norm(expert_traj[-1, :2]) + 1e-6)
#     print(f"action[:,2] , expert_traj[:, 2] , action[:, 2] - expert_traj[:, 2] , np.cos(action[:, 2] - expert_traj[:, 2])")
#     heading_reward = np.cos(action[:, 2] - expert_traj[:, 2]).mean()
#     speed = np.linalg.norm(action[-1, :2])
#     speed_reward = 1 - np.minimum(1, np.abs(speed - 13.0) / 5.0)
#     steering_changes = np.diff(action[:, 2])
#     smoothness = np.exp(-0.5 * np.mean(steering_changes**2)) if len(steering_changes) > 0 else 1.0
#
#     # if episode < 100:
#     #     reward = progress + 0.5 * speed_reward
#     # elif episode < 300:
#     #     reward = 0.6 * progress + 0.3 * heading_reward + 0.1 * speed_reward
#     # else:
#     #     reward = 0.4 * progress + 0.3 * heading_reward + 0.2 * speed_reward + 0.1 * smoothness
#     reward = 0.4 * progress + 0.3 * heading_reward  # + 0.2 * speed_reward  # + 0.1 * smoothness
#
#     # Clip final reward to prevent explosion
#     return float(np.clip(reward, -10, 2))  # Adjust as needed


def run_sanity_checks(scenario, iteration, action):
    """Run all sanity checks with proper type handling"""
    # Get current ego state
    current_ego = scenario.get_ego_state_at_iteration(iteration)

    # Get expert trajectory (convert generator to list if needed)
    expert_traj = list(scenario.get_expert_ego_trajectory())

    # Convert first expert state to dict for comparison
    expert_dict = {
        'x': expert_traj[0].rear_axle.x,
        'y': expert_traj[0].rear_axle.y,
        'v': expert_traj[0].dynamic_car_state.speed
    }

    print("\n=== SANITY CHECK 1: Ego vs Expert (t=0) ===")
    print(f"Ego Position:  ({current_ego.rear_axle.x:.2f}, {current_ego.rear_axle.y:.2f})")
    print(f"Expert t=0:    ({expert_dict['x']:.2f}, {expert_dict['y']:.2f})")
    print(f"Are equal?     {abs(current_ego.rear_axle.x - expert_dict['x']) < 0.01}")

    print("\n=== SANITY CHECK 2: Expert Trajectory Progression ===")
    for i in range(min(3, len(expert_traj)-1)):
        dx = expert_traj[i+1].rear_axle.x - expert_traj[i].rear_axle.x
        dy = expert_traj[i+1].rear_axle.y - expert_traj[i].rear_axle.y
        dist = np.hypot(dx, dy)
        speed = expert_traj[i].dynamic_car_state.speed
        print(f"Expert t={i}→{i+1}: Δ={dist:.2f}m | Speed={speed:.2f}m<REDACTED>

    print("\n=== SANITY CHECK 3: Action vs Expert ===")
    pred_x = current_ego.rear_axle.x + action[0][0]
    pred_y = current_ego.rear_axle.y + action[0][1]
    expert_x = expert_traj[1].rear_axle.x
    expert_y = expert_traj[1].rear_axle.y
    error = np.hypot(pred_x-expert_x, pred_y-expert_y)

    print(f"Predicted: ({pred_x:.2f}, {pred_y:.2f})")
    print(f"Expert:    ({expert_x:.2f}, {expert_y:.2f})")
    print(f"Error:     {error:.2f}m")

def main():

    NUM_EPISODES = 10
    BATCH_SIZE = 32
    BUFFER_SIZE = int(1e6)
    # WARMUP_STEPS = 100
    ACTOR_LR = .005
    CRITIC_LR = .005
    GAMMA = 0.95
    TAU = 0.001
    # NOISE_DECAY = 0.995
    # XY_SCALE = 5.0
    # HEADING_SCALE = np.pi
    # DESIRED_DISTANCE = 1.0

    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    EXP_ROOT = base_path / "exp" / "training" / "ddpg_training_run" / timestamp
    CHECKPOINTS = EXP_ROOT / "checkpoints"
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    LOG_FILE = EXP_ROOT / "training_log.txt"
    log_writer = open(LOG_FILE, "w")

    def log(msg):
        print(msg)
        log_writer.write(msg + "\n")
        log_writer.flush()

    try:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        log(f"Using device: {device}")
        if torch.cuda.is_available():
            log(f"CUDA: {torch.cuda.get_device_name(0)}")

        # Initialize training components
        future_sampling = TrajectorySampling(time_horizon=6.0, num_poses=12)
        feature_builders = [RasterFeatureBuilder(
            map_features={"LANE": 1, "INTERSECTION": 1.0, "STOP_LINE": 0.5, "CROSSWALK": 0.5},
            num_input_channels=4, target_width=224, target_height=224, target_pixel_size=0.5,
            ego_width=2.297, ego_front_length=4.049, ego_rear_length=1.127,
            ego_longitudinal_offset=0.0, baseline_path_thickness=1)]
        target_builders = [EgoTrajectoryTargetBuilder(future_sampling)]

        model = DDPGModelWrapper(future_sampling, feature_builders, target_builders, 512, 512, 256, 3, True, 'resnet18').to(device)
        target_model = DDPGModelWrapper(future_sampling, feature_builders, target_builders, 512, 512, 256, 3, False, 'resnet18').to(device)
        target_model.load_state_dict(model.state_dict())
        target_model.eval()

        # Initial optimizer with default LR
        actor_optimizer = optim.Adam(model.actor.parameters(), lr=ACTOR_LR)
        critic_optimizer = optim.Adam(model.critic.parameters(), lr=CRITIC_LR)

        ray.init(ignore_reinit_error=True)
        builder = NuPlanScenarioBuilder(
            data_root=os.environ["NUPLAN_DATA_ROOT"],
            sensor_root=os.environ["NUPLAN_SENSOR_DATA_ROOT"],
            map_root=os.environ["NUPLAN_MAPS_ROOT"],
            map_version=os.environ["NUPLAN_MAP_VERSION"],
            db_files=[str(p) for p in (Path(os.environ["NUPLAN_DB_FILES"])).glob("*.db")],
            verbose=True,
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
        scenario_worker = SingleMachineParallelExecutor(max_workers=2, use_process_pool=False)
        scenarios = builder.get_scenarios(scenario_filter, scenario_worker)

        if not scenarios:
            log("No scenarios matched the filter.")
            return

        log(f"{len(scenarios)} scenarios loaded for training.")

        # Initialize state
        replay_buffer = ReplayBuffer(BUFFER_SIZE)
        #noise = OUNoise(dim=future_sampling.num_poses * 3)
        global_step = 0
        best_reward = float("-inf")

        # Start training episodes
        for episode in range(NUM_EPISODES):
            log(f"\nStarting Episode {episode+1}")
            scenario = scenarios[episode % len(scenarios)]
            state = feature_builders[0].get_features_from_scenario(scenario).data
            total_reward, episode_losses = 0, []
            #noise.reset()


            # Update exploration noise per episode
            #noise.sigma = max(0.1, noise.initial_sigma * (NOISE_DECAY ** episode))
            #log(f"Exploration sigma set to: {noise.sigma:.4f}")


            # Initialize vehicle parameters (these are standard NuPlan parameters)

            for iteration in range(scenario.get_number_of_iterations() - 1):
                global_step += 1
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device).permute(0, 3, 1, 2)


                # expert_traj = np.array([
                #     [
                #         scenario.get_ego_state_at_iteration(min(iteration + i, scenario.get_number_of_iterations() - 1)).rear_axle.x - ego_ref.x,
                #         scenario.get_ego_state_at_iteration(min(iteration + i, scenario.get_number_of_iterations() - 1)).rear_axle.y - ego_ref.y,
                #         scenario.get_ego_state_at_iteration(min(iteration + i, scenario.get_number_of_iterations() - 1)).rear_axle.heading - ego_ref.heading
                #     ] for i in range(future_sampling.num_poses)
                # ])
                #
                # # Action selection
                # with torch.no_grad():
                #     if global_step < WARMUP_STEPS:
                #         action = expert_traj
                #     else:
                #         features = {"raster": type('obj', (object,), {"data": state_tensor})()}
                #         raw_action = model.actor(model.cnn_encoder(features["raster"].data))
                #         action = raw_action.cpu().numpy()[0].reshape(future_sampling.num_poses, 3)
                #         #action += noise.sample() * max(0.1, NOISE_DECAY ** global_step)
                #
                #         action[:, :2] *= XY_SCALE
                #         action[:, 2] *= HEADING_SCALE
                # # Calculate reward
                # reward = reward_function(action, expert_traj)

                with torch.no_grad():
                    features = {"raster": type('obj', (object,), {"data": state_tensor})()}
                    encoded = model.cnn_encoder(features["raster"].data)
                    raw_action = model.actor(encoded)
                    action = raw_action.cpu().numpy()[0].reshape(future_sampling.num_poses, 3)

                print("Action shape:", action.shape if hasattr(action, 'shape') else "Not an array")
                print("Action:", action)


                expert_state = scenario.get_ego_state_at_iteration(iteration)
                print("Raw expert state type:", type(expert_state))
                print("Available attributes:", dir(expert_state))

                next_state = feature_builders[0].get_features_from_scenario(scenario).data
                done = iteration >= scenario.get_number_of_iterations() - 2
                current_ego = scenario.get_ego_state_at_iteration(iteration)
                print("Current Ego:", current_ego.rear_axle.x, current_ego.rear_axle.y)

                expert = get_expert_traj_dict(scenario, iteration, 12)
                print("Expert type:", type(expert))
                print("Expert[0] type:", type(expert[0]) if isinstance(expert, (list, np.ndarray)) else "Not a list")
                # future_expert = scenario.get_ego_state_at_iteration(iteration + 1)
                # print("Next Expert:", future_expert.rear_axle.x, future_expert.rear_axle.y)
                run_sanity_checks(scenario, iteration, action)
                # Calculate reward
                reward = reward_function(current_ego, current_ego, log_fn=log)
                replay_buffer.push(state, action, reward, next_state, done)
                total_reward += reward
                # state = next_state

                # # --- Imitation Learning ---
                # if global_step < WARMUP_STEPS:
                #     #actor_optimizer.zero_grad()
                #     #predicted = model.actor(model.cnn_encoder(state_tensor)).view(1, -1)
                #     #target_scaled = expert_traj.copy()
                #     #target_scaled[:, :2] <REDACTED> XY_SCALE
                #     #target_scaled[:, 2] <REDACTED> HEADING_SCALE
                #     #target = torch.FloatTensor(target_scaled.reshape(1, -1)).to(device)
                #     #imitation_loss = F.mse_loss(predicted, target)
                #     #imitation_loss.backward()
                #     #torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 0.5)
                #     #actor_optimizer.step()
                #     #log(f"Imitation step {global_step} | Loss: {imitation_loss.item():.4f}")
                #     #continue
                #
                #     IM_EPI = 20
                #     BLEND_EPI = 50
                #
                #     if episode < IM_EPI:
                #         # Pure imitation
                #         actor_optimizer.zero_grad()
                #         predicted = model.actor(model.cnn_encoder(state_tensor)).view(1, -1)
                #         target_scaled = expert_traj.copy()
                #         target_scaled[:, :2] <REDACTED> XY_SCALE
                #         target_scaled[:, 2] <REDACTED> HEADING_SCALE
                #         target = torch.FloatTensor(target_scaled.reshape(1, -1)).to(device)
                #         imitation_loss = F.mse_loss(predicted, target)
                #         imitation_loss.backward()
                #         torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 0.5)
                #         actor_optimizer.step()
                #         log(f"Imitation (pure) step {global_step} | Loss: {imitation_loss.item():.4f}")
                #         continue
                #
                #     elif IM_EPI <= episode < BLEND_EPI:
                #         # Blended IL + RL
                #         blend_ratio = (episode - IM_EPI) / (BLEND_EPI - IM_EPI)
                #         predicted = model.actor(model.cnn_encoder(state_tensor)).view(1, -1)
                #         target_scaled = expert_traj.copy()
                #         target_scaled[:, :2] <REDACTED> XY_SCALE
                #         target_scaled[:, 2] <REDACTED> HEADING_SCALE
                #         target = torch.FloatTensor(target_scaled.reshape(1, -1)).to(device)
                #         imitation_loss = F.mse_loss(predicted, target)
                #
                #         rl_loss = -model.critic_forward({"raster": type('obj', (object,), {"data": state_tensor})()}, predicted).mean()
                #
                #         total_loss = (1 - blend_ratio) * imitation_loss + blend_ratio * rl_loss
                #
                #         actor_optimizer.zero_grad()
                #         total_loss.backward()
                #         torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 0.5)
                #         actor_optimizer.step()
                #
                #         log(f"Imitation+RL step {global_step} | IL: {imitation_loss.item():.4f}, RL: {rl_loss.item():.4f}, Blend: {blend_ratio:.2f}")
                #         continue


                # ---  RL  ---

                if len(replay_buffer) > BATCH_SIZE:
                    torch.cuda.empty_cache()
                    states, actions, rewards, next_states, dones = replay_buffer.sample(BATCH_SIZE)
                    states_tensor = torch.FloatTensor(states).permute(0, 3, 1, 2).to(device)
                    actions_tensor = torch.FloatTensor(actions).view(BATCH_SIZE, -1).to(device)
                    rewards_tensor = torch.FloatTensor(rewards).unsqueeze(1).to(device)
                    dones_tensor = torch.FloatTensor(dones).unsqueeze(1).to(device)
                    next_states_tensor = torch.FloatTensor(next_states).permute(0, 3, 1, 2).to(device)

                    with torch.no_grad():
                        next_features = {"raster": type('obj', (object,), {"data": next_states_tensor})()}
                        next_actions = target_model(next_features)["action"].view(BATCH_SIZE, -1)
                        target_q = target_model.critic_forward(next_features, next_actions)
                        target_q = rewards_tensor + GAMMA * (1 - dones_tensor) * target_q

                    current_features = {"raster": type('obj', (object,), {"data": states_tensor})()}
                    current_q = model.critic_forward(current_features, actions_tensor)
                    critic_loss = F.mse_loss(current_q, target_q)

                    if torch.isnan(critic_loss).any():
                        log(f"NaN in loss, skipping iteration {iteration}")
                        continue

                    critic_optimizer.zero_grad()
                    critic_loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.critic.parameters(), 0.5)
                    critic_optimizer.step()

                    if global_step % 2 == 0:
                        pred_actions = model.actor(model.cnn_encoder(current_features["raster"].data)).view(BATCH_SIZE, -1)
                        actor_loss = -model.critic_forward(current_features, pred_actions).mean()
                        actor_optimizer.zero_grad()
                        actor_loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 0.5)
                        actor_optimizer.step()

                        # Soft update target model
                        for t_param, param in zip(target_model.parameters(), model.parameters()):
                            t_param.data.copy_(TAU * param.data + (1 - TAU) * t_param.data)

                    # # Print states and rewards periodically
                    # if iteration % 10 == 0:
                    #     print(f"\nStep {iteration}:")
                    #     print(f"Ego: ({ego['x']:.1f}, {ego['y']:.1f}) @ {ego['v']:.1f}m<REDACTED>
                    #     print(f"Target: ({target['x']:.1f}, {target['y']:.1f}) @ {target['v']:.1f}m<REDACTED>
                    #     print(f"Reward: {reward:.2f}")
                    #
                    #     # Calculate and print reward components
                    #     position_error = np.linalg.norm(np.array(ego['x']) - np.array(target['x']))
                    #     heading_diff = abs(ego['y'] - target['y'])
                    #     heading_error = np.arctan2(np.sin(heading_diff), np.cos(heading_diff))
                    #     velocity_error = abs(ego['v'] - target['v'])
                    #
                    #     log("\nReward Components:")
                    #     log(f"Position Error: {position_error:.4f}")
                    #     log(f"Heading Error: {heading_error:.4f}")
                    #     log(f"Velocity Error: {velocity_error:.4f}")

                    episode_losses.append(critic_loss.item())

                # --- Episode Summary ---
                avg_loss = np.mean(episode_losses) if episode_losses else 0
                log(f"\nEpisode {episode + 1} Summary:")
                log(f"Total Reward: {total_reward:.2f}")
                log(f"Avg Loss: {avg_loss:.4f}")
                #log(f"Exploration Noise: {noise.sigma:.4f}")
                log(f"Buffer Size: {len(replay_buffer)}")

            # --- Dynamic learning rates ---
            # updated_params = dynamic_hyperparams(avg_loss, episode)
            # new_actor_lr = updated_params['ACTOR_LR']
            # new_critic_lr = updated_params['CRITIC_LR']
            # GAMMA = updated_params['GAMMA']
            # TAU = updated_params['TAU']
            # NOISE_DECAY = updated_params['NOISE_DECAY']
            #
            # for param_group in actor_optimizer.param_groups:
            #     param_group["lr"] = new_actor_lr
            # for param_group in critic_optimizer.param_groups:
            #     param_group["lr"] = new_critic_lr
            #
            # log(f"Adjusted hyperparameters at Episode {episode + 1}:")
            # log(f"  ACTOR_LR: {new_actor_lr:.6f}, CRITIC_LR: {new_critic_lr:.6f}")
            # log(f"  GAMMA: {GAMMA:.4f}, TAU: {TAU:.4f}, NOISE_DECAY: {NOISE_DECAY:.6f}")

            #--- Log best model ---
            if total_reward > best_reward:
                best_reward = total_reward
                torch.save(model.state_dict(), CHECKPOINTS / f"ddpg_best.pth")
                log(f"New best model saved! episode {episode + 1} reward {int(total_reward)}")

            # --- Save checkpoint every 5 episodes ---
            if (episode + 1) % 5 == 0:
                save_path = CHECKPOINTS / f"ddpg_r{int(total_reward)}_ep{episode + 1}.pth"
                torch.save(model.state_dict(), save_path)
                log(f"Checkpoint saved: {save_path}")

            # --- Pose table log every 50 episodes ---
            # if (episode + 1) % 1 == 0:
            #     log("Logging predicted vs expert poses:")
            #     print_pose_table(action, expert_traj, episode + 1)

            # --- Post episode cleanup ---
            torch.cuda.empty_cache()
            replay_buffer.shrink(retain_ratio=0.2)

    except Exception as e:
        log(f"ERROR: {str(e)}")

    finally:
        if ray.is_initialized():
            ray.shutdown()
        log_writer.close()


if __name__ == "__main__":
    main()
