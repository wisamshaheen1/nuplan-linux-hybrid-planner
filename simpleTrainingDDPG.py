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
from nuplan.planning.training.modeling.models.simple_ddpg import SimpleDDPG
from nuplan.planning.training.preprocessing import feature_builders
from nuplan.planning.training.preprocessing.feature_builders.raster_feature_builder import RasterFeatureBuilder
from nuplan.planning.training.preprocessing.target_builders.ego_trajectory_target_builder import EgoTrajectoryTargetBuilder
from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter


# Setup NuPlan paths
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

def main():
    # Hyperparameters
    NUM_EPISODES = 50
    BATCH_SIZE = 32
    BUFFER_SIZE = 10000
    GAMMA = 0.99
    TAU = 0.005
    ACTOR_LR = 1e-4
    CRITIC_LR = 1e-3
    NOISE_DECAY = 0.995
    NUM_POSES = 12  # 12 future poses to predict

    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    EXP_ROOT = base_path / "exp" / "training" / "ddpg_training_run" / timestamp
    log_dir = EXP_ROOT / f"simple_ddpg_{timestamp}"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "training.log"

    def log(msg):
        print(msg)
        with open(log_file, "a") as f:
            f.write(msg + "\n")

    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Using device: {device}")

    # Initialize model and target network
    model = SimpleDDPG(num_outputs=NUM_POSES*3).to(device)
    target_model = SimpleDDPG(num_outputs=NUM_POSES*3).to(device)
    target_model.load_state_dict(model.state_dict())
    target_model.eval()

    # Optimizers
    actor_optim = optim.Adam(model.actor.parameters(), lr=ACTOR_LR)
    critic_optim = optim.Adam(model.critic.parameters(), lr=CRITIC_LR)

    # Replay buffer
    replay_buffer = []

    # ========================================
    # NUPLAN DATA INTEGRATION (SIMPLIFIED)
    # ========================================


    # Initialize scenario builder
    ray.init(ignore_reinit_error=True)
    builder = NuPlanScenarioBuilder(
        data_root=os.environ["NUPLAN_DATA_ROOT"],
        sensor_root=os.environ["NUPLAN_SENSOR_DATA_ROOT"],
        map_root=os.environ["NUPLAN_MAPS_ROOT"],
        map_version=os.environ["NUPLAN_MAP_VERSION"],
        db_files=[str(p) for p in (Path(os.environ["NUPLAN_DB_FILES"])).glob("*.db")],
        verbose=True,
    )

    # Scenario filter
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


    # Get scenarios
    scenarios = builder.get_scenarios(scenario_filter, SingleMachineParallelExecutor(use_process_pool=False))
    log(f"Loaded {len(scenarios)} scenarios for training")

    # Feature builder
    feature_builder = RasterFeatureBuilder(
        map_features={"LANE": 1, "INTERSECTION": 1.0, "STOP_LINE": 0.5, "CROSSWALK": 0.5},
        num_input_channels=4, target_width=224, target_height=224, target_pixel_size=0.5,
        ego_width=2.297, ego_front_length=4.049, ego_rear_length=1.127,
        ego_longitudinal_offset=0.0, baseline_path_thickness=1
    )

    # ========================================
    # TRAINING LOOP
    # ========================================
    for episode in range(NUM_EPISODES):
        scenario = scenarios[episode % len(scenarios)]
        log(f"\n--- Episode {episode+1}<REDACTED> ---")
        log(f"Scenario: {scenario.scenario_name}")

        total_reward = 0
        noise_scale = 0.5 * (NOISE_DECAY ** episode)

        # Iterate through scenario steps
        for iteration in range(scenario.get_number_of_iterations() - 1):
            # 1. Get current state (raster image)
            features = feature_builder.get_features_from_scenario(scenario)
            state = features.data  # Shape: [H, W, C]
            state_tensor = torch.FloatTensor(state).permute(2, 0, 1).unsqueeze(0)  # Convert to [1, C, H, W]

            # 2. Select action with exploration noise
            with torch.no_grad():
                state_t = state_tensor.to(device)
                action = model(state_t).cpu().numpy()
                action += noise_scale * np.random.randn(*action.shape)

            # 3. Get expert trajectory for reward calculation

            expert_traj = []
            for i in range(NUM_POSES):
                idx = min(iteration + i, scenario.get_number_of_iterations() - 1)
                ego = scenario.get_ego_state_at_iteration(idx)
                expert_traj.append([
                    ego.rear_axle.x,
                    ego.rear_axle.y,
                    ego.rear_axle.heading
                ])

            expert_traj = np.array(expert_traj).flatten()
            log(f"expert :  {expert_traj}")

            action = model(state_t).detach().cpu().numpy().flatten()

            # 4. Calculate reward (negative MSE)
            reward = -np.mean((action - expert_traj)**2)
            total_reward += reward

            # 5. Get next state
            next_features = feature_builder.get_features_from_scenario(scenario)
            next_state = next_features.data
            done = iteration == scenario.get_number_of_iterations() - 2

            log(f"next_state :  {next_state}")
            # 6. Store experience
            replay_buffer.append((
                np.array(state, dtype=np.float32),
                np.array(action, dtype=np.float32),
                float(reward),
                np.array(next_state, dtype=np.float32),
                bool(done)
            ))


            if len(replay_buffer) > BUFFER_SIZE:
                replay_buffer.pop(0)

            # 7. Train model if enough experiences
            if len(replay_buffer) > BATCH_SIZE:
                # Sample batch
                batch = random.sample(replay_buffer, BATCH_SIZE)
                states, actions, rewards, next_states, dones = zip(*batch)

                # Convert to tensors
                states_t = torch.FloatTensor(np.array(states)).permute(0, 3, 1, 2).to(device)
                actions_t = torch.FloatTensor(np.array(actions)).to(device)
                rewards_t = torch.FloatTensor(rewards).unsqueeze(1).to(device)
                next_states_t = torch.FloatTensor(np.array(next_states)).permute(0, 3, 1, 2).to(device)
                dones_t = torch.FloatTensor(dones).unsqueeze(1).to(device)

                # Critic update
                with torch.no_grad():
                    next_actions = target_model(next_states_t)
                    target_q = rewards_t + GAMMA * (1 - dones_t) * target_model.q_value(
                        target_model.feature_extractor(next_states_t), next_actions
                    )

                features = model.feature_extractor(states_t)
                current_q = model.q_value(features, actions_t)
                critic_loss = F.mse_loss(current_q, target_q.detach())  # ✅ Detach target_q

                critic_optim.zero_grad()
                critic_loss.backward()
                critic_optim.step()

                # Actor update - fresh recompute of features (to avoid graph overlap)
                features = model.feature_extractor(states_t)  # ✅ Recompute to avoid backward reuse
                pred_actions = model.actor(features)
                actor_loss = -model.q_value(features, pred_actions).mean()


                log(f"pred_actions :  {pred_actions}")

                actor_optim.zero_grad()
                actor_loss.backward()
                actor_optim.step()

                # Soft update target network
                for param, target_param in zip(model.parameters(), target_model.parameters()):
                    target_param.data.copy_(TAU * param.data + (1 - TAU) * target_param.data)

                if iteration % 10 == 0:
                    log(f"Step {iteration}: Critic Loss: {critic_loss.item():.4f}, Actor Loss: {actor_loss.item():.4f}")

        # Log episode results
        log(f"Episode {episode+1} Complete - Total Reward: {total_reward:.2f}, Noise Scale: {noise_scale:.4f}")

        # Save checkpoint
        if (episode + 1) % 5 == 0:
            save_path = log_dir / f"model_ep{episode+1}.pth"
            torch.save(model.state_dict(), save_path)
            log(f"Saved model checkpoint: {save_path}")

        action_flat = action.flatten()
        log("Step |  Exp_x |  Exp_y |  Exp_h |  Act_dx |  Act_dy |  Act_dh")
        log("-------------------------------------------------------------")
        for i in range(NUM_POSES):
            e = expert_traj[i*3:(i+1)*3]
            a = action_flat[i*3:(i+1)*3]
            log(f"{i:>4} | {e[0]:>6.2f} | {e[1]:>6.2f} | {e[2]:>6.2f} | {a[0]:>7.2f} | {a[1]:>7.2f} | {a[2]:>7.2f}")


    # Final save
    torch.save(model.state_dict(), log_dir / "final_model.pth")
    log("Training completed!")


if __name__ == "__main__":
    # Environment setup for NuPlan
    torch.backends.cudnn.benchmark = True
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    torch.cuda.empty_cache()

    main()
