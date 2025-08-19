import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict, List
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario

class ExpertDataset(Dataset):
    def __init__(self, scenarios: List[AbstractScenario], trajectory_length: int = 12):
        """
        Args:
            scenarios: List of NuPlan scenarios
            trajectory_length: Number of future poses to predict
        """
        self.scenarios = scenarios
        self.trajectory_length = trajectory_length
        self._preprocess_data()

    def _preprocess_data(self) -> None:
        """Preprocess all expert trajectories"""
        self.expert_data = []
        for scenario in self.scenarios:
            for iteration in range(len(scenario) - self.trajectory_length):
                expert_traj = self._get_expert_trajectory(scenario, iteration)
                features = self._extract_features(scenario, iteration)
                self.expert_data.append({
                    'features': features,
                    'targets': expert_traj
                })

    def _extract_features(self, scenario: AbstractScenario, iteration: int) -> Dict[str, torch.Tensor]:
        """Extract features in the format expected by your model"""
        # Implement based on your model's expected input format
        return {
            'raster': scenario.get_raster(iteration),  # Example - implement properly
            'kinematics': scenario.get_kinematics(iteration),
            'agents': scenario.get_agents(iteration)
        }

    def _get_expert_trajectory(self, scenario: AbstractScenario, iteration: int) -> np.ndarray:
        """Extract expert trajectory relative to current state"""
        current_ego = scenario.get_ego_state(iteration)
        expert_traj = []

        for i in range(1, self.trajectory_length + 1):
            expert_state = scenario.get_ego_state(iteration + i)
            dx = expert_state.rear_axle.x - current_ego.rear_axle.x
            dy = expert_state.rear_axle.y - current_ego.rear_axle.y
            dheading = expert_state.rear_axle.heading - current_ego.rear_axle.heading
            expert_traj.extend([dx, dy, dheading])

        return np.array(expert_traj, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.expert_data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.expert_data[idx]
        return {
            'features': {k: torch.tensor(v) for k, v in item['features'].items()},
            'targets': torch.tensor(item['targets'])
        }

    def sample_batch(self, batch_size: int = 32) -> Dict[str, torch.Tensor]:
        """Sample a batch of expert data for hybrid training"""
        indices = np.random.choice(len(self), batch_size)
        batch = [self[i] for i in indices]

        # Stack features properly
        features = {
            'raster': torch.stack([item['features']['raster'] for item in batch]),
            'kinematics': torch.stack([item['features']['kinematics'] for item in batch]),
            'agents': torch.stack([item['features']['agents'] for item in batch])
        }

        return {
            'features': features,
            'targets': torch.stack([item['targets'] for item in batch])
        }
